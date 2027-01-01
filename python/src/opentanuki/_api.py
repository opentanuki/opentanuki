"""Signed v1 transport: HTTPS to approved hosts, or a loopback test server."""
from hashlib import sha256
from http.client import HTTPConnection, HTTPException, HTTPSConnection
import os
from pathlib import Path
import platform
import re
import ssl
import stat
import sys
import tempfile
from urllib.parse import urljoin, urlsplit

from . import _keys, _trust
from ._trust import VerificationError, decode, require
from ._version import __version__

PAGES_URL = "https://opentanuki.github.io/api/v1"
DOMAIN_URL = "https://api.opentanuki.com/v1"
DEFAULT_URL = PAGES_URL
# Hosts the client may contact. Native libraries can also come from the
# API and kernels repositories' GitHub Releases assets.
ASSET_HOSTS = ("api.opentanuki.com", "github.com", "objects.githubusercontent.com",
               "release-assets.githubusercontent.com")
LOOPBACK = re.compile(r"http://127[.]0[.]0[.]1:([0-9]{1,5})/v1")
REDIRECTS = (301, 302, 303, 307, 308)
DESCRIPTOR_FIELDS = {"sha256", "url", "size_bytes", "format", "os", "architecture", "abi_version",
                     "source_revision", "exports", "libc", "minimum_libc"}


class OfflineError(ConnectionError):
    """The API is unreachable. The message names the last verified update."""


def host_libc():
    """The C library of this process, such as ("glibc", (2, 39)), or None."""
    name, version = platform.libc_ver()
    if name != "glibc" or not re.fullmatch(r"[0-9]+(?:[.][0-9]+)*", version):
        return None
    return name, tuple(int(part) for part in version.split("."))


def libc_problem(record):
    """Why this process cannot satisfy a libc or minimum_libc requirement, or None."""
    libc, minimum = record.get("libc"), record.get("minimum_libc")
    if libc is None and minimum is None:
        return None
    host = host_libc()
    if libc is not None and (host is None or libc != host[0]):
        return f"needs {libc}, this process uses {host[0] if host else 'an unknown C library'}"
    if minimum is not None:
        if not (isinstance(minimum, str) and re.fullmatch(r"[0-9]+(?:[.][0-9]+)*", minimum)):
            return "invalid minimum_libc"
        if host is None:
            return f"needs C library version {minimum}, which this process cannot confirm"
        if tuple(int(part) for part in minimum.split(".")) > host[1]:
            return f"needs {host[0]} {minimum}, this process has {'.'.join(map(str, host[1]))}"
    return None


class Client:
    """Read the signed v1 API.

    Trust comes from the public keys shipped in this package. The default
    URL is the public API over HTTPS. A loopback URL such as
    http://127.0.0.1:8000/v1 serves tests and local builds, and only a
    loopback client may receive trusted_keys explicitly. Revocations and
    rollback counters persist under XDG_STATE_HOME, libraries under
    XDG_CACHE_HOME.
    """

    def __init__(self, url=DEFAULT_URL, *, cache_dir=None, state_dir=None, trusted_keys=None,
                 timeout=10):
        if not isinstance(url, str):
            raise TypeError("Expected the API base URL as a string")
        loopback = LOOPBACK.fullmatch(url)
        if loopback:
            port = int(loopback[1])
            require(0 < port <= 65535, "Invalid loopback port")
        else:
            require(url in (DOMAIN_URL, PAGES_URL),
                    f"Expected {DOMAIN_URL}, {PAGES_URL} or a loopback test server, not {url}")
        if trusted_keys is not None:
            require(loopback, "Custom trusted keys are accepted only for a loopback test server")
            self._keyring = _trust.Keyring(trusted_keys)
        else:
            self._keyring = _trust.Keyring(_keys.KEYS)
        require(self._keyring, "This build of opentanuki ships no trusted signing keys, so it cannot "
                "verify the public API. Use a release build, or a loopback server with trusted_keys=.")
        if type(timeout) not in (int, float) or not 0 < timeout <= 300:
            raise ValueError("Expected a timeout in seconds between 0 and 300")
        self.url = url
        self._loopback = bool(loopback)
        self._timeout = timeout
        self._map_index = None
        self._selector_slugs = {}
        self._active = None
        self.cache_dir = Path(cache_dir) if cache_dir is not None else \
            _trust.xdg("XDG_CACHE_HOME", ".cache") / "opentanuki" / "v1"
        state = Path(state_dir) if state_dir is not None else \
            _trust.xdg("XDG_STATE_HOME", ".local/state") / "opentanuki" / "v1"
        self._state = _trust.State(state, url)

    def __repr__(self):
        return f"opentanuki.Client({self.url!r})"

    # Transport

    def _target(self, url, asset):
        if self._loopback:
            require(url.startswith(self.url + "/"), f"Unapproved download location {url}")
            return "http", "127.0.0.1", int(LOOPBACK.match(url)[1]), url[len(self.url) - 3:]
        parts = urlsplit(url)
        if not asset:
            require(url.startswith(self.url + "/") and not any(
                p in (".", "..") for p in parts.path.split("/")), "Unapproved API path")
        hosts = ASSET_HOSTS if asset else (urlsplit(self.url).netloc,)
        require(parts.scheme == "https" and parts.netloc in hosts and parts.path.startswith("/"),
                f"Unapproved download location {url}")
        return "https", parts.netloc, 443, parts.path + ("?" + parts.query if parts.query else "")

    def _connect(self, scheme, host, port):
        if scheme == "https":
            return HTTPSConnection(host, port, timeout=self._timeout, context=ssl.create_default_context())
        return HTTPConnection(host, port, timeout=self._timeout)

    def _offline(self, url, exc):
        try:
            last = self._state.read()["manifest"]
        except (OSError, VerificationError):
            last = None
        if last:
            cached = (f"The last catalogue update verified on this computer is {last['update']} "
                      f"(sequence {last['sequence']}, published {last['generated_at']}).")
        else:
            cached = "No catalogue update has been verified on this computer yet."
        return OfflineError(f"Cannot reach {url} ({type(exc).__name__}: {exc}). {cached} Selecting a "
                            "kernel needs the API. Kernels returned earlier keep working offline.")

    def _download(self, url, limit, *, asset=False):
        """GET url. Only asset downloads follow redirects, and only to approved hosts."""
        for _ in range(4 if asset and not self._loopback else 1):
            scheme, host, port, path = self._target(url, asset)
            conn = self._connect(scheme, host, port)
            try:
                try:
                    conn.request("GET", path, headers={"User-Agent": f"opentanuki/{__version__}",
                                                       "Accept-Encoding": "identity"})
                    response = conn.getresponse()
                    status = response.status
                    if status == 200:
                        data = response.read(limit + 1)
                except ssl.SSLError as exc:
                    raise VerificationError(f"TLS verification failed for {host}: {exc}") from exc
                except (OSError, HTTPException) as exc:
                    raise self._offline(url, exc) from exc
            finally:
                conn.close()
            if status in REDIRECTS and asset and not self._loopback:
                location = response.getheader("Location")
                require(location, "Redirect without a location")
                url = urljoin(url, location)
                continue
            if status == 404:
                raise FileNotFoundError(f"GET {url} returned HTTP 404")
            if status != 200:
                raise OSError(f"GET {url} returned HTTP {status}")
            require(len(data) <= limit, f"Oversize response for {url}")
            return data
        raise VerificationError(f"Too many redirects for {url}")

    def _json(self, path, limit=4 << 20):
        return decode(self._download(f"{self.url}/{path}", limit))

    # Signed metadata

    def _manifest(self):
        state = self._state.read()
        payload, kid = self._keyring.open(self._json("manifest.signed.json"), "manifest",
                                          set(state["revoked_keys"]))
        manifest = decode(payload)
        require(isinstance(manifest, dict) and manifest.get("api_version") == "1.0.0",
                "Unsupported API version")
        revoked = manifest.get("revocations")
        require(isinstance(manifest.get("signing_keys"), list)
                and all(isinstance(k, str) for k in manifest["signing_keys"]), "Invalid signing keys")
        require(isinstance(revoked, dict) and set(revoked) == {"keys", "artifacts"}
                and all(isinstance(k, str) for k in revoked["keys"])
                and all(isinstance(d, str) and _trust.DIGEST.fullmatch(d) for d in revoked["artifacts"]),
                "Invalid revocations")
        sequence = _trust.counter(manifest.get("sequence"), "manifest sequence")
        expires = _trust.parse_time(manifest.get("expires"), "manifest expires")
        _trust.parse_time(manifest.get("generated_at"), "manifest generated_at")
        require(isinstance(manifest.get("update"), str) and manifest["update"], "Invalid update ID")

        # Revocations are cumulative. Keep them even if a later check fails.
        def revoke(data):
            data["revoked_keys"] = sorted(set(data["revoked_keys"]) | set(revoked["keys"]))
            data["revoked_artifacts"] = sorted(set(data["revoked_artifacts"]) | set(revoked["artifacts"]))
        self._state.update(revoke)
        require(kid not in revoked["keys"], f"Signing key {kid!r} is revoked by the manifest")
        require(kid in manifest["signing_keys"], f"Signing key {kid!r} is not active in the manifest")
        require(_trust._now() < expires, f"The signed manifest expired at {manifest['expires']}. "
                "The server or a mirror is serving stale metadata.")

        def advance(data):
            last = data["manifest"]
            if last is not None:
                require(sequence > last["sequence"] or
                        (sequence == last["sequence"] and manifest["update"] == last["update"]),
                        f"Rollback: manifest sequence {sequence} ({manifest['update']}) after sequence "
                        f"{last['sequence']} ({last['update']}) was verified on this computer")
            data["manifest"] = dict(sequence=sequence, update=manifest["update"],
                                    generated_at=manifest["generated_at"], expires=manifest["expires"])
        self._state.update(advance)
        self._active = set(manifest["signing_keys"]) - set(revoked["keys"])
        return manifest

    def _leaderboard(self, mid):
        require(self._active is not None, "Read the manifest first")
        state = self._state.read()
        payload, _ = self._keyring.open(self._json(f"maps/{mid}/leaders.signed.json"), "leaderboards",
                                        set(state["revoked_keys"]), self._active)
        board = decode(payload)
        require(isinstance(board, dict) and board.get("map") == mid, "Leaderboard for the wrong map")
        sequence = _trust.counter(board.get("sequence"), "leaderboard sequence")
        expires = _trust.parse_time(board.get("expires"), "leaderboard expires")
        require(_trust._now() < expires, f"The signed leaderboard for {mid} expired at {board['expires']}")
        digest = sha256(payload).hexdigest()

        def advance(data):
            last = data["leaderboards"].get(mid)
            if last is not None:
                require(sequence > last["sequence"] or (sequence == last["sequence"] and digest == last["sha256"]),
                        f"Rollback: leaderboard sequence {sequence} for {mid} after sequence "
                        f"{last['sequence']} was verified on this computer")
            data["leaderboards"][mid] = dict(sequence=sequence, sha256=digest)
        self._state.update(advance)
        return board

    def _map(self, name, update):
        # Reuse just the name index while allowing independent leaderboard updates.
        if self._map_index is None or self._map_index[0] != update:
            index = self._json("index/maps.json")
            slugs = index["slugs"]
            self._map_index = (update, slugs, {mid: slug for slug, mid in slugs.items()
                                               if mid in index["ids"]})
        _, slugs, names = self._map_index
        mid = slugs.get(name, name)
        if mid not in names:
            raise LookupError(f"Unknown map {name!r}")
        require(re.fullmatch("M[0-9]{6,}|local-(?:group|loop)-multiplication", mid), "Invalid map ID")
        return mid, names[mid]

    def _record(self, kind, name, update):
        """Read an active selector record. IDs avoid the large collection indexes."""
        pattern = {"algorithm": "A", "circuit": "C", "kernel": "K"}[kind] + "[0-9]{6,}"
        key = name
        if not re.fullmatch(pattern, name):
            if kind == "kernel":
                raise LookupError(f"Unknown kernel {name!r}")
            cached = self._selector_slugs.get(kind)
            if cached is None or cached[0] != update:
                index = self._json(f"index/{kind}s.json", 64 << 20)
                require(index.get("collection") == kind + "s" and isinstance(index.get("slugs"), dict),
                        f"Invalid {kind} index")
                cached = self._selector_slugs[kind] = (update, index["slugs"])
            key = cached[1].get(name)
            if key is None:
                raise LookupError(f"Unknown {kind} {name!r}")
            require(isinstance(key, str) and re.fullmatch(pattern, key), f"Invalid {kind} ID")
        try:
            record = self._json(f"{kind}s/{key}.json")
        except FileNotFoundError as exc:
            raise LookupError(f"Unknown {kind} {name!r}") from exc
        require(isinstance(record, dict) and record.get("id") == key, f"Wrong {kind} record for {key}")
        if "retired" in record.get("_meta", {}):
            raise LookupError(f"Retired {kind} {key}")
        require(name == key or record.get("slug") == name, f"Inconsistent {kind} slug for {key}")
        return record

    def _descriptor(self, sha):
        require(_trust.DIGEST.fullmatch(sha), "Invalid artifact digest")
        state = self._state.read()
        require(sha not in state["revoked_artifacts"], f"Revoked artifact {sha}")
        payload, _ = self._keyring.open(self._json(f"artifacts/{sha}.json"), "artifacts",
                                        set(state["revoked_keys"]), self._active)
        desc = decode(payload)
        require(isinstance(desc, dict) and set(desc) <= DESCRIPTOR_FIELDS,
                "Unrecognized native requirements")
        require(desc["sha256"] == sha, "Descriptor digest mismatch")
        if self._loopback:
            require(desc["url"] == f"{self.url}/binaries/{sha}.so", "Descriptor URL mismatch")
        else:
            self._target(desc["url"], True)
        require(type(desc["size_bytes"]) is int and 0 < desc["size_bytes"] <= 64 << 20,
                "Invalid artifact size")
        require(sys.platform == desc["os"] == "linux" and desc["architecture"] == platform.machine()
                and desc["format"] == "so" and desc["abi_version"] == 3,
                "Incompatible artifact platform or ABI")
        problem = libc_problem(desc)
        require(problem is None, f"Incompatible C library: {problem}")
        require(re.fullmatch("[a-f0-9]{40}", desc["source_revision"]), "Invalid source revision")
        return desc

    def _library(self, desc):
        sha, size = desc["sha256"], desc["size_bytes"]
        folder = _trust.private_folder(self.cache_dir)
        path = folder / (sha + ".so")

        def check(raw):
            require(len(raw) == size and sha256(raw).hexdigest() == sha,
                    "Native library size or SHA-256 mismatch")

        if not path.exists():
            raw = self._download(desc["url"], size, asset=True)
            check(raw)
            tmp = tempfile.NamedTemporaryFile(dir=folder, delete=False)
            try:
                with tmp:
                    tmp.write(raw)
                os.replace(tmp.name, path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)

        # Keep the verified inode open through dlopen, including on cache hits.
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        handle = os.fdopen(fd, "rb")
        try:
            st = os.fstat(fd)
            require(stat.S_ISREG(st.st_mode) and st.st_size == size, "Invalid cached library")
            check(handle.read(size + 1))
            return handle
        except BaseException:
            handle.close()
            raise
