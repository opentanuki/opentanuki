"""Loopback-only v1 transport for the development build."""
from base64 import b64decode
from hashlib import sha256
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import platform
import re
import stat
import sys
import tempfile

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey


class VerificationError(ValueError):
    """The API response or downloaded artifact does not match its trust policy."""


def require(condition, message):
    if not condition:
        raise VerificationError(message)


def decode(data):
    def unique(pairs):
        document = dict(pairs)
        require(len(document) == len(pairs), "Duplicate JSON key")
        return document
    return json.loads(data.decode("utf-8"), object_pairs_hook=unique)


class Client:
    """Pin the test server's public key from a local file outside the served tree."""

    def __init__(self, config, *, cache_dir=None):
        config = decode(Path(config).read_bytes())
        self.url = config["url"]
        self._defaults = config.get("defaults", {})
        self._map_index = None
        port = re.fullmatch(r"http://127[.]0[.]0[.]1:([0-9]{1,5})/v1", self.url)
        require(port and 0 < int(port[1]) <= 65535, "Expected the local IPv4 v1 API")
        self._port = int(port[1])
        key_bytes = b64decode(config["public_key"], validate=True)
        self._key = Ed25519PublicKey.from_public_bytes(key_bytes)
        self._key_hash = sha256(key_bytes).hexdigest()
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home()/".cache"))
        self.cache_dir = Path(cache_dir) if cache_dir is not None else base/"opentanuki"/"v1"

    def _cache(self):
        folder = self.cache_dir.absolute()
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = folder.lstat()
        require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()
                and not (info.st_mode & 0o077), "Expected a private kernel cache directory")
        return folder

    def _read(self, path, limit):
        # A direct connection does not use proxy settings or follow redirects.
        conn = HTTPConnection("127.0.0.1", self._port, timeout=10)
        try:
            conn.request("GET", "/v1/" + path)
            response = conn.getresponse()
            if response.status != 200:
                raise OSError(f"GET {path} returned HTTP {response.status}")
            data = response.read(limit + 1)
            require(len(data) <= limit, f"Oversize response for {path}")
            return data
        finally:
            conn.close()

    def _json(self, path):
        return decode(self._read(path, 4 << 20))

    def _manifest(self):
        manifest = self._json("manifest.json")
        require(manifest["api_version"] == "1.0.0", "Unsupported API version")
        # Monotone per-key markers persist across clients without scanning the cache.
        folder = self._cache()
        marker = folder / ("revoked-" + self._key_hash)
        revoked = manifest["revocations"]
        if "local" in revoked["keys"]:
            marker.touch(mode=0o600)
        for digest in revoked["artifacts"]:
            require(re.fullmatch("[0-9a-f]{64}", digest), "Invalid revocation")
            (folder / f"revoked-{self._key_hash}-{digest}").touch(mode=0o600)
        require("local" in manifest["signing_keys"] and not marker.exists(),
                "Inactive local signing key")
        return manifest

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
            raise LookupError(f"Unknown map {name}")
        require(re.fullmatch("M[0-9]{6,}", mid), "Invalid map ID")
        return mid, names[mid]

    def _descriptor(self, sha):
        require(re.fullmatch("[0-9a-f]{64}", sha), "Invalid artifact digest")
        require(not (self._cache() / f"revoked-{self._key_hash}-{sha}").exists(), "Revoked artifact")
        env = self._json(f"artifacts/{sha}.json")
        require(env["key_id"] == "local", "Unknown signing key")
        payload = b64decode(env["payload"], validate=True)
        try:
            self._key.verify(b64decode(env["signature"], validate=True), payload)
        except InvalidSignature as exc:
            raise VerificationError("Invalid artifact signature") from exc
        desc = decode(payload)
        require(desc["sha256"] == sha and desc["url"] == f"{self.url}/binaries/{sha}.so",
                "Descriptor digest or URL mismatch")
        require(type(desc["size_bytes"]) is int and 0 < desc["size_bytes"] <= 64 << 20,
                "Invalid artifact size")
        require(sys.platform == desc["os"] == "linux" and desc["architecture"] == platform.machine()
                and desc["format"] == "so" and desc["abi_version"] == 3,
                "Incompatible artifact platform or ABI")
        require(re.fullmatch("[a-f0-9]{40}", desc["source_revision"]), "Invalid source revision")
        require(set(desc) <= {"sha256", "url", "size_bytes", "format", "os", "architecture",
                              "abi_version", "source_revision", "exports"},
                "Unrecognized native requirements")
        return desc

    def _library(self, desc):
        sha, size = desc["sha256"], desc["size_bytes"]
        folder = self._cache()
        path = folder / (sha + ".so")

        def check(raw):
            require(len(raw) == size and sha256(raw).hexdigest() == sha,
                    "Native library size or SHA-256 mismatch")

        if not path.exists():
            raw = self._read("binaries/" + sha + ".so", size)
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
