"""Trust policy: shipped keys, signed envelopes and persistent client state."""
from base64 import b64decode
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import tempfile

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

ROLES = frozenset({"manifest", "leaderboards", "artifacts"})
DIGEST = re.compile("[0-9a-f]{64}")
KEY_ID = re.compile("[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
UTC_TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:[.][0-9]{3}|[.][0-9]{6})?(?:Z|[+]00:00)")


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
    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=unique)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise VerificationError(f"Malformed JSON: {exc}") from exc


def _now():
    return datetime.now(timezone.utc)


def parse_time(value, field):
    require(isinstance(value, str) and UTC_TIME.fullmatch(value), f"Invalid UTC time in {field}")
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def counter(value, field):
    require(type(value) is int and value >= 1, f"Invalid {field}")
    return value


class Keyring:
    """Ed25519 public keys by key ID, each limited to a set of roles."""

    def __init__(self, keys):
        if not isinstance(keys, dict):
            raise TypeError("Expected trusted keys as a dict from key ID to public key")
        self._keys = {}
        for kid, spec in keys.items():
            require(isinstance(kid, str) and KEY_ID.fullmatch(kid), f"Invalid key ID {kid!r}")
            if isinstance(spec, str):
                spec = dict(public_key=spec, roles=sorted(ROLES))
            require(isinstance(spec, dict) and set(spec) == {"public_key", "roles"},
                    f"Expected public_key and roles for key {kid}")
            roles = frozenset(spec["roles"])
            require(roles and roles <= ROLES, f"Unknown role for key {kid}")
            try:
                raw = b64decode(spec["public_key"], validate=True)
            except (TypeError, ValueError) as exc:
                raise VerificationError(f"Invalid public key {kid}") from exc
            require(len(raw) == 32, f"Invalid public key {kid}")
            self._keys[kid] = (Ed25519PublicKey.from_public_bytes(raw), roles)

    def __bool__(self):
        return bool(self._keys)

    def open(self, envelope, role, revoked=(), active=None):
        """Return the payload and key ID of the first valid signature for role."""
        require(isinstance(envelope, dict), "Expected a signature envelope")
        if "signatures" in envelope:
            require(set(envelope) == {"payload", "signatures"} and isinstance(envelope["signatures"], list)
                    and 1 <= len(envelope["signatures"]) <= 8, "Invalid signature envelope")
            signatures = []
            for item in envelope["signatures"]:
                require(isinstance(item, dict) and set(item) == {"key_id", "signature"},
                        "Invalid signature envelope")
                signatures.append((item["key_id"], item["signature"]))
        else:
            require(set(envelope) == {"key_id", "payload", "signature"}, "Invalid signature envelope")
            signatures = [(envelope["key_id"], envelope["signature"])]
        try:
            payload = b64decode(envelope["payload"], validate=True)
        except (TypeError, ValueError) as exc:
            raise VerificationError("Invalid envelope payload") from exc
        problems = []
        for kid, signature in signatures:
            if not isinstance(kid, str) or kid not in self._keys:
                problems.append(f"unknown key {kid!r}")
            elif kid in revoked:
                problems.append(f"revoked key {kid!r}")
            elif active is not None and kid not in active:
                problems.append(f"key {kid!r} is not active in the manifest")
            elif role not in self._keys[kid][1]:
                problems.append(f"key {kid!r} may not sign {role}")
            else:
                try:
                    self._keys[kid][0].verify(b64decode(signature, validate=True), payload)
                    return payload, kid
                except (InvalidSignature, TypeError, ValueError):
                    problems.append(f"invalid signature by {kid!r}")
        raise VerificationError(f"No valid {role} signature: " + "; ".join(problems))


def private_folder(path):
    folder = Path(path).absolute()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = folder.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not (info.st_mode & 0o077),
            f"Expected a private directory (mode 0700) at {folder}")
    return folder


def xdg(variable, fallback):
    value = os.environ.get(variable, "")
    return Path(value) if os.path.isabs(value) else Path.home() / fallback


class State:
    """Revocations and rollback counters for one API, shared by all processes.

    Revocations are cumulative and survive cache cleaning and package upgrades.
    """

    def __init__(self, folder, url):
        self.folder = Path(folder)
        self.url = url
        self.path = self.folder / (sha256(url.encode()).hexdigest()[:16] + ".json")

    def _empty(self):
        return dict(format=1, url=self.url, revoked_keys=[], revoked_artifacts=[], manifest=None,
                    leaderboards={})

    def read(self):
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return self._empty()
        data = decode(raw)
        require(isinstance(data, dict) and data.get("format") == 1 and data.get("url") == self.url
                and set(data) == set(self._empty()), f"Unrecognized client state in {self.path}")
        return data

    @contextmanager
    def _locked(self):
        folder = private_folder(self.folder)
        with open(folder / ".lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield folder

    def update(self, change):
        """Apply change to the current state and save it atomically."""
        with self._locked() as folder:
            data = self.read()
            change(data)
            tmp = tempfile.NamedTemporaryFile(dir=folder, delete=False, prefix=".state-")
            try:
                with tmp:
                    tmp.write(json.dumps(data, sort_keys=True, indent=1).encode())
                os.replace(tmp.name, self.path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
            return data
