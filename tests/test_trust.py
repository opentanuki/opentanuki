"""Signed manifests and leaderboards, rollback counters, expiry, revocations and offline errors."""
from base64 import b64encode
from datetime import datetime, timedelta, timezone
from http.client import HTTPConnection
import json
from unittest.mock import patch

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import numpy as np
import opentanuki as ot
from opentanuki import _trust
from tools import local_site
from .local import LocalAPI


class Trust(LocalAPI):
    def envelope(self, path):
        return self.document(path.replace(".json", ".signed.json"))

    def serve(self, path, envelope):
        return patch.dict(self.server.files, {path.replace(".json", ".signed.json"): local_site.encode(envelope)})

    def test_manifest_signature(self):
        env = self.envelope("manifest.json")
        forged = dict(json.loads(self.server.files["manifest.json"]), signing_keys=["local", "other"])
        with self.serve("manifest.json", dict(env, payload=b64encode(local_site.encode(forged)).decode())):
            with self.assertRaisesRegex(ot.VerificationError, "No valid manifest signature: invalid signature"):
                self.get()
        with self.serve("manifest.json", dict(env, key_id="unknown")):
            with self.assertRaisesRegex(ot.VerificationError, "unknown key 'unknown'"):
                self.get()
        other = Ed25519PrivateKey.generate()
        with self.serve("manifest.json", dict(local_site.sign(other, forged))):
            with self.assertRaisesRegex(ot.VerificationError, "invalid signature by 'local'"):
                self.get()
        self.assertEqual([p for p in self.server.requests if not p.endswith("manifest.signed.json")], [])

    def test_leaderboard_signature_and_role(self):
        env = self.envelope(self.board)
        board = dict(self.document(self.board), stability={})
        with self.serve(self.board, dict(env, payload=b64encode(local_site.encode(board)).decode())):
            with self.assertRaisesRegex(ot.VerificationError, "No valid leaderboards signature"):
                self.get()
        limited = {"local": dict(public_key=self.server.keys["local"], roles=["manifest", "artifacts"])}
        self.client = self.new_client(trusted_keys=limited)
        with self.assertRaisesRegex(ot.VerificationError, "may not sign leaderboards"):
            self.get()
        # An explicit kernel needs no leaderboard, so the role limit does not matter there.
        self.assertEqual(self.get(kernel="K000031").kernel, "K000031")

    def test_signing_key_must_be_active(self):
        with self.alter("manifest.json", lambda d: d.update(signing_keys=["successor"])):
            with self.assertRaisesRegex(ot.VerificationError, "not active"):
                self.get()

    def test_rotation_envelope(self):
        """During a rotation the server signs with both keys, and either key suffices."""
        successor = Ed25519PrivateKey.generate()
        manifest = dict(json.loads(self.server.files["manifest.json"]), sequence=next(self.server.sequence),
                        signing_keys=["local", "successor"])
        payload = local_site.encode(manifest)
        signatures = [dict(key_id="successor", signature=b64encode(successor.sign(payload)).decode()),
                      dict(key_id="local", signature=local_site.sign(self.server.key, manifest)["signature"])]
        both = dict(payload=b64encode(payload).decode(), signatures=signatures)
        new_only = dict(both, signatures=signatures[:1])
        keys = dict(self.server.keys, successor=b64encode(successor.public_key().public_bytes_raw()).decode())
        with self.serve("manifest.json", both):
            self.assertEqual(self.get().update, manifest["update"])
            self.client = self.new_client(trusted_keys=keys)
            self.assertEqual(self.get().update, manifest["update"])
        with self.serve("manifest.json", new_only):
            self.assertEqual(self.get().update, manifest["update"])
            self.client = self.new_client()
            with self.assertRaisesRegex(ot.VerificationError, "unknown key 'successor'"):
                self.get()

    def test_manifest_rollback(self):
        old = self.envelope("manifest.json")
        self.get()
        with self.alter("manifest.json", lambda d: None):
            self.get()
        with self.serve("manifest.json", old):
            with self.assertRaisesRegex(ot.VerificationError, "Rollback: manifest sequence"):
                self.get()
        # The same counter with different content is also a rollback.
        state, = self.state.glob("*.json")
        current = json.loads(self.server.files["manifest.json"])
        conflict = dict(current, update="another-update", sequence=json.loads(state.read_text())["manifest"]["sequence"])
        with self.serve("manifest.json", local_site.sign(self.server.key, conflict)):
            with self.assertRaisesRegex(ot.VerificationError, "Rollback"):
                self.get()

    def test_leaderboard_rollback(self):
        old = self.envelope(self.board)
        with self.alter(self.board, lambda d: None):
            self.get()
        with self.serve(self.board, old):
            with self.assertRaisesRegex(ot.VerificationError, "Rollback: leaderboard sequence"):
                self.get()
        # Explicit kernels do not read the leaderboard.
        self.assertEqual(self.get(kernel="K000046").kernel, "K000046")

    def test_expiry(self):
        self.get()
        later = datetime.now(timezone.utc) + timedelta(days=365)
        with patch.object(_trust, "_now", return_value=later):
            with self.assertRaisesRegex(ot.VerificationError, "manifest expired"):
                self.get()
        past = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
        with self.alter(self.board, lambda d: d.update(expires=past)):
            with self.assertRaisesRegex(ot.VerificationError, "leaderboard for M000001 expired"):
                self.get()
        with self.alter(self.board, lambda d: d.update(expires="tomorrow")):
            with self.assertRaisesRegex(ot.VerificationError, "Invalid UTC time"):
                self.get()

    def test_revocations_live_in_the_state_directory(self):
        with self.alter("manifest.json", lambda d: d["revocations"]["artifacts"].append("f"*64)):
            self.get()
        state, = self.state.glob("*.json")
        data = json.loads(state.read_text())
        self.assertEqual(data["revoked_artifacts"], ["f"*64])
        self.assertEqual(data["url"], self.server.url)
        self.assertGreater(data["manifest"]["sequence"], 1)
        self.assertIn("M000001", data["leaderboards"])
        self.assertEqual(oct(self.state.stat().st_mode & 0o777), "0o700")
        self.assertFalse([p for p in self.cache.iterdir() if p.name.startswith("revoked")])

    def test_offline_error_names_the_cached_update(self):
        refused = ConnectionRefusedError(111, "Connection refused")
        with patch.object(HTTPConnection, "connect", side_effect=refused):
            with self.assertRaisesRegex(ot.OfflineError, "No catalogue update has been verified"):
                self.get()
        mul = self.get()
        with patch.object(HTTPConnection, "connect", side_effect=refused):
            with self.assertRaises(ot.OfflineError) as caught:
                self.get()
            # Bound kernels keep working.
            one = np.eye(4)[0]
            np.testing.assert_array_equal(mul(one, one), one)
        message = str(caught.exception)
        self.assertIn(mul.update, message)
        self.assertIn("ConnectionRefusedError", message)
        self.assertIn(self.server.url, message)
        self.assertIsInstance(caught.exception, ConnectionError)
        self.assertIsInstance(caught.exception.__cause__, ConnectionRefusedError)

    def test_http_errors_are_not_offline(self):
        with patch.dict(self.server.files):
            del self.server.files["maps/M000001/kernels.json"]
            with self.assertRaisesRegex(OSError, "HTTP 404") as caught:
                self.get()
        self.assertNotIsInstance(caught.exception, ot.OfflineError)
