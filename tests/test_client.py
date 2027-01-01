"""Client policy, argument checks and packaging, without a server or network."""
from base64 import b64encode
import importlib.metadata
import os
from pathlib import Path
import ssl
import tempfile
import unittest
from unittest.mock import patch

try:
    import tomllib
except ImportError:  # Python 3.10
    tomllib = None

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import numpy as np
import opentanuki as ot
from opentanuki import _api, _keys, _trust, domains

KEY = b64encode(Ed25519PrivateKey.generate().public_key().public_bytes_raw()).decode()
SHIPPED = {"ot-test-1": dict(public_key=KEY, roles=["manifest", "leaderboards", "artifacts"])}


class Response:
    def __init__(self, status, body=b"", location=None):
        self.status, self.body, self.location = status, body, location

    def getheader(self, name):
        return self.location if name == "Location" else None

    def read(self, limit):
        return self.body[:limit]


class Connection:
    """Replays canned responses and records each request."""

    def __init__(self, log, responses, host):
        self.log, self.responses, self.host = log, responses, host

    def request(self, method, path, headers):
        self.log.append((self.host, path))
        if isinstance(self.responses[0], BaseException):
            raise self.responses.pop(0)

    def getresponse(self):
        return self.responses.pop(0)

    def close(self):
        pass


class ClientPolicy(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def https(self):
        with patch.object(_keys, "KEYS", SHIPPED):
            return ot.Client(state_dir=self.tmp/"state", cache_dir=self.tmp/"cache")

    def replay(self, client, *responses):
        log, queue = [], list(responses)
        client._connect = lambda scheme, host, port: Connection(log, queue, (scheme, host, port))
        return log

    def test_production_key(self):
        self.assertEqual(_keys.KEYS, {"ot-v1-a": dict(
            public_key="sefSnLa2Xz2E1UZfVhszDkqImPwthkZKqYBNT/u8Tpc=",
            roles=["manifest", "leaderboards", "artifacts"])})
        client = ot.Client(state_dir=self.tmp/"state", cache_dir=self.tmp/"cache")
        self.assertEqual(client.url, "https://opentanuki.github.io/api/v1")
        # The right key ID alone does not grant trust.
        signed = Ed25519PrivateKey.generate().sign(b"{}")
        forged = dict(key_id="ot-v1-a", payload="e30=", signature=b64encode(signed).decode())
        for role in _trust.ROLES:
            with self.subTest(role=role), self.assertRaises(ot.VerificationError):
                client._keyring.open(forged, role)

    @patch.object(_keys, "KEYS", {})
    def test_missing_trust_fails_closed(self):
        with self.assertRaisesRegex(ot.VerificationError, "ships no trusted signing keys"):
            ot.Client()

    @patch.object(_keys, "KEYS", {})
    def test_configuration_files_grant_no_trust(self):
        config = self.tmp/"client.json"
        config.write_text('{"url": "http://127.0.0.1:9/v1", "public_key": "%s"}' % KEY)
        with patch.dict(os.environ, OPENTANUKI_CONFIG=str(config)), patch.object(ot.algorithm, "_default", None):
            with self.assertRaisesRegex(ot.VerificationError, "ships no trusted signing keys"):
                ot.algorithm.get(map="quaternion-multiplication")
        with self.assertRaises(ot.VerificationError):
            ot.Client(str(config))

    def test_approved_api_hosts(self):
        self.assertEqual(ot.Client("https://api.opentanuki.com/v1").url, "https://api.opentanuki.com/v1")
        with patch.object(_keys, "KEYS", SHIPPED):
            for url in ("http://api.opentanuki.com/v1", "https://example.org/v1", "https://api.opentanuki.com:8443/v1",
                        "https://user@api.opentanuki.com/v1", "https://api.opentanuki.com/v2",
                        "https://api.opentanuki.com/v1?x=1", "http://localhost:8000/v1", "http://127.0.0.1:0/v1"):
                with self.subTest(url=url), self.assertRaises(ot.VerificationError):
                    ot.Client(url)
            with self.assertRaises(TypeError):
                ot.Client(Path("https://api.opentanuki.com/v1"))

    def test_pages_project_path(self):
        base = "https://opentanuki.github.io/api/v1"
        with patch.object(_keys, "KEYS", SHIPPED):
            client = ot.Client(base, state_dir=self.tmp/"state", cache_dir=self.tmp/"cache")
            log = self.replay(client, Response(200, b"{}"))
            client._json("manifest.signed.json")
            self.assertEqual(log, [(("https", "opentanuki.github.io", 443), "/api/v1/manifest.signed.json")])
            for other in ("https://opentanuki.github.io/v1", "https://opentanuki.github.io/another/v1",
                          base + "?redirect", base + "/../v1"):
                with self.assertRaises(ot.VerificationError):
                    ot.Client(other)
            with self.assertRaises(ot.VerificationError):
                ot.Client(base, trusted_keys={"k": KEY})
            with self.assertRaises(ot.VerificationError):
                client._target(base + "/../../other", False)

    def test_custom_keys_only_for_loopback(self):
        with self.assertRaisesRegex(ot.VerificationError, "loopback"):
            ot.Client("https://api.opentanuki.com/v1", trusted_keys={"k": KEY})
        client = ot.Client("http://127.0.0.1:8000/v1", trusted_keys={"k": KEY}, state_dir=self.tmp)
        self.assertEqual(client.url, "http://127.0.0.1:8000/v1")

    def test_keyring_validation(self):
        for keys in ({"bad id!": KEY}, {"k": "not base64"}, {"k": b64encode(b"short").decode()},
                     {"k": dict(public_key=KEY, roles=["everything"])}, {"k": dict(public_key=KEY, roles=[])},
                     {"k": dict(public_key=KEY)}):
            with self.subTest(keys=keys), self.assertRaises(ot.VerificationError):
                _trust.Keyring(keys)
        with self.assertRaises(TypeError):
            _trust.Keyring([KEY])

    def test_documents_never_follow_redirects(self):
        client = self.https()
        log = self.replay(client, Response(302, location="https://api.opentanuki.com/v1/other.json"))
        with self.assertRaisesRegex(OSError, "HTTP 302"):
            client._json("manifest.json")
        self.assertEqual(log, [(("https", "opentanuki.github.io", 443), "/api/v1/manifest.json")])

    def test_asset_redirects_stay_on_approved_hosts(self):
        client = self.https()
        url = "https://github.com/opentanuki/kernels/releases/download/v1/lib.so"
        log = self.replay(client, Response(302, location="https://release-assets.githubusercontent.com/a?sig=1"),
                          Response(200, b"bytes"))
        self.assertEqual(client._download(url, 5, asset=True), b"bytes")
        self.assertEqual(log[1], (("https", "release-assets.githubusercontent.com", 443), "/a?sig=1"))
        for location in ("https://evil.example/lib.so", "http://github.com/lib.so"):
            self.replay(client, Response(302, location=location))
            with self.subTest(location=location), self.assertRaisesRegex(ot.VerificationError, "Unapproved"):
                client._download(url, 5, asset=True)
        self.replay(client, *[Response(302, location=url)] * 4)
        with self.assertRaisesRegex(ot.VerificationError, "Too many redirects"):
            client._download(url, 5, asset=True)
        self.replay(client, Response(200, b"too long"))
        with self.assertRaisesRegex(ot.VerificationError, "Oversize"):
            client._download(url, 5, asset=True)
        for bad in ("https://evil.example/lib.so", "http://github.com/lib.so"):
            with self.assertRaisesRegex(ot.VerificationError, "Unapproved"):
                client._download(bad, 5, asset=True)
        with self.assertRaisesRegex(ot.VerificationError, "Unapproved"):
            client._download(url, 5)

    def test_tls_failures_are_verification_errors(self):
        client = self.https()
        self.replay(client, ssl.SSLCertVerificationError("certificate verify failed"))
        with self.assertRaisesRegex(ot.VerificationError, "TLS verification failed"):
            client._json("manifest.json")

    def test_offline_error(self):
        client = self.https()
        self.replay(client, TimeoutError("timed out"))
        with self.assertRaisesRegex(ot.OfflineError, "No catalogue update has been verified") as caught:
            client._json("manifest.json")
        self.assertIn("TimeoutError", str(caught.exception))
        client._state.update(lambda d: d.update(manifest=dict(
            sequence=7, update="u-123", generated_at="2026-12-29T00:00:00+00:00",
            expires="2027-01-29T00:00:00+00:00")))
        self.replay(client, ConnectionRefusedError(111, "Connection refused"))
        with self.assertRaisesRegex(ot.OfflineError, "u-123 [(]sequence 7, published 2026-12-29"):
            client._json("manifest.json")

    def test_state_and_cache_locations(self):
        with patch.dict(os.environ, XDG_STATE_HOME=str(self.tmp/"s"), XDG_CACHE_HOME=str(self.tmp/"c")), \
                patch.object(_keys, "KEYS", SHIPPED):
            client = ot.Client()
        self.assertEqual(client._state.path.parent, self.tmp/"s"/"opentanuki"/"v1")
        self.assertEqual(client.cache_dir, self.tmp/"c"/"opentanuki"/"v1")
        with patch.dict(os.environ, XDG_STATE_HOME="relative", HOME=str(self.tmp)), \
                patch.object(_keys, "KEYS", SHIPPED):
            client = ot.Client()
        self.assertEqual(client._state.path.parent, self.tmp/".local"/"state"/"opentanuki"/"v1")

    def test_libc_requirements(self):
        with patch("platform.libc_ver", return_value=("glibc", "2.31")):
            self.assertIsNone(_api.libc_problem({}))
            self.assertIsNone(_api.libc_problem(dict(libc="glibc", minimum_libc="2.17")))
            self.assertIsNone(_api.libc_problem(dict(minimum_libc="2.31")))
            self.assertIn("needs glibc 2.35", _api.libc_problem(dict(minimum_libc="2.35")))
            self.assertIn("needs musl", _api.libc_problem(dict(libc="musl")))
            self.assertEqual(_api.libc_problem(dict(minimum_libc="new")), "invalid minimum_libc")
        with patch("platform.libc_ver", return_value=("", "")):
            self.assertIsNotNone(_api.libc_problem(dict(minimum_libc="2.17")))
            self.assertIsNotNone(_api.libc_problem(dict(libc="glibc")))


class Arguments(unittest.TestCase):
    """Argument errors come before any network access."""

    def get(self, **kw):
        return ot.algorithm.get(**dict(dict(map="quaternion-multiplication"), **kw))

    def test_types(self):
        with self.assertRaisesRegex(TypeError, "map=.*algorithm=.*circuit=.*kernel="):
            ot.algorithm.get()
        for kw in (dict(algorithm=1), dict(circuit=[]), dict(algorithm=""), dict(circuit="")):
            with self.subTest(kw=kw), self.assertRaises(TypeError):
                ot.algorithm.get(**kw)
        for kw in (dict(map=1), dict(map=""), dict(map=None), dict(strategy=1), dict(backend=b"scalar"),
                   dict(kernel=31), dict(profile_id=3), dict(error_metric=["relative-l2"]),
                   dict(normalization=2), dict(batch_size=True), dict(batch_size=4096.0),
                   dict(client="https://api.opentanuki.com/v1"), dict(max_observed_error="1e-9"),
                   dict(max_mean_error=True), dict(max_proven_error=[1e-9]), dict(dtype="float128")):
            with self.subTest(kw=kw), self.assertRaises(TypeError):
                self.get(**kw)

    def test_values(self):
        cases = [(dict(strategy="quickest"), "Valid strategies: most-stable [(]the default[)], fastest"),
                 (dict(backend="sse9"), "Valid backends: scalar, sse2, avx2, avx512, neon"),
                 (dict(batch_size=0), "positive"), (dict(max_observed_error=-1.0), "nonnegative"),
                 (dict(max_mean_error=float("nan")), "finite"), (dict(strategy="fastest", kernel="K000031"), "either"),
                 (dict(kernel="K000031", batch_size=4096), "profile"), (dict(batch_size=4096), "fastest"),
                 (dict(strategy="fastest", error_metric="relative-l2"), "tolerances")]
        for kw, message in cases:
            with self.subTest(kw=kw), self.assertRaisesRegex(ValueError, message):
                self.get(**kw)


class Polynomials(unittest.TestCase):
    def params(self, dtype):
        return dtype.metadata["opentanuki.v1"]

    def test_equivalent_forms(self):
        for text, mapping in [("x^2 + 1", {2: 1, 0: 1}), ("t**2+1", {0: 1, 2: 1}), ("1 + x^2", {2: 1, 0: 1}),
                              ("x^2 - 1", {2: 1, 0: 2}), ("x^2 + 2*x + 2", {2: 1, 1: 2, 0: 2}),
                              ("x^2+2x+2", {2: 1, 1: 2, 0: 2}), ("x", {1: 1})]:
            with self.subTest(text=text):
                self.assertEqual(self.params(ot.GF(3, text)), self.params(ot.GF(3, mapping)))
        self.assertEqual(ot.GF(3, "x^2 + 1").names, ("c0", "c1"))
        self.assertEqual(self.params(ot.Zmod(8, "x^2")), self.params(ot.Zmod(8, {2: 1})))
        self.assertEqual(self.params(ot.GF(7, modulus="x")), self.params(ot.GF(7)))
        self.assertEqual(domains.resolve(ot.GF(3, "x^2+1"))[1], "gf32")

    def test_lists_are_ambiguous(self):
        for modulus in ([1, 0, 1], (1, 0, 1), np.array([1, 0, 1]), 5):
            with self.subTest(modulus=modulus), self.assertRaisesRegex(TypeError, "mapping from exponents"):
                ot.GF(3, modulus)

    def test_invalid_polynomials(self):
        for modulus in ("x^2 + 4", "2x^2 + 1", "x^2 + y", "x^2 + x^2 + 1", "x^13 + 1", "1 2", "", "x^", "x^2 1",
                        "2^3", "+", "x^2 + -1", {2: 1, 0: -1}, {2: 1, -1: 1}, {2: 2}, {0: 1}):
            with self.subTest(modulus=modulus), self.assertRaises(ValueError):
                ot.GF(3, modulus)
        for modulus in ({2: True}, {2.0: 1}, {"2": 1}):
            with self.subTest(modulus=modulus), self.assertRaises(TypeError):
                ot.GF(3, modulus)
        with self.assertRaises(TypeError):
            ot.GF(True)


class Packaging(unittest.TestCase):
    @unittest.skipIf(tomllib is None, "needs tomllib")
    def test_single_version(self):
        pyproject = tomllib.loads((Path(__file__).parents[1]/"pyproject.toml").read_text())
        self.assertNotIn("version", pyproject["project"])
        self.assertIn("version", pyproject["project"]["dynamic"])
        self.assertEqual(pyproject["tool"]["setuptools"]["dynamic"]["version"],
                         {"attr": "opentanuki._version.__version__"})
        self.assertEqual(ot.__version__, importlib.metadata.version("opentanuki"))

    def test_platform_metadata(self):
        classifiers = importlib.metadata.metadata("opentanuki").get_all("Classifier")
        self.assertIn("Operating System :: POSIX :: Linux", classifiers)
        self.assertNotIn("Operating System :: OS Independent", classifiers)
        self.assertIn("libc", _api.DESCRIPTOR_FIELDS)
        self.assertIn("minimum_libc", ot.algorithm._ARTIFACT_FIELDS)
