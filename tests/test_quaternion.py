"""Exercise the real loopback API and upstream C kernels, including cache misses."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

import numpy as np
import opentanuki as ot
from tools import local_site


def reference(x, y):
    """Independent Hamilton product, evaluated in double precision."""
    x, y = x.astype(np.float64), y.astype(np.float64)
    a, u = x[..., :1], x[..., 1:]
    b, v = y[..., :1], y[..., 1:]
    return np.concatenate((a*b - (u*v).sum(axis=-1, keepdims=True),
                           a*v + b*u + np.cross(u, v)), axis=-1)


class Quaternion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.built = local_site.build()
        cls.server = local_site.site(cls.built)
        cls.addClassCleanup(cls.server.server_close)
        worker = Thread(target=cls.server.serve_forever, daemon=True)
        worker.start()
        cls.addClassCleanup(worker.join)
        cls.addClassCleanup(cls.server.shutdown)
        cls.sha = local_site.digest(cls.built[2])
        cls.descriptor = f"artifacts/{cls.sha}.json"
        cls.binary = f"binaries/{cls.sha}.so"
        cls.candidates = "maps/M000001/kernels.json"

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.config = Path(tmp.name)/"config.json"
        self.config.write_bytes(local_site.encode(self.server.config))
        self.cache = Path(tmp.name)/"cache"
        self.client = ot.Client(self.config, cache_dir=self.cache)
        self.server.requests.clear()

    def get(self, **kw):
        return ot.algorithm.get(map="quaternion-multiplication", client=self.client, **kw)

    def alter(self, path, change):
        data = json.loads(self.server.files[path])
        change(data)
        return patch.dict(self.server.files, {path: local_site.encode(data)})

    def test_cold_warm_and_reuse(self):
        mul = self.get()
        self.assertIsInstance(mul, ot.Kernel)
        self.assertEqual(mul.artifact, self.sha)
        self.assertEqual(mul.selection.strategy, "most-accurate")
        self.assertEqual(mul.dtype, np.float64)
        self.assertEqual(mul.map, "quaternion-multiplication")
        expected = ["/v1/"+p for p in ("manifest.json", "index/maps.json", self.candidates, self.board,
                                       self.descriptor, self.binary)]
        self.assertEqual(self.server.requests, expected)
        x = np.array([1., 2., 3., 4.])
        y = np.array([4., 3., 2., 1.])
        with patch.dict(self.server.files, {}, clear=True):
            for _ in range(100):
                np.testing.assert_array_equal(mul(x, y), [-12., 6., 24., 12.])
        self.assertEqual(self.server.requests, expected)
        self.server.requests.clear()
        other = ot.algorithm.get(map="M000001", client=ot.Client(self.config, cache_dir=self.cache))
        self.assertEqual(self.server.requests, expected[:-1])
        np.testing.assert_array_equal(other(x, y), mul(x, y))

    def test_basis_order(self):
        mul = self.get()
        one, i, j, k = np.eye(4)
        np.testing.assert_array_equal(mul(i, j), k)
        np.testing.assert_array_equal(mul(j, i), -k)
        np.testing.assert_array_equal(mul(i, i), -one)
        np.testing.assert_array_equal(mul(k, one), k)

    def test_all_available_backends(self):
        rng = np.random.default_rng(143)
        for dtype, tol in [(np.float32, 1e-5), (np.float64, 3e-14)]:
            for name in ["auto", *self.built[1]]:
                with self.subTest(dtype=dtype, backend=name):
                    try:
                        mul = self.get(dtype=dtype, backend=name)
                    except RuntimeError as exc:
                        if name in ("avx2", "avx512") and "unavailable on this CPU" in str(exc):
                            continue
                        raise
                    for shape in [(4,), (0, 4), (2, 0, 4), (17, 4), (3, 5, 4), (65539, 4)]:
                        x = rng.standard_normal(shape, dtype=dtype)
                        y = rng.standard_normal(shape, dtype=dtype)
                        x.flags.writeable = False
                        out = np.empty_like(x)
                        self.assertIs(mul(x, y, out=out), out)
                        np.testing.assert_allclose(out, reference(x, y), atol=tol, rtol=tol)
                        np.testing.assert_array_equal(mul(x, y), out)

    def test_explicit_kernel(self):
        mul = self.get(kernel="K000031")
        self.assertEqual(mul.kernel_for(1024), "K000031")
        self.assertIsNone(mul.selection)
        self.assertNotIn("/v1/"+self.board, self.server.requests)
        auto = self.get()
        x = np.arange(68.).reshape(17, 4)
        explicit = self.get(kernel=auto.kernel_for(17))
        np.testing.assert_array_equal(explicit(x, x), auto(x, x))
        with self.assertRaises(LookupError):
            self.get(kernel="K999999")

    def test_bad_inputs(self):
        mul = self.get()
        x = np.ones((4, 4))
        for bad in (x.tolist(), x.astype(np.float32), x.astype(">f8"), x.astype(int)):
            with self.assertRaises(TypeError):
                mul(x, bad)
        unaligned = np.ndarray(x.shape, dtype=x.dtype, buffer=bytearray(x.nbytes+1), offset=1)
        for bad in (np.array(1.), x[0], x.T, x[::-1], x[:2], np.ones((4, 3)), unaligned):
            with self.assertRaises(ValueError):
                mul(bad, x)
        with self.assertRaises(TypeError):
            mul(x, x, unexpected=True)
        with self.assertRaises(TypeError):
            mul(x)
        with self.assertRaises(TypeError):
            self.get(dtype=np.int64)

    def test_bad_outputs(self):
        mul = self.get()
        x = np.ones((5, 4))
        readonly = np.ones((4, 4))
        readonly.flags.writeable = False
        for out in (x[:4], x[1:], readonly, x, readonly.T):
            with self.assertRaises(ValueError):
                mul(x[:4], x[:4], out=out)
        with self.assertRaises(TypeError):
            mul(x, x, out=x.astype(np.float32))

    def test_signature(self):
        with self.alter(self.descriptor, lambda d: d.update(signature="AAAA")):
            with self.assertRaisesRegex(ot.VerificationError, "signature"):
                self.get()
        self.assertNotIn("/v1/"+self.binary, self.server.requests)

    def test_corrupt_download(self):
        raw = self.built[2]
        with patch.dict(self.server.files, {self.binary: bytes([raw[0] ^ 1])+raw[1:]}):
            with self.assertRaisesRegex(ot.VerificationError, "SHA-256"):
                self.get()
        self.assertFalse((self.cache/(self.sha+".so")).exists())

    def test_cached_bytes_and_live_handle(self):
        mul = self.get()
        tmp = self.cache/"changed"
        tmp.write_bytes(self.built[2][::-1])
        tmp.replace(self.cache/(self.sha+".so"))
        with self.assertRaisesRegex(ot.VerificationError, "SHA-256"):
            self.get()
        one = np.eye(4)[0]
        np.testing.assert_array_equal(mul(one, one), one)

    def test_revoked(self):
        self.get()
        with self.alter("manifest.json", lambda d: d["revocations"]["artifacts"].append(self.sha)):
            with self.assertRaisesRegex(ot.VerificationError, "Revoked"):
                self.get()

        self.client = ot.Client(self.config, cache_dir=self.cache)
        with self.assertRaisesRegex(ot.VerificationError, "Revoked"):
            self.get()

    def test_revoked_key(self):
        with self.alter("manifest.json", lambda d: d["revocations"]["keys"].append("local")):
            with self.assertRaisesRegex(ot.VerificationError, "Inactive"):
                self.get()
        self.client = ot.Client(self.config, cache_dir=self.cache)
        with self.assertRaisesRegex(ot.VerificationError, "Inactive"):
            self.get()

    def test_wrong_binding(self):
        def shape(d):
            d["implementations"][0]["input_dimensions"] = [3, 4]
        with self.alter(self.candidates, shape):
            with self.assertRaisesRegex(ValueError, "registry"):
                self.get(kernel="K000031")
        with self.alter(self.candidates, lambda d: d["implementations"][0].update(circuit="C000008")):
            with self.assertRaisesRegex(ot.VerificationError, "export"):
                self.get(kernel="K000031")

    def test_loopback_only(self):
        self.config.write_bytes(local_site.encode(dict(self.server.config, url="http://example.org/v1")))
        with self.assertRaises(ot.VerificationError):
            ot.Client(self.config)

    board = "maps/M000001/leaders.json"

    def test_default_accuracy_with_native_dispatch(self):
        rng = np.random.default_rng(111)
        rows = json.loads(self.server.files["maps/M000001/performance.json"])["measurements"]
        for dtype in (np.float64, np.float32):
            name = np.dtype(dtype).name
            with self.subTest(dtype=name):
                mul = self.get(dtype=dtype)
                pinned = self.get(strategy="most-accurate", dtype=dtype)
                alias = self.get(strategy="default", dtype=dtype, batch_size=4096,
                                 profile_id=pinned.selection.profile_id, error_metric="relative-l2")
                self.assertEqual(mul.selection, pinned.selection)
                self.assertEqual(alias.selection, mul.selection)
                self.assertEqual((mul.algorithm, mul.circuit, mul.implementation, mul.artifact),
                                 (pinned.algorithm, pinned.circuit, pinned.implementation, pinned.artifact))
                record = next(r for r in self.built[0] if r["id"] == mul.implementation)
                ids = {b: v["kernel"] for b, v in record["variants"].items()}
                measured = {r["kernel"] for r in rows if r["dtype"] == name}
                # The server measured only CPU-supported variants. Check the
                # native dispatch thresholds independently of kernel_for().
                for n in (1, 2, 4, 8, 16, 4096, 4097):
                    widths = (("avx512", 64), ("avx2", 32), ("sse2", 16), ("neon", 16))
                    expected = next((ids[b] for b, width in widths if ids[b] in measured
                                     and n * mul.dtype.itemsize >= width), ids["scalar"])
                    self.assertEqual(mul.kernel_for(n), expected)
                    self.assertEqual(alias.kernel_for(n), expected)
                    self.assertEqual(pinned.kernel_for(n), pinned.selection.kernel)
                    x, y = rng.standard_normal((2, n, 4), dtype=dtype)
                    out = np.empty_like(x)
                    with patch.dict(self.server.files, {}, clear=True):
                        self.assertIs(mul(x, y, out=out), out)
                        np.testing.assert_array_equal(out, pinned(x, y))
        self.assertEqual(self.server.requests.count("/v1/"+self.binary), 1)
        self.assertFalse(any("performance.json" in p or "snapshot" in p for p in self.server.requests))

    def test_default_follows_accuracy_refresh(self):
        before = self.get()
        other = "K000031" if before.implementation == "I000010" else "K000046"
        target = self.get(kernel=other)

        def republish(board):
            entry = board["profiles"][before.selection.profile_id]
            pick = entry["leaders"]["most_accurate"]["relative-l2"]["l2"]
            pick.update(kernel=other, backend="scalar", implementation=target.implementation,
                        algorithm=target.algorithm, circuit=target.circuit, benchmark="local-refresh",
                        score=before.selection.score / 2)

        with self.alter(self.board, republish):
            after = self.get()
        self.assertEqual(before.update, after.update)
        self.assertEqual(after.implementation, target.implementation)
        self.assertNotEqual(before.implementation, after.implementation)
        self.assertEqual(after.kernel_for(1), other)
        self.assertEqual(self.server.requests.count("/v1/"+self.binary), 1)

    def test_default_needs_valid_accuracy_winner(self):
        def no_accuracy(board):
            for entry in board["profiles"].values():
                del entry["leaders"]["most_accurate"]

        with self.alter(self.board, no_accuracy), self.assertRaises(LookupError):
            self.get()
        with self.assertRaises(LookupError):
            self.get(batch_size=3)
        with self.assertRaises(LookupError):
            self.get(error_metric="unknown")
        with self.alter(self.board, lambda d: d.update(revision=2)):
            with self.assertRaises(ot.VerificationError):
                self.get()
        self.assertNotIn("/v1/"+self.binary, self.server.requests)

    def test_default_rejects_winner_without_its_own_artifact(self):
        profiles = json.loads(self.server.files[self.board])["profiles"].values()
        entry = next(e for e in profiles if e["profile"]["dtype"] == "float64")
        winner = entry["leaders"]["most_accurate"]["relative-l2"]["l2"]

        def remove_build(doc):
            for impl in doc["implementations"]:
                for variant in impl["kernels"]:
                    if variant["id"] == winner["kernel"]:
                        variant["artifacts"].clear()

        with self.alter(self.candidates, remove_build):
            with self.assertRaisesRegex(ot.VerificationError, "artifact"):
                self.get()
        self.assertNotIn("/v1/"+self.binary, self.server.requests)

    def test_ranked_end_to_end(self):
        rows = json.loads(self.server.files["maps/M000001/performance.json"])["measurements"]
        rng = np.random.default_rng(1024)
        for dtype, tol in [(np.float64, 4e-14), (np.float32, 1e-5)]:
            x, y = rng.standard_normal((2, 64, 64, 4), dtype=dtype)
            for strategy, field, stat in [("fastest", "timing", "median_ns_per_element"),
                                          ("most-accurate", "stability", "maximum")]:
                with self.subTest(dtype=dtype, strategy=strategy):
                    winner = min((r for r in rows if r["dtype"] == np.dtype(dtype).name),
                                 key=lambda r: (r[field][stat], r["kernel"], r["artifact"], r["benchmark"]))
                    mul = self.get(strategy=strategy, dtype=dtype, batch_size=4096)
                    self.assertIsInstance(mul, ot.Kernel)
                    self.assertEqual(mul.selection.strategy, strategy)
                    self.assertEqual(mul.selection.kernel, winner["kernel"])
                    self.assertEqual(mul.kernel_for(4096), winner["kernel"])
                    self.assertEqual(mul.artifact, winner["artifact"])
                    self.assertEqual(mul.selection.benchmark, winner["benchmark"])
                    self.assertEqual(mul.selection.score, winner[field][stat])
                    out = np.empty_like(x)
                    with patch.dict(self.server.files, {}, clear=True):
                        self.assertIs(mul(x, y, out=out), out)
                    np.testing.assert_allclose(out, reference(x, y), atol=tol, rtol=tol)
                    explicit = self.get(kernel=winner["kernel"], dtype=dtype)
                    np.testing.assert_array_equal(explicit(x, y), out)
        self.assertEqual(self.server.requests.count("/v1/"+self.binary), 1)
        self.assertEqual(self.server.requests.count("/v1/"+self.board), 4)
        self.assertEqual(self.server.requests.count("/v1/index/maps.json"), 1)
        self.assertFalse(any("snapshot" in p or "performance" in p for p in self.server.requests))

    def test_leader_only_refresh(self):
        previous = self.get(strategy="fastest")
        # Simulate a new time for a different eligible scalar kernel without
        # changing the catalogue revision, selection digest or manifest.
        target = "K000046" if previous.selection.kernel != "K000046" else "K000031"
        expected = self.get(kernel=target)
        def republish(d):
            pick = d["profiles"][previous.selection.profile_id]["leaders"]["fastest"]
            pick.update(kernel=target, backend="scalar", algorithm=expected.algorithm,
                        implementation=expected.implementation, circuit=expected.circuit,
                        score=previous.selection.score / 2, benchmark="local-refresh")
        with self.alter(self.board, republish):
            current = self.get(strategy="fastest")
        self.assertEqual(current.update, previous.update)
        self.assertEqual(current.selection.selection_id, previous.selection.selection_id)
        self.assertEqual(current.kernel_for(4096), target)
        self.assertNotEqual(previous.kernel_for(4096), target)
        self.assertEqual(self.server.requests.count("/v1/"+self.binary), 1)

    def test_exact_profile(self):
        mul = self.get(strategy="most_accurate")
        pid = mul.selection.profile_id
        again = self.get(strategy="most-accurate", profile_id=pid)
        self.assertEqual(again.selection, mul.selection)
        for kw in ({"batch_size": 17}, {"profile_id": "unknown"}, {"error_metric": "other"},
                   {"normalization": "unknown"}, {"dtype": np.float32, "profile_id": pid}):
            with self.assertRaises(LookupError):
                self.get(strategy="most-accurate", **kw)
        with self.assertRaises(ValueError):
            self.get(strategy="fastest", backend="scalar")
        with self.assertRaises(ValueError):
            self.get(strategy="fastest", kernel="K000031")

    def test_missing_or_ambiguous_board(self):
        def duplicate(d):
            for k, entry in list(d["profiles"].items()):
                d["profiles"]["second-"+k] = entry
        with self.alter(self.board, duplicate):
            with self.assertRaisesRegex(LookupError, "Ambiguous"):
                self.get(strategy="fastest")
        def reference_only(d):
            d["reference"] = next(iter(d["profiles"].values()))
            d["profiles"].clear()
        with self.alter(self.board, reference_only):
            with self.assertRaises(LookupError):
                self.get(strategy="fastest")
        self.assertNotIn("/v1/"+self.binary, self.server.requests)

    def test_reject_unmatched_or_invalid_winners(self):
        for field, value in [("revision", 2), ("selection_id", "0"*64), ("map", "M000002")]:
            with self.alter(self.board, lambda d: d.update({field: value})):
                with self.assertRaises(ot.VerificationError):
                    self.get(strategy="fastest")
        def change(part, **kw):
            def apply(d):
                for entry in d["profiles"].values():
                    target = entry["profile"] if part == "profile" else entry["leaders"]["fastest"]
                    target.update(kw)
            return self.alter(self.board, apply)
        for kw in [dict(kernel="K999999"), dict(score=None), dict(score=-1), dict(circuit="C000099"),
                   dict(algorithm="A999999"), dict(backend="invalid"), dict(artifact="0"*64)]:
            with change("winner", **kw), self.assertRaises((ot.VerificationError, LookupError)):
                self.get(strategy="fastest")
        for kw in [dict(platform={"cpu": "wrong"}), dict(protocol="shared"), dict(layout="planar"),
                   dict(basis=["wrong"]), dict(input_dimensions=[8, 4])]:
            with change("profile", **kw), self.assertRaises((ot.VerificationError, LookupError)):
                self.get(strategy="fastest")
        with self.alter(self.descriptor, lambda d: d.update(signature="AAAA")):
            with self.assertRaises(ot.VerificationError):
                self.get(strategy="most-accurate")
        self.assertNotIn("/v1/"+self.binary, self.server.requests)
