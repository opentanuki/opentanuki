"""Exercise the real loopback API and upstream C kernels, including cache misses."""
from base64 import b64decode
import json
from unittest.mock import patch
import warnings

import numpy as np
import opentanuki as ot
from opentanuki import _leaders
from tools import local_site
from .local import LocalAPI


def reference(x, y):
    """Independent Hamilton product, evaluated in double precision."""
    x, y = x.astype(np.float64), y.astype(np.float64)
    a, u = x[..., :1], x[..., 1:]
    b, v = y[..., :1], y[..., 1:]
    return np.concatenate((a*b - (u*v).sum(axis=-1, keepdims=True),
                           a*v + b*u + np.cross(u, v)), axis=-1)


class Quaternion(LocalAPI):
    def ranking(self, dtype):
        board = self.document(self.board)
        entry, = (e for e in board["stability"].values() if e["profile"]["dtype"] == dtype)
        return entry["ranking"]

    def test_cold_warm_and_reuse(self):
        mul = self.get()
        self.assertIsInstance(mul, ot.Kernel)
        self.assertEqual(mul.artifact, self.sha)
        self.assertEqual(mul.selection.strategy, "most-stable")
        self.assertEqual(mul.kernel, mul.selection.kernel)
        self.assertEqual(mul.dtype, np.float64)
        self.assertEqual(mul.map, "quaternion-multiplication")
        expected = ["/v1/"+p for p in ("manifest.signed.json", "index/maps.json", self.candidates,
                                       self.signed_board, self.descriptor, self.binary)]
        self.assertEqual(self.server.requests, expected)
        x = np.array([1., 2., 3., 4.])
        y = np.array([4., 3., 2., 1.])
        with patch.dict(self.server.files, {}, clear=True):
            for _ in range(100):
                np.testing.assert_array_equal(mul(x, y), [-12., 6., 24., 12.])
        self.assertEqual(self.server.requests, expected)
        self.server.requests.clear()
        other = ot.algorithm.get(map="M000001", client=self.new_client())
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
        features = _leaders.host_features()
        for dtype, tol in [(np.float32, 1e-5), (np.float64, 3e-14)]:
            for name in ["auto", *self.built[1]]:
                with self.subTest(dtype=dtype, backend=name):
                    required = self.built[0][0]["variants"][name]["requires"] if name != "auto" else ()
                    if not set(required) <= features:
                        # The leaderboard can omit unmeasured backends entirely.
                        with self.assertRaisesRegex(LookupError, "No kernel meets"):
                            self.get(dtype=dtype, backend=name)
                        kid = self.built[0][0]["variants"][name]["kernel"]
                        with self.assertRaisesRegex(LookupError, "CPU lacks"):
                            self.get(dtype=dtype, kernel=kid)
                        continue
                    mul = self.get(dtype=dtype, backend=name)
                    if name != "auto":
                        self.assertEqual(mul.backend, name)
                    for shape in [(4,), (0, 4), (2, 0, 4), (17, 4), (3, 5, 4), (65539, 4)]:
                        x = rng.standard_normal(shape, dtype=dtype)
                        y = rng.standard_normal(shape, dtype=dtype)
                        x.flags.writeable = False
                        out = np.empty_like(x)
                        self.assertIs(mul(x, y, out=out), out)
                        np.testing.assert_allclose(out, reference(x, y), atol=tol, rtol=tol)
                        np.testing.assert_array_equal(mul(x, y), out)

    def test_standalone_selectors(self):
        x, y = np.random.default_rng(88).standard_normal((2, 17, 4))
        for kw in (dict(algorithm="A000006"), dict(circuit="C000007"), dict(kernel="K000031"),
                   dict(algorithm="quaternion-multiplication-eleven-products"),
                   dict(circuit="quaternion-multiplication-11-products"),
                   dict(map="M000001", algorithm="A000006", circuit="C000007", kernel="K000031")):
            with self.subTest(kw=kw):
                mul = ot.algorithm.get(client=self.client, backend="scalar", **kw)
                self.assertEqual((mul.map, mul.algorithm, mul.circuit, mul.kernel),
                                 ("quaternion-multiplication", "A000006", "C000007", "K000031"))
                self.assertEqual(mul.selection is None, "kernel" in kw)
                np.testing.assert_allclose(mul(x, y), reference(x, y), atol=3e-14)

    def test_rank_within_selector(self):
        # Exercise both the global winner and a restricted set excluding it.
        rows = self.document("maps/M000001/performance.json")["measurements"]
        for impl in self.document(self.candidates)["implementations"][:2]:
            ids = {k["id"] for k in impl["kernels"] if k["artifacts"]}
            for key in ("algorithm", "circuit"):
                kw = {key: impl[key]}
                with self.subTest(kw=kw):
                    best = next(e for e in self.ranking("float64") if e["kernel"] in ids)
                    stable = ot.algorithm.get(client=self.client, **kw)
                    self.assertEqual(stable.kernel, best["kernel"])
                    self.assertIn(impl[key], stable.reason)
                    fastest = min((row for row in rows if row["kernel"] in ids and row["dtype"] == "float64"),
                                  key=lambda r: (r["timing"]["median_ns_per_element"], r["kernel"]))
                    fast = ot.algorithm.get(client=self.client, strategy="fastest", batch_size=4096, **kw)
                    self.assertEqual(fast.kernel, fastest["kernel"])
        self.assertNotIn("/v1/index/circuits.json", self.server.requests)
        self.assertNotIn("/v1/index/algorithms.json", self.server.requests)

    def test_selector_exact_arithmetic(self):
        mul = ot.algorithm.get(client=self.client, circuit="C000010", dtype=np.int64)
        self.assertEqual(mul.algorithm, "A000009")
        _, i, j, k = np.eye(4, dtype=np.int64)
        np.testing.assert_array_equal(mul(i, j), k)
        with self.assertRaisesRegex(LookupError, "C000007"):
            ot.algorithm.get(client=self.client, circuit="C000007", dtype=np.int64)

    def test_sibling_circuit_is_not_a_substitute(self):
        # A new circuit of a runnable algorithm can precede its first build.
        sibling = dict(id="C999999", algorithm="A000006", slug="another-eleven-product-circuit")
        with patch.dict(self.server.files, {"circuits/C999999.json": local_site.encode(sibling)}):
            with self.assertRaisesRegex(LookupError, "C999999"):
                ot.algorithm.get(client=self.client, circuit="C999999")
            with self.assertRaisesRegex(LookupError, "C999999"):
                self.get(circuit="C999999", kernel="K000031")
        self.assertNotIn("/v1/"+self.binary, self.server.requests)

    def test_selectors_never_fall_back(self):
        for kw in (dict(algorithm="A000009", circuit="C000007"),
                   dict(map="group-multiplication", algorithm="A000006"),
                   dict(algorithm="A000009", kernel="K000031"),
                   dict(circuit="C000007", kernel="K000046"),
                   dict(algorithm="A999999"), dict(circuit="no-such-circuit"), dict(kernel="K999999")):
            with self.subTest(kw=kw), self.assertRaises(LookupError):
                ot.algorithm.get(client=self.client, **kw)
        with self.alter("circuits/C000007.json", lambda d: d.update(_meta={"retired": {}})):
            with self.assertRaisesRegex(LookupError, "Retired"):
                self.get(circuit="C000007")
        with self.alter("circuits/C000007.json", lambda d: d.update(algorithm="../A000006")):
            with self.assertRaisesRegex(ot.VerificationError, "Invalid algorithm"):
                self.get(circuit="C000007")
        with self.alter("algorithms/A000006.json", lambda d: d.update(id="A000009")):
            with self.assertRaisesRegex(ot.VerificationError, "Wrong algorithm"):
                self.get(algorithm="A000006")
        self.assertNotIn("/v1/"+self.binary, self.server.requests)

    def test_explicit_kernel(self):
        mul = self.get(kernel="K000031")
        self.assertEqual(mul.kernel_for(1024), "K000031")
        self.assertEqual((mul.kernel, mul.backend), ("K000031", "scalar"))
        self.assertIsNone(mul.selection)
        self.assertIn("explicit kernel K000031", mul.reason)
        self.assertNotIn("/v1/"+self.signed_board, self.server.requests)
        auto = self.get()
        x = np.arange(68.).reshape(17, 4)
        explicit = self.get(kernel=auto.kernel)
        np.testing.assert_array_equal(explicit(x, x), auto(x, x))
        with self.assertRaisesRegex(LookupError, "K999999"):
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
            self.get(dtype=np.int32)

    def test_rejects_ndarray_subclasses(self):
        class Tagged(np.ndarray):
            pass

        mul = self.get()
        x = np.ones((3, 4))
        masked = np.ma.masked_array(x, mask=np.eye(3, 4, dtype=bool))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PendingDeprecationWarning)
            matrix = np.asmatrix(x)
        for bad in (masked, x.view(Tagged), matrix):
            with self.subTest(type=type(bad).__name__):
                with self.assertRaisesRegex(TypeError, "subclass"):
                    mul(bad, x)
                with self.assertRaisesRegex(TypeError, "subclass"):
                    mul(x, bad)
                with self.assertRaisesRegex(TypeError, "subclass"):
                    mul(x, x, out=np.empty_like(x).view(type(bad)))
        np.testing.assert_array_equal(mul(np.asarray(masked.data), x), mul(x, x))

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

    def test_kernel_attributes(self):
        mul = self.get()
        self.assertIn(mul.kernel, repr(mul))
        self.assertIn("most-stable (the default)", mul.reason)
        self.assertIn(mul.kernel, mul.reason)
        self.assertIn(mul.backend, ot.algorithm.BACKENDS)
        for name in ("kernel", "backend", "reason", "selection"):
            with self.assertRaises(AttributeError):
                setattr(mul, name, None)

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
        # The revocation outlives the manifest that carried it and a cleaned cache.
        for path in self.cache.iterdir():
            path.unlink()
        self.client = self.new_client()
        with self.assertRaisesRegex(ot.VerificationError, "Revoked"):
            self.get()
        state, = self.state.glob("*.json")
        self.assertIn(self.sha, json.loads(state.read_text())["revoked_artifacts"])

    def test_revoked_key(self):
        with self.alter("manifest.json", lambda d: d["revocations"]["keys"].append("local")):
            with self.assertRaisesRegex(ot.VerificationError, "revoked"):
                self.get()
        self.client = self.new_client()
        with self.assertRaisesRegex(ot.VerificationError, "revoked key 'local'"):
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

    def test_fused_multiply_add_must_match(self):
        def flip(kid):
            def change(d):
                for impl in d["implementations"]:
                    for k in impl["kernels"]:
                        if k["id"] == kid:
                            k["fused_multiply_add"] = not k["fused_multiply_add"]
            return change
        with self.alter(self.candidates, flip("K000031")):
            with self.assertRaisesRegex(ValueError, "fused multiply-add"):
                self.get(kernel="K000031")
        top = self.ranking("float64")[0]["kernel"]
        with self.alter(self.candidates, flip(top)):
            with self.assertRaisesRegex(ot.VerificationError, "does not match"):
                self.get()

    def test_default_is_most_stable_and_never_substitutes(self):
        rng = np.random.default_rng(111)
        rows = self.document("maps/M000001/performance.json")["measurements"]
        for dtype in (np.float64, np.float32):
            name = np.dtype(dtype).name
            with self.subTest(dtype=name):
                mul = self.get(dtype=dtype)
                # Independently: the lowest maximum error over each kernel's runs.
                worst = {}
                for r in rows:
                    if r["dtype"] == name:
                        worst[r["kernel"]] = max(worst.get(r["kernel"], 0), r["stability"]["maximum"])
                winner = min(worst, key=lambda k: (worst[k], k))
                self.assertEqual(mul.kernel, winner)
                self.assertEqual(mul.selection.kernel, winner)
                self.assertEqual(mul.selection.score, worst[winner])
                self.assertEqual((mul.selection.rank, mul.selection.ranked), (1, len(worst)))
                self.assertIsNone(mul.selection.cpu)
                same = self.get(strategy="most-stable", dtype=dtype)
                alias = self.get(strategy="most_accurate", dtype=dtype)
                pinned = self.get(kernel=winner, dtype=dtype)
                self.assertEqual(same.selection, mul.selection)
                self.assertEqual(alias.selection, mul.selection)
                for n in (1, 2, 4, 8, 16, 4096, 4097):
                    self.assertEqual(mul.kernel_for(n), winner)
                    x, y = rng.standard_normal((2, n, 4), dtype=dtype)
                    out = np.empty_like(x)
                    with patch.dict(self.server.files, {}, clear=True):
                        self.assertIs(mul(x, y, out=out), out)
                        np.testing.assert_array_equal(out, pinned(x, y))
        self.assertEqual(self.server.requests.count("/v1/"+self.binary), 1)
        self.assertFalse(any("performance.json" in p or "snapshot" in p for p in self.server.requests))

    def test_default_on_unbenchmarked_cpu(self):
        baseline = self.get()
        for cpu in ("Unbenchmarked CPU", None):
            host = dict(os="linux", architecture=_leaders.host_platform()["architecture"], cpu=cpu)
            with self.subTest(cpu=cpu), patch.object(_leaders, "host_platform", return_value=host):
                mul = self.get()
                self.assertEqual(mul.selection, baseline.selection)
                self.assertEqual(mul.kernel, baseline.kernel)
                with self.assertRaisesRegex(LookupError, "Valid strategies here: most-stable"):
                    self.get(strategy="fastest")

    def test_default_skips_kernels_the_cpu_cannot_run(self):
        ranking = self.ranking("float64")
        # The local publisher only measures instructions supported on this runner.
        variants = self.built[0][0]["variants"]
        vector = next((e for e in ranking if e["backend"] != "scalar"), None)
        if vector is None:
            self.skipTest("No measured vector kernel on this CPU")
        required = sorted(variants[vector["backend"]]["requires"])
        remaining = [e for e in ranking if e["kernel"] != vector["kernel"]]

        def promote(board):
            entry, = (e for e in board["stability"].values() if e["profile"]["dtype"] == "float64")
            first = dict(vector, score=ranking[0]["score"] / 2)
            entry["ranking"] = [first] + remaining

        with self.alter(self.board, promote):
            self.assertEqual(self.get().kernel, vector["kernel"])
            with patch.object(_leaders, "host_features", return_value=frozenset()):
                mul = self.get()
        expected = next(e for e in remaining if e["backend"] == "scalar")
        self.assertEqual(mul.kernel, expected["kernel"])
        self.assertEqual(mul.selection.skipped[0], (vector["kernel"], "CPU lacks " + ", ".join(required)))
        self.assertEqual(mul.selection.rank, 2 + remaining.index(expected))
        self.assertIn("Passed over: " + vector["kernel"], mul.reason)

    def test_default_follows_stability_refresh(self):
        before = self.get()
        other = next(e for e in self.ranking("float64") if e["implementation"] != before.implementation)

        def republish(board):
            entry, = (e for e in board["stability"].values() if e["profile"]["dtype"] == "float64")
            entry["ranking"] = [dict(other, score=before.selection.score / 2)] + [
                e for e in entry["ranking"] if e["kernel"] != other["kernel"]]

        with self.alter(self.board, republish):
            after = self.get()
        self.assertEqual(before.update, after.update)
        self.assertEqual(after.kernel, other["kernel"])
        self.assertNotEqual(before.implementation, after.implementation)
        self.assertEqual(self.server.requests.count("/v1/"+self.binary), 1)

    def test_default_needs_a_stability_ranking(self):
        with self.alter(self.board, lambda d: d.update(stability={})):
            with self.assertRaisesRegex(LookupError, "Valid strategies here: fastest") as caught:
                self.get()
        self.assertIn("Kernels this computer can run: K000031", str(caught.exception))
        with self.assertRaisesRegex(LookupError, "stability"):
            self.get(error_metric="unknown")
        with self.assertRaisesRegex(ValueError, "batch_size"):
            self.get(batch_size=4096)
        with self.alter(self.board, lambda d: d.update(revision=2)):
            with self.assertRaises(ot.VerificationError):
                self.get()
        with self.alter(self.board, lambda d: [e["ranking"].reverse() for e in d["stability"].values()]):
            with self.assertRaisesRegex(ot.VerificationError, "Unsorted"):
                self.get()
        self.assertNotIn("/v1/"+self.binary, self.server.requests)

    def test_ranked_end_to_end(self):
        rows = self.document("maps/M000001/performance.json")["measurements"]
        rng = np.random.default_rng(1024)
        for dtype, tol in [(np.float64, 4e-14), (np.float32, 1e-5)]:
            x, y = rng.standard_normal((2, 64, 64, 4), dtype=dtype)
            for strategy, field, stat, kw in [("fastest", "timing", "median_ns_per_element", {"batch_size": 4096}),
                                              ("most-stable", "stability", "maximum", {})]:
                with self.subTest(dtype=dtype, strategy=strategy):
                    winner = min((r for r in rows if r["dtype"] == np.dtype(dtype).name),
                                 key=lambda r: (r[field][stat], r["kernel"], r["artifact"], r["benchmark"]))
                    mul = self.get(strategy=strategy, dtype=dtype, **kw)
                    self.assertEqual(mul.selection.strategy, strategy)
                    self.assertEqual(mul.selection.kernel, winner["kernel"])
                    self.assertEqual(mul.kernel, winner["kernel"])
                    self.assertEqual(mul.kernel_for(4096), winner["kernel"])
                    self.assertEqual(mul.artifact, winner["artifact"])
                    self.assertIn(winner["benchmark"], mul.selection.benchmarks)
                    self.assertEqual(mul.selection.score, winner[field][stat])
                    out = np.empty_like(x)
                    with patch.dict(self.server.files, {}, clear=True):
                        self.assertIs(mul(x, y, out=out), out)
                    np.testing.assert_allclose(out, reference(x, y), atol=tol, rtol=tol)
                    explicit = self.get(kernel=winner["kernel"], dtype=dtype)
                    np.testing.assert_array_equal(explicit(x, y), out)
        self.assertEqual(self.server.requests.count("/v1/"+self.binary), 1)
        self.assertEqual(self.server.requests.count("/v1/"+self.signed_board), 4)
        self.assertEqual(self.server.requests.count("/v1/index/maps.json"), 1)
        self.assertFalse(any("snapshot" in p or "performance" in p for p in self.server.requests))

    def test_leader_only_refresh(self):
        previous = self.get(strategy="fastest")
        target = "K000046" if previous.kernel != "K000046" else "K000031"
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
        self.assertEqual(current.kernel, target)
        self.assertNotEqual(previous.kernel, target)
        self.assertEqual(self.server.requests.count("/v1/"+self.binary), 1)

    def test_fastest_ranks_measurements_when_the_winner_cannot_run(self):
        winner = self.get(strategy="fastest")
        # On some CPUs the winner already needs only scalar or SSE2. In
        # that case request the other circuit so the winner is excluded.
        allowed = {"K000031", "K000032", "K000046", "K000047"}
        filters = {}
        if winner.kernel in allowed:
            if winner.circuit == "C000007":
                filters, allowed = {"circuit": "C000010"}, {"K000046", "K000047"}
            else:
                filters, allowed = {"circuit": "C000007"}, {"K000031", "K000032"}
        with patch.object(_leaders, "host_features", return_value=frozenset({"sse2"})):
            mul = self.get(strategy="fastest", **filters)
        rows = self.document("maps/M000001/performance.json")["measurements"]
        timed = sorted((r["timing"]["median_ns_per_element"], r["kernel"]) for r in rows
                       if r["dtype"] == "float64" and r["kernel"] in allowed)
        self.assertEqual(mul.kernel, timed[0][1])
        self.assertEqual(mul.selection.source, "measurements")
        self.assertEqual(mul.selection.score, timed[0][0])
        if winner.backend in ("avx2", "avx512"):
            self.assertIn((winner.kernel, "CPU lacks avx2, fma" if winner.backend == "avx2"
                           else "CPU lacks avx2, avx512f"), mul.selection.skipped)
        self.assertIn("/v1/maps/M000001/performance.json", self.server.requests)
        restricted = self.get(strategy="fastest", backend="scalar")
        self.assertEqual(restricted.backend, "scalar")

    def test_exact_profile(self):
        mul = self.get(strategy="most_stable")
        pid = mul.selection.profile_id
        again = self.get(strategy="most-stable", profile_id=pid)
        self.assertEqual(again.selection, mul.selection)
        fast = self.get(strategy="fastest")
        self.assertEqual(self.get(strategy="fastest", profile_id=fast.selection.profile_id).selection,
                         fast.selection)
        for kw in ({"profile_id": "unknown"}, {"error_metric": "other"},
                   {"normalization": "unknown"}, {"dtype": np.float32, "profile_id": pid}):
            with self.assertRaises(LookupError):
                self.get(strategy="most-stable", **kw)
        with self.assertRaises(LookupError):
            self.get(strategy="fastest", batch_size=17)
        with self.assertRaises(ValueError):
            self.get(strategy="fastest", kernel="K000031")

    def test_missing_or_ambiguous_board(self):
        def duplicate(d):
            for k, entry in list(d["profiles"].items()):
                d["profiles"]["second-"+k] = entry
        with self.alter(self.board, duplicate):
            with self.assertRaisesRegex(LookupError, "Several timing profiles"):
                self.get(strategy="fastest")
        def duplicate_stability(d):
            for k, entry in list(d["stability"].items()):
                d["stability"]["second-"+k] = entry
        with self.alter(self.board, duplicate_stability):
            with self.assertRaisesRegex(LookupError, "Several stability workloads"):
                self.get()
        def reference_only(d):
            d["reference"] = next(iter(d["profiles"].values()))
            d["profiles"].clear()
        with self.alter(self.board, reference_only):
            with self.assertRaises(LookupError):
                self.get(strategy="fastest")
        self.assertNotIn("/v1/"+self.binary, self.server.requests)

    def test_reject_unmatched_or_invalid_winners(self):
        for field, value in [("revision", 2), ("selection_id", "0"*64)]:
            with self.alter(self.board, lambda d: d.update({field: value})):
                with self.assertRaises(ot.VerificationError):
                    self.get(strategy="fastest")
        with self.alter(self.board, lambda d: d.update(map="M000002")):
            with self.assertRaisesRegex(ot.VerificationError, "wrong map"):
                self.get(strategy="fastest")

        def change(part, **kw):
            def apply(d):
                for entry in d["profiles"].values():
                    target = entry["profile"] if part == "profile" else entry["leaders"]["fastest"]
                    target.update(kw)
            return self.alter(self.board, apply)
        for kw in [dict(score=None), dict(score=-1), dict(circuit="C000099"),
                   dict(algorithm="A999999"), dict(backend="invalid")]:
            with change("winner", **kw), self.assertRaises(ot.VerificationError):
                self.get(strategy="fastest")
        for kw in [dict(platform={"cpu": "wrong"}), dict(protocol="shared"), dict(layout="planar")]:
            with change("profile", **kw), self.assertRaises(LookupError):
                self.get(strategy="fastest")
        for kw in [dict(basis=["wrong"]), dict(input_dimensions=[8, 4])]:
            with change("profile", **kw), self.assertRaises(ot.VerificationError):
                self.get(strategy="fastest")
        with self.alter(self.descriptor, lambda d: d.update(signature="AAAA")):
            with self.assertRaises(ot.VerificationError):
                self.get(strategy="most-stable")
        self.assertNotIn("/v1/"+self.binary, self.server.requests)
        # A winner that cannot run here falls back to the measurements.
        for kw in [dict(kernel="K999999"), dict(artifact="0"*64)]:
            with change("winner", **kw):
                self.assertEqual(self.get(strategy="fastest").selection.source, "measurements")

    def test_artifact_libc_requirements(self):
        def require_libc(**fields):
            def change(d):
                for impl in d["implementations"]:
                    for k in impl["kernels"]:
                        for a in k["artifacts"]:
                            a.update(fields)
            return change
        with self.alter(self.candidates, require_libc(libc="glibc", minimum_libc="2.17")):
            self.assertEqual(self.get().artifact, self.sha)
        with self.alter(self.candidates, require_libc(minimum_libc="99.0")):
            with self.assertRaisesRegex(LookupError, "needs glibc 99.0"):
                self.get()
        with self.alter(self.candidates, require_libc(libc="musl")):
            with self.assertRaisesRegex(LookupError, "needs musl"):
                self.get(kernel="K000031")
        with self.alter(self.candidates, require_libc(gpu="any")):
            with self.assertRaisesRegex(LookupError, "unsupported runtime requirement gpu"):
                self.get()

    def test_descriptor_libc_requirements(self):
        envelope = self.document(self.descriptor)
        desc = json.loads(b64decode(envelope["payload"]))

        def signed(**fields):
            return {self.descriptor: local_site.encode(local_site.sign(self.server.key, dict(desc, **fields)))}
        with patch.dict(self.server.files, signed(libc="glibc", minimum_libc="2.17")):
            self.assertEqual(self.get().artifact, self.sha)
        with patch.dict(self.server.files, signed(minimum_libc="99.0")):
            with self.assertRaisesRegex(ot.VerificationError, "C library"):
                self.get()
        with patch.dict(self.server.files, signed(gpu="any")):
            with self.assertRaisesRegex(ot.VerificationError, "Unrecognized"):
                self.get()

    def test_tolerances(self):
        ranking = self.ranking("float64")
        top, worst = ranking[0], ranking[-1]
        loose = self.get(max_observed_error=1e-15)
        self.assertEqual(loose.kernel, top["kernel"])
        self.assertIn("max_observed_error=1e-15", loose.reason)
        self.assertEqual(self.get(max_observed_error=top["score"]).kernel, top["kernel"])  # inclusive
        with self.assertRaises(LookupError) as caught:
            self.get(max_observed_error=top["score"] / 2)
        message = str(caught.exception)
        self.assertIn(f"{top['kernel']} (maximum observed error {top['score']:.3g} exceeds", message)
        self.assertIn("Valid strategies here: most-stable, fastest", message)
        self.assertEqual(self.get(max_mean_error=1.0).kernel, top["kernel"])
        with self.assertRaisesRegex(LookupError, f"{top['kernel']} .no proven relative-l2 bound"):
            self.get(max_proven_error=1.0)
        explicit = self.get(kernel=worst["kernel"], max_observed_error=1e-15)
        self.assertIn("max_observed_error=1e-15", explicit.reason)
        with self.assertRaisesRegex(LookupError, f"Kernel {worst['kernel']} does not meet"):
            self.get(kernel=worst["kernel"], max_observed_error=worst["score"] / 2)

    def test_mean_and_proven_tolerances_use_their_own_evidence(self):
        ranking = self.ranking("float64")
        first_impl = ranking[0]["implementation"]
        other = next(e for e in ranking if e["implementation"] != first_impl)
        guarantee = dict(metric="relative-l2", normalization="l2", bound=1e-15, hypotheses=[], proof="R000001",
                         scope=dict(kernel=other["kernel"], artifact=self.sha, dtype="float64"))

        def evidence(board):
            entry, = (e for e in board["stability"].values() if e["profile"]["dtype"] == "float64")
            for e in entry["ranking"]:
                if e["implementation"] == first_impl:
                    e["mean"] = 1e-15
                if e["kernel"] == other["kernel"]:
                    e["guarantees"] = [guarantee,
                                       dict(guarantee, bound=1e-20, hypotheses=["|x| < 1"]),
                                       dict(guarantee, bound=1e-20, scope=dict(guarantee["scope"], artifact="0"*64))]

        with self.alter(self.board, evidence):
            mean = self.get(max_mean_error=5e-16)
            proven = self.get(max_proven_error=1e-15)
            with self.assertRaisesRegex(LookupError, "no proven relative-l2 bound within max_proven_error=1e-16"):
                self.get(max_proven_error=1e-16)
        self.assertEqual(mean.kernel, other["kernel"])
        self.assertEqual(mean.selection.skipped[0], (ranking[0]["kernel"], "mean error 1e-15 exceeds max_mean_error=5e-16"))
        self.assertEqual(proven.kernel, other["kernel"])
        self.assertEqual(proven.artifact, self.sha)

    def test_fastest_with_tolerances(self):
        winner = self.get(strategy="fastest")
        ranking = {e["kernel"]: e for e in self.ranking("float64")}
        loose = self.get(strategy="fastest", max_observed_error=1e-15)
        self.assertEqual(loose.kernel, winner.kernel)
        self.assertEqual(loose.selection.source, "measurements")
        best = min(e["score"] for e in ranking.values())
        tight = self.get(strategy="fastest", max_observed_error=best)
        self.assertLessEqual(ranking[tight.kernel]["score"], best)
        with self.assertRaisesRegex(LookupError, "No kernel meets the fastest request"):
            self.get(strategy="fastest", max_observed_error=best / 2)
