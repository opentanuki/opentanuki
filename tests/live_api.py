"""Opt-in live v1 checks. Run this file in a fresh process with the wheel installed."""
from hashlib import sha256
import os
import platform
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import opentanuki as ot
from opentanuki import _leaders


def hamilton(x, y):
    a, b, c, d = x.astype(np.float64).T
    w, u, v, t = y.astype(np.float64).T
    return np.stack((a*w-b*u-c*v-d*t, a*u+b*w+c*t-d*v,
                     a*v-b*t+c*w+d*u, a*t+b*v-c*u+d*w), axis=-1)


class LiveAPI(unittest.TestCase):
    def test_quaternion(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, XDG_CACHE_HOME=tmp+"/cache",
                                                     XDG_STATE_HOME=tmp+"/state"):
            client = ot.Client()
            self.assertFalse(client.cache_dir.exists())
            print("Testing", ot.__version__, client.url, platform.machine(), flush=True)
            # Exercise the same public entry point as the README, without passing a client or keys.
            product = ot.algorithm.get(map="quaternion-multiplication")
            self.assertEqual(product.selection.strategy, "most-stable")
            self.assertEqual(product.dtype, np.float64)
            for dtype in (np.float64, np.float32):
                if dtype == np.float32:
                    product = ot.algorithm.get(map="M000001", strategy="most-accurate", dtype=dtype)
                self.assertEqual(product.dtype, dtype)
                self.assertEqual(product.selection.kernel, product.kernel)
                path = client.cache_dir / (product.artifact + ".so")
                self.assertEqual(sha256(path.read_bytes()).hexdigest(), product.artifact)
                before = path.stat()
                one, i, j, k = np.eye(4, dtype=dtype)
                np.testing.assert_array_equal(product(i, j), k)
                np.testing.assert_array_equal(product(j, i), -k)
                np.testing.assert_array_equal(product(i, i), -one)

                x, y = np.random.default_rng(44).uniform(-1, 1, (2, 4097, 4)).astype(dtype)
                expected = hamilton(x, y)
                tol = 64 * np.finfo(dtype).eps
                out = np.empty_like(x)
                self.assertIs(product(x, y, out=out), out)
                np.testing.assert_allclose(out, expected, rtol=tol, atol=tol)
                # Resolve the same signed export with an independent client and an existing cache.
                cached = ot.algorithm.get(kernel=product.kernel, dtype=dtype, client=client)
                self.assertEqual(cached.artifact, product.artifact)
                self.assertTrue(os.path.samestat(before, path.stat()))
                np.testing.assert_array_equal(cached(x, y), out)
                backends = ["scalar"]
                features = _leaders.host_features()
                for name, required in (("sse2", {"sse2"}), ("avx2", {"avx2", "fma"}),
                                       ("avx512", {"avx2", "avx512f"}), ("neon", {"neon"})):
                    if required <= features:
                        backends.append(name)
                for backend in backends:
                    selected = ot.algorithm.get(algorithm=product.algorithm, circuit=product.circuit,
                                                backend=backend, dtype=dtype)
                    self.assertEqual(selected.backend, backend)
                    np.testing.assert_allclose(selected(x, y), expected, rtol=tol, atol=tol)
                print(dtype.__name__, product.update, product.kernel, product.backend, product.artifact,
                      "4097 products, selectors and cache OK on", ", ".join(backends), flush=True)
                try:
                    fast = ot.algorithm.get(map="M000001", strategy="fastest", dtype=dtype)
                except LookupError as exc:
                    # A stability-only publication cannot authorize a timing winner.
                    if not str(exc).startswith("No timings for "):
                        raise
                    print(dtype.__name__, "No matching dedicated timings on this CPU", flush=True)
                else:
                    self.assertEqual(fast.selection.strategy, "fastest")
                    np.testing.assert_allclose(fast(x, y), expected, rtol=tol, atol=tol)
                    print(dtype.__name__, "fastest", fast.kernel, flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
