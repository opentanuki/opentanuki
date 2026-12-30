"""End-to-end coefficient tests. Slow, independent oracles live only here."""
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from itertools import permutations
from unittest.mock import patch

import numpy as np
import opentanuki as ot
from tools import local_site
from .local import LocalAPI


def hamilton(x, y):
    a, b, c, d = x
    w, u, v, t = y
    return (a*w-b*u-c*v-d*t, a*u+b*w+c*t-d*v, a*v-b*t+c*w+d*u, a*t+b*v-c*u+d*w)


def polynomial_product(x, y, p, poly):
    # Ordinary polynomial convolution followed by independent long division.
    d = len(poly)-1
    result = [[0]*(2*d-1) for _ in range(4)]
    for i in range(d):
        for j in range(d):
            term = hamilton([int(a[i]) for a in x], [int(b[j]) for b in y])
            for k in range(4):
                result[k][i+j] += term[k]
    for row in result:
        while len(row) > d:
            lead = row.pop()
            for j in range(d):
                row[len(row)-d+j] -= lead*poly[j]
    return [tuple(a % p for a in row) for row in result]


def cyclic_tables(n):
    a = np.arange(n)
    return (a[:, None] + a) % n, (a[:, None]*a) % n


LOOP = [[0,1,2,3,4], [1,0,3,4,2], [2,4,0,1,3], [3,2,4,0,1], [4,3,1,2,0]]


class Coefficients(LocalAPI):
    def test_int64_exact_and_overflow(self):
        mul = self.get(dtype=np.int64)
        self.assertIsNone(mul.selection)
        self.assertEqual(mul.kernel, "local-scalar-int64")
        self.assertIn("exact int64 arithmetic", mul.reason)
        rng = np.random.default_rng(911)
        x, y = rng.integers(-10**9, 10**9, (2, 513, 4), dtype=np.int64)
        ref = [hamilton(a.tolist(), b.tolist()) for a,b in zip(x,y)]
        np.testing.assert_array_equal(mul(x,y), ref)
        high = 2**63-1
        x = np.array([high,high,0,0], dtype=np.int64)
        np.testing.assert_array_equal(mul(x, np.array([1,0,0,0], dtype=np.int64)), x)
        low = np.full(4, -(2**63), dtype=np.int64)
        for a,b in [(x,x), (low,low), (low,np.array([-1,0,0,0], dtype=np.int64))]:
            with self.assertRaises(OverflowError):
                mul(a,b)

    def test_rational(self):
        mul = self.get(dtype=ot.rational)
        rng = np.random.default_rng(99)
        x, y = np.empty((2, 257, 4), dtype=ot.rational)
        for arr in (x, y):
            arr["num"] = rng.integers(-19, 20, arr.shape)
            arr["den"] = rng.choice([-8, -3, 1, 4, 7], arr.shape)
        out = np.empty_like(x)
        self.assertIs(mul(x, y, out=out), out)
        for a,b,result in zip(x.tolist(), y.tolist(), out.tolist()):
            expected = hamilton([Fraction(*v) for v in a], [Fraction(*v) for v in b])
            self.assertEqual(result, [(q.numerator, q.denominator) for q in expected])
        high = 2**63-1
        a = np.array([(high,high-1)]+[(0,1)]*3, dtype=ot.rational)
        b = np.array([(high-1,high)]+[(0,1)]*3, dtype=ot.rational)
        self.assertEqual(mul(a,b).tolist(), [(1,1)]+[(0,1)]*3)
        with self.assertRaises(OverflowError):
            mul(a,a)
        with self.assertRaises(ZeroDivisionError):
            mul(a,np.zeros(4,dtype=ot.rational))

    def test_complex_and_leaders(self):
        rng = np.random.default_rng(474)
        x, y = rng.standard_normal((2, 4096, 4)) + 1j*rng.standard_normal((2, 4096, 4))
        expected = np.array(hamilton(x.T,y.T)).T
        for strategy in (None, "default", "most-stable", "most-accurate", "fastest"):
            mul = self.get(dtype=np.complex128, strategy=strategy)
            self.assertEqual(mul.dtype, np.complex128)
            self.assertEqual(mul.selection.kernel, mul.kernel)
            self.assertEqual(mul.kernel_for(4096), mul.kernel)
            np.testing.assert_allclose(mul(x,y), expected, rtol=1e-14, atol=1e-14)

    def test_prime_fields_and_modular_rings(self):
        rng = np.random.default_rng(192)
        for p, dtype in [(2,ot.GF(2)), (7,ot.GF(7)), (2147483647,ot.GF(2147483647)),
                         (12,ot.Zmod(12)), (2**32-1,ot.Zmod(2**32-1))]:
            with self.subTest(p=p):
                mul = self.get(dtype=dtype)
                x, y = np.empty((2, 517, 4),dtype=dtype)
                for a in (x,y):
                    a[:] = rng.integers(0, p, a.shape, dtype=np.uint32)
                z = mul(x,y)
                self.assertEqual(z.dtype.metadata, dtype.metadata)
                expected = [[v % p for v in hamilton(a,b)] for a,b in zip(x.tolist(),y.tolist())]
                np.testing.assert_array_equal(z, expected)
                x[-1,2] = p
                with self.assertRaises(ValueError):
                    mul(x,y)

    def test_extensions_and_quotients(self):
        rng = np.random.default_rng(419)
        for constructor, p, poly in [(ot.GF,2,[1,1,1]), (ot.GF,2,[1,1,0,1]),
                                     (ot.GF,3,[1,0,1]), (ot.GF,2,[1,1,0,0,1,0,1,0,0,0,0,0,1]),
                                     (ot.Zmod,8,[0,0,1]), (ot.Zmod,2**32-1,[2,1,1])]:
            with self.subTest(p=p, poly=poly):
                dtype = constructor(p, dict(enumerate(poly)))
                mul = self.get(dtype=dtype)
                x,y = np.empty((2, 19, 4), dtype=dtype)
                for a in (x,y):
                    for field in dtype.names:
                        a[field] = rng.integers(0,p,a.shape,dtype=np.uint32)
                z = mul(x,y)
                self.assertEqual(z.dtype.metadata,dtype.metadata)
                self.assertEqual(z.tolist(), [polynomial_product(a,b,p,poly)
                                              for a,b in zip(x.tolist(),y.tolist())])
                x["c1"][0,1] = p
                with self.assertRaises(ValueError):
                    mul(x,y)

    def test_field_context_validation(self):
        for dt in (ot.GF(15), ot.GF(2, "x^2 + 1"), ot.GF(3, "x^2 + x")):
            with self.assertRaisesRegex(ValueError, "polynomial"):
                self.get(dtype=dt)
        for p, poly in [(1,None), (2**31,None), (3,{0: 1, 1: 2}), (3,{0: 4, 2: 1}),
                        (2,dict.fromkeys(range(14), 1))]:
            with self.assertRaises(ValueError):
                ot.GF(p,poly)
        for kw in ({"strategy": "fastest"}, {"max_observed_error": 0.0}, {"error_metric": "relative-l2"}):
            with self.assertRaisesRegex(LookupError, "Exact gf32 arithmetic"):
                self.get(dtype=ot.GF(7), **kw)
        self.assertIsNone(self.get(dtype=ot.GF(7), strategy="most-stable").selection)

    def test_ring_tables(self):
        # F2 x F2. Addition is bitwise XOR and multiplication is AND.
        i = np.arange(4)
        dt = ot.ring(i[:,None]^i, i[:,None]&i)
        mul = self.get(dtype=dt)
        x = np.array([3,1,0,2], dtype=dt)
        y = np.array([2,1,3,1], dtype=dt)
        expected = np.zeros(4, dtype=np.int64)
        for bit in (1,2):
            expected += bit*(np.array(hamilton([int(v & bit != 0) for v in x],
                                               [int(v & bit != 0) for v in y])) % 2)
        np.testing.assert_array_equal(mul(x,y),expected)
        add, bad = cyclic_tables(3)
        bad[0,0] = 1
        with self.assertRaises(ValueError):
            self.get(dtype=ot.ring(add,bad))

    def test_group_and_loop(self):
        perms = list(permutations(range(3)))
        group = [[perms.index(tuple(a[i] for i in b)) for b in perms] for a in perms]
        for name, table, make in [("group",group,ot.group), ("loop",LOOP,ot.loop)]:
            dt = make(table)
            mul = ot.algorithm.get(map=name+"-multiplication", dtype=dt, client=self.client)
            x, y = np.indices((len(table),len(table))).astype(dt)
            np.testing.assert_array_equal(mul(x,y),table)
            self.assertEqual(mul(np.array(1,dtype=dt),np.array(2,dtype=dt)).item(),table[1][2])
            self.assertEqual(mul(x,y).dtype.metadata,dt.metadata)
            with self.assertRaises(LookupError):
                self.get(dtype=dt)
        with self.assertRaises(ValueError):
            ot.algorithm.get(map="group-multiplication", dtype=ot.group(LOOP), client=self.client)
        with self.assertRaises(ValueError):
            ot.algorithm.get(map="loop-multiplication", dtype=ot.loop([[0,1],[1,1]]), client=self.client)
        with self.assertRaises(ValueError):
            ot.group([[0,1],[1,2]])

    def test_no_metadata_confusion(self):
        for a,b in [(ot.GF(7),ot.GF(5)), (ot.GF(7),ot.Zmod(7)), (ot.GF(7),np.uint32),
                    (ot.GF(3, "x^2 + 1"), ot.GF(3, "x^2 + x + 2")), (ot.Zmod(2),ot.ring(*cyclic_tables(2))),
                    (ot.rational,np.dtype([("a","i8"),("b","i8")],align=True))]:
            mul = self.get(dtype=a)
            good, bad = np.ones(4,dtype=a), np.ones(4,dtype=b)
            with self.assertRaises(TypeError):
                mul(good,bad)
            with self.assertRaises(TypeError):
                mul(good,good,out=bad)
        # Separately created, equivalent descriptors must interoperate.
        f = self.get(dtype=ot.GF(7))
        v = np.ones(4,dtype=ot.GF(7))
        np.testing.assert_array_equal(f(v,v), [5,2,2,2])

    def test_offline_batch_and_cache(self):
        types = [np.int64, np.complex128, ot.rational, ot.GF(7), ot.GF(2, "x^2 + x + 1"),
                 ot.Zmod(4), ot.Zmod(8, "x^2"), ot.ring(*cyclic_tables(3))]
        kernels = [self.get(dtype=dt) for dt in types]
        self.assertEqual(len({k.artifact for k in kernels}),1)
        self.assertNotEqual(kernels[0].artifact,self.sha)
        self.assertEqual(sum(p.endswith(".so") for p in self.server.requests),1)
        self.assertFalse(any("snapshot" in p or "performance" in p for p in self.server.requests))
        with patch.dict(self.server.files, {}, clear=True):
            for mul in kernels:
                x = np.ones((2, 257, 4),dtype=mul.dtype)
                y = np.empty_like(x)
                self.assertIs(mul(x,x,out=y),y)
                self.assertEqual(mul(x[:0], x[:0]).shape,(0,257,4))
                with self.assertRaises(ValueError):
                    mul(x,x,out=x)
                with self.assertRaises(ValueError):
                    mul(x[:,::-1],x)
                with ThreadPoolExecutor(3) as pool:
                    for value in pool.map(lambda _: mul(x,x), range(6)):
                        np.testing.assert_array_equal(value,y)

    def test_typed_binary_integrity(self):
        raw = self.built[3]
        sha = local_site.digest(raw)
        with patch.dict(self.server.files, {f"binaries/{sha}.so":raw[::-1]}):
            with self.assertRaisesRegex(ot.VerificationError,"SHA-256"):
                self.get(dtype=ot.GF(7))
        with self.alter(f"artifacts/{sha}.json",lambda d:d.update(signature="AAAA")):
            with self.assertRaisesRegex(ot.VerificationError, "signature"):
                self.get(dtype=ot.rational)
        with self.alter("manifest.json",lambda d:d["revocations"]["artifacts"].append(sha)):
            with self.assertRaisesRegex(ot.VerificationError, "Revoked"):
                self.get(dtype=np.int64)
