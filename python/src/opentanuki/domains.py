"""Fixed-width NumPy representations. No Python objects in coefficient arrays."""
from operator import index
import struct

import numpy as np

rational = np.dtype([("num", np.int64), ("den", np.int64)], align=True)
_KEY = "opentanuki.v1"


def _tag(base, kind, data):
    return np.dtype(base, metadata={_KEY: (kind, data)})


def _coordinates(d):
    if d == 1:
        return np.uint32
    return np.dtype([(f"c{i}", np.uint32) for i in range(d)], align=True)


def _modulus(p, polynomial, limit):
    p = index(p)
    poly = tuple(index(x) for x in polynomial)
    if not 2 <= p <= limit or not 2 <= len(poly) <= 13 or poly[-1] != 1:
        raise ValueError("Expected a valid modulus and a monic polynomial of degree 1 through 12")
    if any(x < 0 or x >= p for x in poly):
        raise ValueError("Polynomial coefficients must be canonical residues")
    return _coordinates(len(poly)-1), struct.pack(f"={len(poly)+1}I", p, *poly)


def GF(p, polynomial=None):
    """Prime or extension field. List the monic modulus constant term first.

    The fastCD core checks primality and irreducibility at binding time.
    """
    base, params = _modulus(p, (0, 1) if polynomial is None else polynomial, 2**31-1)
    return _tag(base, "gf32", params)


def Zmod(n, polynomial=None):
    """Integers modulo n, optionally extended by a monic polynomial quotient."""
    base, params = _modulus(n, (0, 1) if polynomial is None else polynomial, 2**32-1)
    return _tag(base, "mod32", params)


def _tables(kind, *tables):
    arrays = [np.asarray(t) for t in tables]
    n = len(arrays[0]) if arrays[0].ndim else 0
    if not n or any(a.shape != (n, n) or a.dtype.kind not in "iu" for a in arrays):
        raise ValueError("Expected nonempty square integer tables of equal order")
    if any(a.min() < 0 or a.max() >= n for a in arrays):
        raise ValueError("Table entry outside the range of element indices")
    payload = struct.pack("=I", n) + b"".join(a.astype(np.uint32, copy=False).tobytes() for a in arrays)
    return _tag(np.uint32, kind, payload)


def ring(add, mul):
    """A finite commutative ring, with additive identity at index zero."""
    return _tables("ring32", add, mul)


def group(table):
    """A finite group given by a multiplication table with identity at index zero."""
    return _tables("group32", table)


def loop(table):
    """A finite loop given by a multiplication table with identity at index zero."""
    return _tables("loop32", table)


def resolve(dtype):
    dt = np.dtype(dtype)
    if dt.metadata is None:
        if dt == rational and dt.isalignedstruct:
            return dt, "rational64", b""
        if dt in (np.dtype("float32"), np.dtype("float64"), np.dtype("complex128"), np.dtype("int64")):
            return dt, dt.name, b""
    elif set(dt.metadata) == {_KEY}:
        kind, data = dt.metadata[_KEY]
        if type(data) is bytes and kind in ("gf32", "mod32", "ring32", "group32", "loop32"):
            d = len(data)//4 - 2 if kind in ("gf32", "mod32") else 1
            if 1 <= d <= 12 and dt == np.dtype(_coordinates(d)):
                return dt, kind, data
    raise TypeError("Expected a supported native NumPy or Open TANUKI coefficient dtype")
