"""Fixed-width NumPy representations. No Python objects in coefficient arrays."""
from collections.abc import Mapping
from operator import index
import re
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


_POWER = r"(?:(?:\^|\*\*)([0-9]+))?"
_TERM = re.compile(r"([+-]?)(?:([0-9]+)(?:\*?([A-Za-z])" + _POWER + r")?|([A-Za-z])" + _POWER + ")")
_FORMS = ("Give the modulus as a string such as 'x^2 + x + 1' or as a mapping from exponents "
          "to coefficients such as {2: 1, 1: 1, 0: 1}")


def _parse(text, p):
    """Exponent to coefficient for a polynomial such as 'x^3 + 2*x - 1' over Z/p."""
    if re.search(r"[0-9]\s+[0-9]", text):
        raise ValueError(f"Cannot parse polynomial {text!r}")
    s = re.sub(r"\s+", "", text)
    terms, variable, pos = {}, None, 0
    while pos < len(s):
        m = _TERM.match(s, pos)
        if not m or m.end() == pos or (pos and not m[1]):
            raise ValueError(f"Cannot parse polynomial {text!r}. {_FORMS}")
        sign, digits, name1, power1, name2, power2 = m.groups()
        name, power = name1 or name2, power1 or power2
        if name:
            if variable not in (None, name):
                raise ValueError("Write the polynomial in a single variable")
            variable = name
        c = int(digits) if digits else 1
        e = int(power) if power else (1 if name else 0)
        if c >= p:
            raise ValueError("Polynomial coefficients must be canonical residues")
        if e in terms:
            raise ValueError(f"Repeated exponent {e} in polynomial {text!r}")
        terms[e] = -c % p if sign == "-" else c
        pos = m.end()
    if not terms:
        raise ValueError("Empty polynomial")
    return terms


def _polynomial(p, modulus):
    """Coefficients from the constant term up, from a string or an exponent mapping."""
    if isinstance(modulus, str):
        terms = _parse(modulus, p)
    elif isinstance(modulus, Mapping):
        terms = {}
        for e, c in modulus.items():
            if isinstance(e, bool) or isinstance(c, bool):
                raise TypeError("Expected integer exponents and coefficients")
            e, c = index(e), index(c)
            if e < 0:
                raise ValueError("Expected nonnegative exponents")
            if not 0 <= c < p:
                raise ValueError("Polynomial coefficients must be canonical residues")
            terms[e] = c
    else:
        raise TypeError(f"{_FORMS}. Coefficient lists are ambiguous about their order")
    degree = max((e for e, c in terms.items() if c), default=0)
    if not 1 <= degree <= 12 or terms[degree] != 1:
        raise ValueError("Expected a monic polynomial of degree 1 through 12")
    return tuple(terms.get(i, 0) for i in range(degree + 1))


def _modulus(p, modulus, limit):
    if isinstance(p, bool):
        raise TypeError("Expected an integer modulus")
    p = index(p)
    if not 2 <= p <= limit:
        raise ValueError(f"Expected a modulus from 2 through {limit}")
    poly = (0, 1) if modulus is None else _polynomial(p, modulus)
    return _coordinates(len(poly)-1), struct.pack(f"={len(poly)+1}I", p, *poly)


def GF(p, modulus=None):
    """The prime field Z/p, or its extension Z/p[x]/(modulus).

    Give the monic modulus as a string, GF(3, "x^2 + 1"), or as a mapping
    from exponents to coefficients, GF(3, {2: 1, 0: 1}). Element fields
    c0, c1, ... hold the coefficients of 1, x, x^2, ... The fastCD core
    checks primality and irreducibility at binding time.
    """
    base, params = _modulus(p, modulus, 2**31-1)
    return _tag(base, "gf32", params)


def Zmod(n, modulus=None):
    """Integers modulo n, optionally the quotient Z/n[x]/(modulus), modulus as for GF."""
    base, params = _modulus(n, modulus, 2**32-1)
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
