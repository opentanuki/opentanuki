"""Prepare native algorithms once and call the resulting C object repeatedly."""
import os
import platform
import re

import numpy as np

from . import _core, _leaders
from ._api import Client, require

_BACKENDS = ("auto", "scalar", "sse2", "avx2", "avx512", "neon")
_FEATURES = {"scalar": set(), "sse2": {"sse2"}, "avx2": {"avx2", "fma"},
             "avx512": {"avx2", "avx512f"}, "neon": {"neon"}}


def get(*, map, client=None, dtype=np.float64, backend="auto", kernel=None, strategy="default",
        batch_size=None, profile_id=None, error_metric=None, normalization=None):
    """Bind a default, an explicit kernel or an exact v1 leaderboard winner.

    For fastest or most-accurate, batch_size selects the benchmark profile.
    Inspect the bound kernel's selection for its score and measurement source.

    Inputs must be aligned, native-endian C-contiguous NumPy arrays with
    identical batch axes. Use out= for disjoint, preallocated output.
    """
    strategy = strategy.replace("_", "-")
    if strategy not in ("default", "fastest", "most-accurate"):
        raise ValueError("Unknown strategy")
    if strategy == "default" and (batch_size is not None or profile_id is not None):
        raise ValueError("A benchmark profile requires a leaderboard strategy")
    if strategy != "default" and (backend != "auto" or kernel is not None):
        raise ValueError("Choose either a leaderboard strategy or an explicit backend or kernel")
    if strategy != "most-accurate" and (error_metric is not None or normalization is not None):
        raise ValueError("Error metrics require most-accurate")
    if batch_size is not None and (type(batch_size) is not int or batch_size <= 0):
        raise ValueError("Expected a positive integer batch size")
    if error_metric is None:
        error_metric = "relative-l2"
    if normalization is None:
        normalization = "l2"
    dt = np.dtype(dtype)
    if dt not in (np.dtype("float32"), np.dtype("float64")):
        raise TypeError("Expected native float32 or float64")
    if backend not in _BACKENDS:
        raise ValueError(f"Unknown backend {backend}")
    if client is None:
        path = os.getenv("OPENTANUKI_CONFIG")
        if not path:
            raise ValueError("Provide client=Client(config) or set OPENTANUKI_CONFIG")
        client = Client(path)
    manifest = client._manifest()
    mid, slug = client._map(map, manifest["update"])
    doc = client._json(f"maps/{mid}/kernels.json")
    require(doc["map"] == mid, "Wrong map in candidate index")
    candidates = [i for i in doc["implementations"] if i["instance"] == mid and not i["parameters"]
                  and dt.name in i["data_types"] and "row-major" in i["layouts"]
                  and i["domain"] in (None, "D000001") and i["conditions"] in ({}, {"assumptions": []})
                  and i["batched"] is True and (kernel is None or any(k["id"] == kernel for k in i["kernels"]))]
    selection = artifact = None
    if strategy != "default":
        impl, selection, artifact = _leaders.resolve(
            client, doc, candidates, strategy, dt.name, batch_size, profile_id, error_metric, normalization)
        kernel, backend = selection.kernel, selection.backend
    else:
        if len(candidates) > 1:
            preferred = client._defaults.get(mid)
            if preferred:
                candidates = [i for i in candidates if i["id"] == preferred]
            else:
                candidates = [i for i in candidates if i["default"]]
        if len(candidates) != 1:
            raise LookupError("No unique eligible implementation for this request")
        impl, = candidates
    variants = {}
    for k in impl["kernels"]:
        b = k["backend"]
        if kernel is not None and k["id"] != kernel:
            continue
        if backend != "auto" and backend != b:
            continue
        for a in k["artifacts"]:
            if artifact is not None and a["sha256"] != artifact:
                continue
            if (a["os"] == "linux" and a["architecture"] == platform.machine() and a["abi_version"] == 3
                    and dt.name in a["data_types"] and "row-major" in a["layouts"]):
                require(set(a) <= {"os", "architecture", "abi_version", "sha256", "data_types", "layouts"},
                        "Unsupported runtime requirements")
                require(b in _FEATURES and set(k["requires"]) == _FEATURES[b]
                        and k["architecture"] in ("generic", platform.machine()), "Unsupported CPU requirements")
                require(b not in variants, "Ambiguous native variant")
                variants[b] = (k, a["sha256"])
    if not variants:
        raise LookupError("No matching native build")
    if kernel is not None:
        backend, = variants
    digests = {sha for _, sha in variants.values()}
    require(len(digests) == 1, "Auto dispatch requires a single library")
    sha, = digests
    desc = client._descriptor(sha)
    ids = [None] * len(_BACKENDS)
    symbols = set()
    for b, (k, _) in variants.items():
        expected = dict(map=mid, algorithm=impl["algorithm"], circuit=impl["circuit"],
                        implementation=impl["id"], kernel=k["id"], dtype=dt.name,
                        layout="row-major", requires=k["requires"])
        exports = [e for e in desc["exports"] if e == dict(expected, symbol=e.get("symbol"))]
        require(len(exports) == 1, "No unique matching signed export")
        symbols.add(exports[0]["symbol"])
        ids[_BACKENDS.index(b)] = k["id"]
    require(len(symbols) == 1, "Inconsistent native symbols")
    symbol, = symbols
    require(re.fullmatch("ot_[a-z0-9_]+", symbol), "Invalid export symbol")
    with client._library(desc) as library:
        return _core.bind(library, slug, impl["id"], impl["algorithm"], impl["circuit"],
                          tuple(impl["input_dimensions"]), impl["output_dimension"], dt.itemsize,
                          _BACKENDS.index(backend), tuple(ids), symbol, sha, manifest["update"], selection)
