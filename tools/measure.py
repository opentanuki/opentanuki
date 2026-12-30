"""Measure this specific local binary before publishing its v1 leaderboard."""
from statistics import median
from tempfile import NamedTemporaryFile
from time import perf_counter_ns

import numpy as np

from opentanuki import _core
from opentanuki.algorithm import _BACKENDS
from opentanuki._leaders import host_platform

BATCH = 4096
TRIALS = 31
SEED = 44


def inputs(dtype):
    # At most 62 significant bits per exact output coefficient including
    # accumulation. The inputs are exact dyadics in the target precision.
    if np.finfo(np.longdouble).nmant < 63:
        raise RuntimeError("The demo needs at least 64 bits of significand for its reference")
    scale = 2**(15 if dtype == np.float32 else 29)
    rng = np.random.default_rng(SEED)
    data = rng.integers(-scale, scale, (2, BATCH, 4)).astype(dtype)
    reference_type = np.longdouble
    if dtype == np.complex128:
        data += 1j*rng.integers(-scale, scale, data.shape)
        reference_type = np.clongdouble
    x, y = data / dtype(scale)
    a, b = x.astype(reference_type), y.astype(reference_type)
    scalar = a[:, :1]*b[:, :1] - (a[:, 1:]*b[:, 1:]).sum(axis=1, keepdims=True)
    vector = a[:, :1]*b[:, 1:] + b[:, :1]*a[:, 1:] + np.cross(a[:, 1:], b[:, 1:])
    ref = np.concatenate([scalar, vector], axis=1)
    return x, y, ref


def benchmark(records, backends, sha, raw, *, complex_only=False):
    rows = []
    # Bind the just-built kernel file locally. The client independently downloads
    # and verifies the served bytes. No private key or benchmark code ships in it.
    with NamedTemporaryFile(suffix=".so") as file:
        file.write(raw)
        file.flush()
        for dtype in ((np.complex128,) if complex_only else (np.float32, np.float64)):
            dt = np.dtype(dtype)
            x, y, ref = inputs(dtype)
            out = np.empty_like(x)
            routines = {}
            for record in records:
                ids = tuple(record["variants"].get(b, {}).get("kernel") for b in _BACKENDS)
                for b in backends:
                    slot = _BACKENDS.index(b)
                    extra = (dt, dt.name, b"") if complex_only else ()
                    try:
                        fn = _core.bind(file, record["family"], record["id"], record["algorithm"],
                                        record["circuit"], tuple(record["input_dimensions"]),
                                        record["output_dimension"], dt.itemsize, slot, ids,
                                        record["symbols"][dt.name], sha, "local-benchmark", None,
                                        "local benchmark", record["variants"][b].get("fused_multiply_add", False),
                                        *extra)
                    except RuntimeError as exc:
                        if "unavailable on this CPU" in str(exc):
                            continue
                        raise
                    routines[ids[slot]] = fn
                    for _ in range(5):
                        fn(x, y, out=out)
            times = {kid: [] for kid in routines}
            order = list(routines)
            for _ in range(TRIALS):
                for kid in order:
                    fn = routines[kid]
                    start = perf_counter_ns()
                    fn(x, y, out=out)
                    elapsed = perf_counter_ns() - start
                    times[kid].append(elapsed / BATCH)
                order = order[1:] + order[:1]
            for kid, fn in routines.items():
                fn(x, y, out=out)
                diff = out - ref
                errors = np.sqrt((abs(diff)**2).sum(axis=1) / (abs(ref)**2).sum(axis=1))
                if not np.isfinite(errors).all() or errors.max() > 64*np.finfo(dtype).eps:
                    raise ValueError(f"Bad quaternion product from {kid}")
                timing = dict(samples=TRIALS, median_ns_per_element=median(times[kid]),
                              mean_ns_per_element=sum(times[kid])/TRIALS)
                stability = dict(metric="relative-l2", normalization="l2", samples=BATCH, undefined=0,
                                 mean=float(errors.mean()), maximum=float(errors.max()),
                                 p99=float(np.percentile(errors, 99)))
                rows.append(dict(kernel=kid, artifact=sha, dtype=dt.name, layout="row-major",
                                 benchmark=f"local-{kid}-{dt.name}", instance=records[0]["map"],
                                 protocol="dedicated/local-quaternion-v1", run_kind="dedicated",
                                 platform=host_platform(), workload=dict(distribution="uniform-dyadic",
                                                                        seed=SEED, trials=TRIALS),
                                 batch_size=BATCH, timing=timing, stability=stability))
    return rows
