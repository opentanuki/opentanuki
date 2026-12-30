"""Select one kernel for a map, then bind and run exactly that kernel."""
import math
import platform
import re
import threading

import numpy as np

from . import _core, _leaders, domains
from ._api import Client, libc_problem
from ._leaders import Selection
from ._trust import DIGEST, require

# Native backend slots in ABI order. Slot 0 (native auto dispatch) is never bound.
_BACKENDS = ("auto", "scalar", "sse2", "avx2", "avx512", "neon")
BACKENDS = _BACKENDS[1:]
_FEATURES = {"scalar": set(), "sse2": {"sse2"}, "avx2": {"avx2", "fma"},
             "avx512": {"avx2", "avx512f"}, "neon": {"neon"}}
_KNOWN = set().union(*_FEATURES.values())
STRATEGIES = ("most-stable", "fastest")
_ALIASES = {"default": "most-stable", "most-stable": "most-stable", "most-accurate": "most-stable",
            "fastest": "fastest"}
TOLERANCES = ("max_mean_error", "max_observed_error", "max_proven_error")
_ARTIFACT_FIELDS = {"os", "architecture", "abi_version", "sha256", "data_types", "layouts",
                    "libc", "minimum_libc"}
_PROFILE_ROW = ("instance", "platform", "dtype", "layout", "batch_size", "protocol", "workload")

_default = None
_lock = threading.Lock()


def _default_client():
    global _default
    with _lock:
        if _default is None:
            _default = Client()
        return _default


def _text(name, value):
    if value is None:
        return
    if not isinstance(value, str) or not value:
        raise TypeError(f"Expected {name} as a nonempty string, not {type(value).__name__}")


def _tolerances(values):
    checked = {}
    for name, value in values.items():
        if value is None:
            continue
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise TypeError(f"Expected {name} as a real number, not {type(value).__name__}")
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Expected {name} to be finite and nonnegative")
        checked[name] = value
    return checked


def _kernel_problem(k):
    """Why this computer cannot run kernel k, or None."""
    b, required = k["backend"], k["requires"]
    if b not in _FEATURES:
        return f"unknown backend {b!r}"
    if not isinstance(required, list) or not set(required) <= _KNOWN:
        return "unknown instruction requirement"
    if set(required) != _FEATURES[b]:
        return f"requirements {sorted(required)} do not match backend {b}"
    if k["architecture"] not in ("generic", platform.machine()):
        return f"built for {k['architecture']}"
    if type(k["fused_multiply_add"]) is not bool:
        return "invalid fused_multiply_add flag"
    missing = set(required) - _leaders.host_features()
    if missing:
        return "CPU lacks " + ", ".join(sorted(missing))
    return None


def _artifact_problem(a, kind):
    """Why this process cannot load build a for kind, or None."""
    extra = set(a) - _ARTIFACT_FIELDS
    if extra:
        return "unsupported runtime requirement " + ", ".join(sorted(extra))
    if a["os"] != "linux" or a["architecture"] != platform.machine():
        return f"no build for linux on {platform.machine()}"
    if a["abi_version"] != 3:
        return "unsupported native ABI"
    if kind not in a["data_types"] or "row-major" not in a["layouts"]:
        return f"no row-major {kind} build"
    if not (isinstance(a["sha256"], str) and DIGEST.fullmatch(a["sha256"])):
        return "invalid artifact digest"
    return libc_problem(a)


def _resolve(client, update, mapping, algorithm, circuit, kernel):
    """Follow catalogue links to the map, retaining the IDs as binding constraints."""
    parent = owner = None
    if mapping is None and algorithm is None and circuit is None:
        record = client._record("kernel", kernel, update)
        circuit = record.get("circuit")
        require(isinstance(circuit, str) and re.fullmatch("C[0-9]{6,}", circuit),
                f"Invalid circuit for {kernel}")
    if circuit is not None:
        record = client._record("circuit", circuit, update)
        circuit = record["id"]
        parent = record.get("algorithm")
        require(isinstance(parent, str) and re.fullmatch("A[0-9]{6,}", parent),
                f"Invalid algorithm for {circuit}")
        if algorithm is None:
            algorithm = parent
    if algorithm is not None:
        record = client._record("algorithm", algorithm, update)
        algorithm = record["id"]
        if parent is not None and algorithm != parent:
            raise LookupError(f"Circuit {circuit} belongs to {parent}, not {algorithm}")
        owner = record.get("map")
        require(isinstance(owner, str) and re.fullmatch("M[0-9]{6,}", owner),
                f"Invalid map for {algorithm}")
        if mapping is None:
            mapping = owner
    mid, slug = client._map(mapping, update)
    if owner is not None and mid != owner:
        raise LookupError(f"Algorithm {algorithm} belongs to {owner}, not {mid}")
    return mid, slug, algorithm, circuit


def _options(impls, kind, kernel, backend, algorithm, circuit):
    """Kernels this computer can run, with their usable builds, and reasons for the rest."""
    runnable, rejected, seen = {}, {}, set()
    for impl in impls:
        for k in impl["kernels"]:
            kid = k["id"]
            require(kid not in seen, f"Duplicate kernel {kid} in candidates")
            seen.add(kid)
            if kernel is not None and kid != kernel:
                continue
            if algorithm is not None and impl["algorithm"] != algorithm:
                rejected[kid] = f"excluded by algorithm={algorithm!r}"
                continue
            if circuit is not None and impl["circuit"] != circuit:
                rejected[kid] = f"excluded by circuit={circuit!r}"
                continue
            if backend is not None and k["backend"] != backend:
                rejected[kid] = f"excluded by backend={backend!r}"
                continue
            problem, builds, problems = _kernel_problem(k), [], []
            if problem is None:
                for a in k["artifacts"]:
                    p = _artifact_problem(a, kind)
                    (problems if p else builds).append(p or a)
                if not builds:
                    problem = problems[0] if problems else "no compiled build"
            if problem:
                rejected[kid] = problem
            else:
                runnable[kid] = (impl, k, sorted(builds, key=lambda a: a["sha256"]))
    return runnable, rejected


def _consistent(doc, other, name):
    require(all(other[f] == doc[f] for f in ("map", "revision", "selection_id"))
            and isinstance(doc["selection_id"], str) and re.fullmatch(r"[a-f0-9]{64}", doc["selection_id"]),
            f"Stale or inconsistent {name}")


def _available(board, mid, kind, metric, normalization, runnable):
    """Strategies with data for this request, for error messages."""
    found = []
    try:
        _, entry = _leaders.stability_profile(board, mid, kind, metric, normalization, None)
        stable = entry is not None and any(e["kernel"] in runnable for e in entry["ranking"])
    except LookupError:
        stable = True
    if stable:
        found.append("most-stable")
    try:
        _, entry = _leaders.fastest_profile(board, mid, kind, None, None)
        fast = entry is not None
    except LookupError:
        fast = True
    if fast:
        found.append("fastest")
    return found


def _unmet(summary, skipped, strategies, runnable):
    parts = [summary]
    if skipped:
        parts.append("Kernels considered: " + "; ".join(f"{k} ({why})" for k, why in skipped) + ".")
    if strategies is not None:
        parts.append("Valid strategies here: " + (", ".join(strategies) if strategies else "none") + ".")
    if runnable:
        parts.append("Kernels this computer can run: " + ", ".join(sorted(runnable)) + ".")
    return " ".join(parts)


def _met(tolerances):
    return "".join(f", {name}={value:g}" for name, value in tolerances.items())


def get(*, map=None, algorithm=None, circuit=None, strategy=None, dtype=np.float64, client=None,
        backend=None, kernel=None,
        batch_size=None, profile_id=None, error_metric=None, normalization=None,
        max_mean_error=None, max_observed_error=None, max_proven_error=None):
    """Select one kernel and return a callable that runs exactly it.

    Pass a map, algorithm or circuit by ID or canonical slug, or a kernel
    by ID. Each can stand alone. Combined selectors must agree. Ranking
    considers only kernels that match every selector.

    With no strategy, run the kernel measured to be the most stable for this
    map: the lowest maximum observed error (relative-l2, normalization l2
    unless error_metric and normalization say otherwise) among the map's
    kernels that this computer can run. Stability rankings hold on every
    CPU. strategy="fastest" picks the lowest median time measured on this
    CPU model and raises LookupError on a CPU without timings. Both labels
    compare the kernels of one map with each other.

    backend restricts the candidates to one instruction set. kernel names
    one kernel and bypasses ranking. max_mean_error, max_observed_error and
    max_proven_error are inclusive tolerances that a kernel must meet with
    applicable evidence. A request that no kernel meets raises LookupError
    with the unmet requirements. The returned Kernel exposes kernel, backend,
    selection and reason, and never substitutes another kernel.

    Exact domains select their unique signed implementation. Pass np.int64,
    np.complex128, ot.rational, ot.GF(p), ot.Zmod(n) or ot.ring(add, mul)
    as dtype for quaternion multiplication, and ot.group or ot.loop for
    the elementwise table products.

    Inputs must be aligned, native-endian, C-contiguous numpy.ndarray objects
    (not subclasses) with identical batch axes. Use out= for a disjoint,
    preallocated output.
    """
    if map is None and algorithm is None and circuit is None and kernel is None:
        raise TypeError("Pass at least one of map=, algorithm=, circuit= or kernel=")
    for name, value in (("map", map), ("algorithm", algorithm), ("circuit", circuit),
                        ("strategy", strategy), ("backend", backend), ("kernel", kernel),
                        ("profile_id", profile_id), ("error_metric", error_metric),
                        ("normalization", normalization)):
        _text(name, value)
    if batch_size is not None:
        if type(batch_size) is not int:
            raise TypeError(f"Expected batch_size as an int, not {type(batch_size).__name__}")
        if batch_size <= 0:
            raise ValueError("Expected a positive batch size")
    if client is not None and not isinstance(client, Client):
        raise TypeError("Expected client to be an opentanuki.Client")
    tolerances = _tolerances(dict(max_mean_error=max_mean_error, max_observed_error=max_observed_error,
                                  max_proven_error=max_proven_error))
    chosen = strategy is not None
    canonical = _ALIASES.get((strategy or "most-stable").replace("_", "-"))
    if canonical is None:
        raise ValueError(f"Unknown strategy {strategy!r}. Valid strategies: most-stable (the default), fastest")
    if backend == "auto":
        backend = None
    if backend is not None and backend not in BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}. Valid backends: " + ", ".join(BACKENDS))
    if kernel is not None and chosen:
        raise ValueError("Pass either kernel= or strategy=. An explicit kernel bypasses ranking")
    if kernel is not None and (batch_size is not None or profile_id is not None):
        raise ValueError("An explicit kernel cannot select a benchmark profile")
    if batch_size is not None and canonical != "fastest":
        raise ValueError("batch_size selects a timing profile and applies only to strategy='fastest'. "
                         "Stability rankings do not depend on the CPU or the batch size")
    ranked_by_error = (canonical == "most-stable" and kernel is None) or bool(tolerances)
    if (error_metric is not None or normalization is not None) and not ranked_by_error:
        raise ValueError("error_metric and normalization apply to most-stable and to max_*_error tolerances")
    dt, kind, params = domains.resolve(dtype)
    typed = kind not in ("float32", "float64")
    exact = typed and kind != "complex128"
    if exact and (canonical == "fastest" or tolerances or any(
            v is not None for v in (profile_id, error_metric, normalization))):
        raise LookupError(f"Exact {kind} arithmetic has no timing or error measurements to rank. "
                          "Omit strategy, profile and tolerance arguments")
    metric = error_metric or "relative-l2"
    norm = normalization or "l2"
    if client is None:
        client = _default_client()

    manifest = client._manifest()
    mid, slug, algorithm, circuit = _resolve(client, manifest["update"], map, algorithm, circuit, kernel)
    doc = client._json(f"maps/{mid}/kernels.json")
    require(doc["map"] == mid, "Wrong map in candidate index")
    valid_domains = (None,) if typed else (None, "D000001")
    impls = [i for i in doc["implementations"] if i["instance"] == mid and not i["parameters"]
             and kind in i["data_types"] and "row-major" in i["layouts"]
             and i["domain"] in valid_domains and i["conditions"] in ({}, {"assumptions": []})
             and i["batched"] is True]
    runnable, rejected = _options(impls, kind, kernel, backend, algorithm, circuit)
    scope = ", ".join(f"{name}={value}" for name, value in (("algorithm", algorithm), ("circuit", circuit))
                      if value is not None)
    what = f"{slug} in {kind}" + (f" with {scope}" if scope else "")
    if scope and not runnable and kernel is None:
        raise LookupError(_unmet(f"No compatible kernel for {what}.", tuple(rejected.items()), None, None))
    note = "" if chosen else " (the default)"
    selection = None
    board = None

    def board_for(name):
        nonlocal board
        if board is None:
            board = client._leaderboard(mid)
            _consistent(doc, board, name)
        return board

    if kernel is not None or exact:
        if kernel is not None and kernel not in runnable:
            why = rejected.get(kernel, f"not a {kind} row-major candidate")
            raise LookupError(_unmet(f"Kernel {kernel} cannot run {what} here: {why}.", (), None, None))
        if exact and kernel is None and len(runnable) != 1:
            raise LookupError(_unmet(f"No unique exact implementation for {what}. Pass kernel=.",
                                     tuple(rejected.items()), None, runnable))
        kid = kernel or next(iter(runnable))
        impl, k, builds = runnable[kid]
        if tolerances:
            b = board_for("leaderboard")
            key, entry = _leaders.stability_profile(b, mid, kind, metric, norm, None)
            stats = next((e for e in entry["ranking"] if e["kernel"] == kid), None) if entry else None
            problem, builds = _leaders.tolerance_problem(stats, tolerances, metric, norm, kind, builds)
            if problem:
                raise LookupError(_unmet(f"Kernel {kid} does not meet the request for {what}: {problem}.",
                                         (), None, None))
        if exact:
            reason = (f"exact {kind} arithmetic: {kid} is the only signed implementation of {slug} for "
                      "this dtype, and exact results have no rounding error to rank")
        else:
            reason = f"explicit kernel {kid} ({k['backend']}) requested, so no ranking applied{_met(tolerances)}"
    elif canonical == "most-stable":
        b = board_for("leaderboard")
        key, entry = _leaders.stability_profile(b, mid, kind, metric, norm, profile_id)
        if entry is None:
            raise LookupError(_unmet(f"No {metric} ({norm}) stability measurements for {what}.", (),
                                     _available(b, mid, kind, metric, norm, runnable), runnable))
        ranking, skipped = entry["ranking"], []
        for rank, e in enumerate(ranking, 1):
            kid = e["kernel"]
            if kid not in runnable:
                skipped.append((kid, rejected.get(kid, f"not a {kind} row-major candidate")))
                continue
            impl, k, builds = runnable[kid]
            _leaders.check_entry(e, entry["profile"], impl, k)
            problem, builds = _leaders.tolerance_problem(e, tolerances, metric, norm, kind, builds)
            if problem is None:
                break
            skipped.append((kid, problem))
        else:
            raise LookupError(_unmet(f"No kernel meets the most-stable request for {what}.", skipped,
                                     _available(b, mid, kind, metric, norm, runnable), runnable))
        selection = Selection("most-stable", kid, k["backend"], impl["id"], builds[0]["sha256"], key,
                              e["score"], metric, norm, tuple(e["benchmarks"]), rank, len(ranking),
                              tuple(skipped), None, None, None, doc["selection_id"], "leaderboard")
        reason = (f"most-stable{note}: {kid} ({k['backend']}) ranks {rank} of {len(ranking)} kernels of "
                  f"{slug} by maximum observed {metric} error in {kind} ({e['score']:.3g}, normalization "
                  f"{norm}); stability rankings hold on every CPU{_met(tolerances)}")
    else:
        b = board_for("leaderboard")
        key, entry = _leaders.fastest_profile(b, mid, kind, batch_size, profile_id)
        cpu = _leaders.host_platform()["cpu"]
        if entry is None:
            where = f"this CPU ({cpu})" if cpu else "this CPU, whose model /proc/cpuinfo does not name"
            raise LookupError(_unmet(f"No timings for {what} on {where}. 'fastest' compares kernels "
                                     "timed on the same CPU model.", (),
                                     _available(b, mid, kind, metric, norm, runnable), runnable))
        p, pick = entry["profile"], entry["leaders"]["fastest"]
        _leaders._score(pick["score"], positive=True)
        winner = runnable.get(pick["kernel"])
        if not tolerances and winner and any(a["sha256"] == pick["artifact"] for a in winner[2]):
            impl, k, _ = winner
            _leaders.check_pick(pick, p, impl, k)
            kid, sha, score, bench, rank, ranked, skipped, source = (
                pick["kernel"], pick["artifact"], pick["score"], pick["benchmark"], 1, None, [], "leaderboard")
        else:
            perf = client._json(f"maps/{mid}/performance.json", 64 << 20)
            _consistent(doc, perf, "performance index")
            stats = {}
            if tolerances:
                _, sentry = _leaders.stability_profile(b, mid, kind, metric, norm, None)
                stats = {e["kernel"]: e for e in sentry["ranking"]} if sentry else {}
            rows = []
            for row in perf["measurements"]:
                timing = row.get("timing") or {}
                median = timing.get("median_ns_per_element")
                if (all(row.get(f) == p[f] for f in _PROFILE_ROW) and row.get("run_kind", "dedicated") == "dedicated"
                        and type(median) in (int, float) and math.isfinite(median) and median > 0):
                    rows.append((median, row["kernel"], row["artifact"], row["benchmark"]))
            rows.sort()
            skipped, seen = [], set()
            for rank, (score, kid, sha, bench) in enumerate(rows, 1):
                if kid in seen:
                    continue
                seen.add(kid)
                if kid not in runnable:
                    skipped.append((kid, rejected.get(kid, f"not a {kind} row-major candidate")))
                    continue
                impl, k, builds = runnable[kid]
                if not all(p[f] == impl[f] for f in _leaders.PROFILE_FIELDS):
                    skipped.append((kid, "measured under a different specialization"))
                    continue
                builds = [a for a in builds if a["sha256"] == sha]
                if not builds:
                    skipped.append((kid, "its timed build cannot load here"))
                    continue
                problem, builds = _leaders.tolerance_problem(stats.get(kid), tolerances, metric, norm, kind,
                                                             builds) if tolerances else (None, builds)
                if problem is None:
                    break
                skipped.append((kid, problem))
            else:
                raise LookupError(_unmet(f"No kernel meets the fastest request for {what} on {cpu}.",
                                         skipped, _available(b, mid, kind, metric, norm, runnable), runnable))
            rank, ranked, source = len(seen), len({r[1] for r in rows}), "measurements"
        builds = [{"sha256": sha}]
        selection = Selection("fastest", kid, k["backend"], impl["id"], sha, key, score,
                              "median_ns_per_element", None, (bench,), rank, ranked, tuple(skipped),
                              p["batch_size"], p["protocol"], cpu, doc["selection_id"], source)
        reason = (f"fastest: {kid} ({k['backend']}) has the lowest median time ({score:.3g} ns per "
                  f"evaluation) among kernels of {slug} timed on {cpu} for batches of {p['batch_size']} "
                  f"({p['protocol']}){_met(tolerances)}")
    if scope:
        reason += f". Restricted to {scope}"
    if selection is not None and selection.skipped:
        reason += ". Passed over: " + "; ".join(f"{s} ({why})" for s, why in selection.skipped)
    return _bind(client, manifest, mid, slug, impl, k, builds[0]["sha256"], dt, kind, params, typed,
                 selection, reason)


def _bind(client, manifest, mid, slug, impl, k, sha, dt, kind, params, typed, selection, reason):
    """Load the signed library and bind the chosen kernel's backend, never native auto dispatch."""
    desc = client._descriptor(sha)
    expected = dict(map=mid, algorithm=impl["algorithm"], circuit=impl["circuit"],
                    implementation=impl["id"], kernel=k["id"], dtype=kind,
                    layout="row-major", requires=k["requires"])
    exports = [e for e in desc["exports"] if e == dict(expected, symbol=e.get("symbol"))]
    require(len(exports) == 1, f"No unique matching signed export for {k['id']}")
    symbol = exports[0]["symbol"]
    require(isinstance(symbol, str) and re.fullmatch("ot_[a-z0-9_]+", symbol), "Invalid export symbol")
    backend = k["backend"]
    if typed:
        require(backend == "scalar" and symbol == "ot_coeff_v1_" + kind, "Wrong coefficient export")
    slot = _BACKENDS.index(backend)
    ids = [None] * len(_BACKENDS)
    ids[slot] = k["id"]
    extra = (dt, kind, params) if typed else ()
    with client._library(desc) as library:
        try:
            return _core.bind(library, slug, impl["id"], impl["algorithm"], impl["circuit"],
                              tuple(impl["input_dimensions"]), impl["output_dimension"], dt.itemsize,
                              slot, tuple(ids), symbol, sha, manifest["update"], selection, reason,
                              k["fused_multiply_add"], *extra)
        except RuntimeError as exc:
            if "unavailable on this CPU" in str(exc):
                raise RuntimeError(f"Kernel {k['id']} ({backend}) is unavailable on this CPU, although "
                                   "/proc/cpuinfo lists its instructions") from exc
            raise
