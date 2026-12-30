"""Rank one map's kernels from its signed leaderboard. Website references cannot bind code.

"Most stable" and "fastest" compare the kernels of one map with each other.
Stability is a property of a kernel's arithmetic, so its ranking is keyed by
kernel and dtype and holds on every CPU. Timings hold only for the CPU model
that was measured.
"""
from dataclasses import dataclass
from functools import lru_cache
import math
import platform

from ._trust import DIGEST, require

PROFILE_FIELDS = ("domain", "basis", "input_dimensions", "output_dimension", "conditions")


@lru_cache(maxsize=1)
def host_platform():
    """Platform key for timing profiles. Only strategy="fastest" needs the CPU model."""
    cpu = None
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as source:
            for line in source:
                name, _, value = line.partition(":")
                if name.strip() == "model name" and value.strip():
                    cpu = value.strip()
                    break
    except OSError:
        pass
    return dict(os="linux", architecture=platform.machine(), cpu=cpu)


@lru_cache(maxsize=1)
def host_features():
    """Instruction sets that this CPU and kernel enable, as named in kernel requirements."""
    machine = platform.machine()
    flags = set()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as source:
            for line in source:
                name, _, value = line.partition(":")
                if name.strip() in ("flags", "Features"):
                    flags = set(value.split())
                    break
    except OSError:
        pass
    if machine == "x86_64":
        return frozenset({"sse2"} | (flags & {"sse2", "avx2", "fma", "avx512f"}))
    if machine == "aarch64":
        return frozenset({"neon"})
    return frozenset()


@dataclass(frozen=True)
class Selection:
    """How a ranked kernel was chosen. Kernel.reason summarizes it in words."""
    strategy: str
    kernel: str
    backend: str
    implementation: str
    artifact: str
    profile_id: str
    score: float
    metric: str
    normalization: str | None
    benchmarks: tuple
    rank: int
    ranked: int | None
    skipped: tuple
    batch_size: int | None
    protocol: str | None
    cpu: str | None
    selection_id: str
    source: str


def _score(value, positive=False):
    require(type(value) in (float, int) and math.isfinite(value) and value >= 0
            and (not positive or value > 0), "Invalid leaderboard score")
    return value


def tolerance_problem(entry, tolerances, metric, normalization, kind, artifacts):
    """Check every requested tolerance against one stability entry.

    Returns (problem, artifacts): a description of the first unmet
    tolerance or None, and the builds that satisfy a proven bound.
    """
    if entry is None:
        return f"no {metric} stability measurement", artifacts
    if "max_observed_error" in tolerances:
        limit = tolerances["max_observed_error"]
        if not entry["samples"] or entry["score"] > limit:
            return (f"maximum observed error {entry['score']:.3g} exceeds "
                    f"max_observed_error={limit:g}"), artifacts
    if "max_mean_error" in tolerances:
        limit, mean = tolerances["max_mean_error"], entry.get("mean")
        if mean is None:
            return "no measured mean error", artifacts
        if mean > limit:
            return f"mean error {mean:.3g} exceeds max_mean_error={limit:g}", artifacts
    if "max_proven_error" in tolerances:
        limit = tolerances["max_proven_error"]
        proven = {g["scope"]["artifact"] for g in entry.get("guarantees", ())
                  if isinstance(g, dict) and g.get("metric") == metric
                  and g.get("normalization", normalization) == normalization
                  and not g.get("hypotheses") and isinstance(g.get("scope"), dict)
                  and g["scope"].get("kernel") == entry["kernel"] and g["scope"].get("dtype") == kind
                  and type(g.get("bound")) in (int, float) and 0 <= g["bound"] <= limit}
        artifacts = [a for a in artifacts if a["sha256"] in proven]
        if not artifacts:
            return f"no proven {metric} bound within max_proven_error={limit:g} for a usable build", artifacts
    return None, artifacts


def stability_profile(board, mid, kind, metric, normalization, profile_id):
    """The unique stability ranking for this map, dtype, layout and error metric."""
    profiles = board.get("stability") or {}
    require(isinstance(profiles, dict), "Invalid stability rankings")
    matches = []
    for key, entry in profiles.items():
        p = entry["profile"]
        if (p["instance"] == mid and p["dtype"] == kind and p["layout"] == "row-major"
                and p["metric"] == metric and p["normalization"] == normalization
                and (profile_id is None or key == profile_id)):
            matches.append((key, entry))
    if len(matches) > 1:
        raise LookupError("Several stability workloads match. Pass profile_id= one of "
                          + ", ".join(sorted(k for k, _ in matches)))
    if not matches:
        return None, None
    key, entry = matches[0]
    ranking = entry["ranking"]
    require(isinstance(ranking, list) and len({e["kernel"] for e in ranking}) == len(ranking),
            "Invalid stability ranking")
    for e in ranking:
        _score(e["score"])
        require(type(e["samples"]) is int and e["samples"] > 0 and e.get("undefined", 0) == 0
                and (e.get("mean") is None or _score(e["mean"]) is not None)
                and isinstance(e["benchmarks"], list) and all(isinstance(b, str) for b in e["benchmarks"]),
                "Invalid stability entry")
    require(ranking == sorted(ranking, key=lambda e: (e["score"], e["kernel"])), "Unsorted stability ranking")
    return key, entry


def fastest_profile(board, mid, kind, batch_size, profile_id):
    """The unique timing profile measured on this CPU model, or None."""
    target = host_platform()
    if target["cpu"] is None:
        return None, None
    profiles = board.get("profiles") or {}
    require(isinstance(profiles, dict), "Invalid timing profiles")
    matches = []
    for key, entry in profiles.items():
        p = entry["profile"]
        if (p["instance"] != mid or p["platform"] != target or p["dtype"] != kind
                or p["layout"] != "row-major" or type(p["batch_size"]) is not int
                or p["batch_size"] <= 0 or (batch_size is not None and p["batch_size"] != batch_size)
                or (profile_id is not None and key != profile_id)):
            continue
        require(isinstance(p["protocol"], str) and p["protocol"] and p["workload"],
                "Incomplete leaderboard profile")
        if p["protocol"].split("/")[0] != "dedicated" or "fastest" not in entry["leaders"]:
            continue
        matches.append((key, entry))
    if len(matches) > 1:
        raise LookupError("Several timing profiles match this CPU. Pass batch_size= or profile_id= one of "
                          + ", ".join(sorted(k for k, _ in matches)))
    return matches[0] if matches else (None, None)


def check_entry(entry, profile, impl, kernel):
    """A ranked entry must describe exactly the candidate it names."""
    require(entry["implementation"] == impl["id"] and entry["algorithm"] == impl["algorithm"]
            and entry["circuit"] == impl["circuit"] and entry["backend"] == kernel["backend"]
            and entry.get("fused_multiply_add", kernel["fused_multiply_add"]) == kernel["fused_multiply_add"]
            and all(profile[f] == impl[f] for f in PROFILE_FIELDS),
            f"Ranking entry for {entry['kernel']} does not match its candidate metadata")


def check_pick(pick, profile, impl, kernel):
    check_entry(pick, profile, impl, kernel)
    require(isinstance(pick["benchmark"], str) and pick["benchmark"]
            and isinstance(pick["artifact"], str) and DIGEST.fullmatch(pick["artifact"]),
            "Invalid winner provenance")


__all__ = ["Selection", "host_platform", "host_features"]
