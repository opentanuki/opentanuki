"""Resolve a measured v1 winner for one map. Website references cannot bind code."""
from dataclasses import dataclass
from functools import lru_cache
import math
import platform
import re

from ._api import require


@lru_cache(maxsize=1)
def host_platform():
    with open("/proc/cpuinfo", encoding="utf-8") as source:
        for line in source:
            name, _, value = line.partition(":")
            if name.strip() == "model name" and value.strip():
                cpu = value.strip()
                break
        else:
            raise LookupError("No CPU model available for exact leaderboard matching")
    return dict(os="linux", architecture=platform.machine(), cpu=cpu)


@dataclass(frozen=True)
class Selection:
    strategy: str
    kernel: str
    backend: str
    profile_id: str
    benchmark: str
    batch_size: int
    score: float
    metric: str
    normalization: str | None
    protocol: str
    cpu: str
    selection_id: str


def resolve(client, doc, candidates, strategy, dtype, batch_size, profile_id, metric, normalization):
    mid = doc["map"]
    board = client._json(f"maps/{mid}/leaders.json")
    require(all(board[field] == doc[field] for field in ("map", "revision", "selection_id"))
            and re.fullmatch(r"[a-f0-9]{64}", doc["selection_id"]), "Stale or inconsistent leaderboard")
    profiles = board["profiles"]
    if profile_id is not None:
        profiles = {profile_id: profiles[profile_id]} if profile_id in profiles else {}
    target = host_platform()
    matches = []
    for key, entry in profiles.items():
        p = entry["profile"]
        if (p["instance"] != mid or p["platform"] != target or p["dtype"] != dtype
                or p["layout"] != "row-major" or type(p["batch_size"]) is not int
                or p["batch_size"] <= 0 or (batch_size is not None and p["batch_size"] != batch_size)):
            continue
        require(isinstance(p["protocol"], str) and p["protocol"] and p["workload"],
                "Incomplete leaderboard profile")
        if strategy == "fastest" and p["protocol"].split("/")[0] != "dedicated":
            continue
        pick = entry["leaders"].get(strategy.replace("-", "_"))
        if strategy == "most-accurate":
            pick = (pick or {}).get(metric, {}).get(normalization)
        if pick is not None:
            matches.append((key, p, pick))
    if not matches:
        raise LookupError("No matching measured leader for this CPU, dtype, batch and metric")
    if len(matches) != 1:
        raise LookupError("Ambiguous leaderboard. Specify batch_size or profile_id")
    key, p, pick = matches[0]
    score = pick["score"]
    require(type(score) in (float, int) and math.isfinite(score) and score >= 0
            and (strategy != "fastest" or score > 0), "Invalid leaderboard score")
    require(isinstance(pick["benchmark"], str) and pick["benchmark"]
            and re.fullmatch(r"[0-9a-f]{64}", pick["artifact"]), "Invalid winner provenance")
    fields = ("domain", "basis", "input_dimensions", "output_dimension", "conditions")
    eligible = [i for i in candidates if i["id"] == pick["implementation"]
                and i["algorithm"] == pick["algorithm"] and i["circuit"] == pick["circuit"]
                and all(p[f] == i[f] for f in fields)]
    require(len(eligible) == 1, "Leaderboard winner does not match candidate metadata")
    # Check the measured kernel itself even when dispatch may use a sibling.
    artifacts = (a for k in eligible[0]["kernels"]
                 if k["id"] == pick["kernel"] and k["backend"] == pick["backend"]
                 for a in k["artifacts"])
    require(any(a["sha256"] == pick["artifact"] and dtype in a["data_types"]
                and p["layout"] in a["layouts"] and a["os"] == target["os"]
                and a["architecture"] == target["architecture"] and a["abi_version"] == 3
                for a in artifacts), "Leaderboard winner has no matching artifact")
    selection = Selection(strategy, pick["kernel"], pick["backend"], key, pick["benchmark"],
                          p["batch_size"], score, metric if strategy == "most-accurate"
                          else "median_ns_per_element", normalization if strategy == "most-accurate"
                          else None, p["protocol"], target["cpu"], doc["selection_id"])
    return eligible[0], selection, pick["artifact"]
