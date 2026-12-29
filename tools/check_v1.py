"""Optional integration check with local API and database checkouts."""
import argparse
from base64 import b64decode
import gzip
import json
import os
from pathlib import Path
import sys
import yaml

from . import local_site


def check(api, database, built, files):
    sys.path.insert(0, str(api.resolve()))
    from generator.schemas import Contract
    from generator.native import Native
    from generator.leaders import project, select

    contract = Contract()
    records, backends, raw, typed = built
    sha = local_site.digest(raw)
    prefix = "maps/M000001/"

    def read(kind, path):
        return contract.check(kind, json.loads(files[path]))

    manifest = read("manifest", "manifest.json")
    index = read("index", "index/maps.json")
    read("directory", "index.json")
    contract.check("snapshot", json.loads(gzip.decompress(files[manifest["snapshot"]["url"]])))
    doc = read("candidates", prefix+"kernels.json")
    perf = read("performance", prefix+"performance.json")
    leaders = read("leaders", prefix+"leaders.json")
    envelope = read("envelope", f"artifacts/{sha}.json")
    desc = contract.check("descriptor", json.loads(b64decode(envelope["payload"])))
    typed_sha = local_site.digest(typed)
    envelope = read("envelope", f"artifacts/{typed_sha}.json")
    typed_desc = contract.check("descriptor", json.loads(b64decode(envelope["payload"])))
    if typed_desc["sha256"] != typed_sha or len(typed) != typed_desc["size_bytes"]:
        raise ValueError("Wrong local coefficient binary")
    exported = set()
    for mid in index["ids"]:
        base = f"maps/{mid}/"
        choices = read("candidates", base+"kernels.json")
        results = read("performance", base+"performance.json")
        board = read("leaders", base+"leaders.json")
        if board != project(choices, results["measurements"]):
            raise ValueError(f"Inconsistent leaderboard for {mid}")
        for impl in choices["implementations"]:
            if not impl["id"].startswith("local-"):
                continue
            for k in impl["kernels"]:
                for dt in impl["data_types"]:
                    exported.add((mid, impl["id"], impl["algorithm"], impl["circuit"], k["id"], dt))
    signed = {(e["map"], e["implementation"], e["algorithm"], e["circuit"], e["kernel"], e["dtype"])
              for e in typed_desc["exports"]}
    if signed != exported or len(signed) != 8:
        raise ValueError("Incomplete coefficient exports")
    paths = ["maps/quaternion-multiplication/map.yml"]
    for r in records:
        paths += [f"algorithms/{r['algorithm_slug']}/algorithm.yml",
                  f"circuits/{r['family']}-{r['slug']}/circuit.yml",
                  f"implementations/{r['id']}.yml"]
        paths += ["kernels/" + v["kernel"] + ".yml" for v in r["variants"].values()]
    rows = [yaml.safe_load((database / p).read_bytes()) for p in paths]
    live = {r["id"]: r for r in rows}
    native = Native(manifests={r["id"]: r for r in records})
    live["M000001"]["_meta"] = {"implementations": list(native.manifests)}
    for r in records:
        live[r["circuit"]]["_meta"] = {"revision": 1}
        for b in backends:
            kid = r["variants"][b]["kernel"]
            if live[kid]["source"]["revision"] != desc["source_revision"]:
                raise ValueError(f"Different kernel revision for {kid}")
            target = {f: desc[f] for f in ("os", "architecture", "abi_version", "sha256")}
            exports = [e for e in desc["exports"] if e["kernel"] == kid]
            native.by_kernel[kid].append(dict(target, layouts=sorted({e["layout"] for e in exports}),
                                              data_types=sorted({e["dtype"] for e in exports})))
    native.rows["M000001"] = [r for r in perf["measurements"] if r["artifact"] == sha]
    candidates, measurements = native.for_map(live["M000001"], live)
    official = [i for i in doc["implementations"] if not i["id"].startswith("local-")]
    if candidates != official or project(doc, measurements)["profiles"] != {
        k: v for k, v in leaders["profiles"].items() if v["profile"]["dtype"] in ("float32", "float64")
    }:
        raise ValueError("Local fixture disagrees with the v1 generator")
    for key, entry in leaders["profiles"].items():
        fast = select(leaders, "fastest", profile_id=key)
        accurate = select(leaders, "most-accurate", profile_id=key, metric="relative-l2", normalization="l2")
        print(entry["profile"]["dtype"], "fastest", fast["kernel"], "most accurate", accurate["kernel"])
    print(f"v1 schemas and generator match. Read {len(paths)} database records for M000001.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("api", type=Path)
    parser.add_argument("database", type=Path)
    args = parser.parse_args()
    os.environ["OPENTANUKI_API"] = str(args.api)
    built = local_site.build()
    with local_site.site(built) as server:
        check(args.api, args.database, built, server.files)
