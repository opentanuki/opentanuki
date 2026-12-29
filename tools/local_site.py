"""Build and serve a single API v1 fixture on the loopback interface."""
import argparse
from base64 import b64encode
from datetime import datetime, timezone
import gzip
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
import uuid

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import rfc8785

from .measure import benchmark
from . import coefficients


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(os.environ.get("OPENTANUKI_KERNELS", ROOT.parent / "kernels"))
REVISION = "5d54d2d51e25cb630143ece1be1a08770215cc13"
DATABASE = "3a8330b5043251ac7ff0cbbbd011c76278587ba3"
FLAGS = {"scalar": [], "sse2": ["-msse2"], "avx2": ["-mavx2", "-mfma"],
         "avx512": ["-mavx512f"], "neon": []}


def build(root=FIXTURE):
    """Compile only the direct and eleven-product quaternion implementations."""
    if sys.platform != "linux":
        raise RuntimeError("The local demo currently builds Linux shared objects")
    # Select the same files from a full checkout or the small offline bundle.
    with TemporaryDirectory() as source:
        for line in (ROOT/"tools/fixture.sha256").read_text().splitlines():
            expected, name = line.split("  ", 1)
            data = (Path(root)/name).read_bytes()
            if digest(data) != expected:
                raise ValueError(f"Expected {name} from kernels at {REVISION}")
            dest = Path(source)/name
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(data)
        return (*_compile(Path(source)), coefficients.build(Path(source)))


def _compile(root):
    spec = importlib.util.spec_from_file_location("ot_registry", root / "tools/registry.py")
    registry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(registry)
    cpu = platform.machine()
    backends = ["scalar"]
    cc = shlex.split(os.environ.get("CC", "cc"))
    cc += ["-std=c17", "-O3", "-fPIC", "-fvisibility=hidden", "-DOT_BUILD",
           "-fno-fast-math", "-ffp-contract=off", "-Iinclude", "-Isrc"]
    if cpu == "x86_64":
        backends += ["sse2", "avx2", "avx512"]
        cc.append("-DOT_X86")
    elif cpu == "aarch64":
        backends.append("neon")
        cc.append("-DOT_ARM64")
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        records = registry.discover(root)
        if [r["id"] for r in records] != ["I000007", "I000010"]:
            raise ValueError("Unexpected quaternion implementation set")
        registry.generate(records, out, backends)
        cc += ["-I" + str(out)]
        objects = [out / "dispatch.o"]
        subprocess.run([*cc, "-c", "src/dispatch.c", "-o", objects[0]], cwd=root, check=True)
        for record in records:
            folder = Path(record["directory"])
            for backend in backends:
                v = record["variants"][backend]
                source = folder / v["source"]
                flags = ["-D" + d for d in registry.definitions(record, v)] + FLAGS[backend]
                if backend != "scalar":
                    flags.append("-fno-tree-vectorize")
                obj = out / (v["kernel"] + ".o")
                subprocess.run([*cc, "-I" + str(folder.parent), *flags, "-c", source, "-o", obj],
                               cwd=root, check=True)
                objects.append(obj)
        library = out / "quaternion.so"
        subprocess.run([*shlex.split(os.environ.get("CC", "cc")), "-shared", "-Wl,-z,defs",
                        *objects, "-lm", "-o", library], check=True)
        return records, backends, library.read_bytes()


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(raw):
    return sha256(raw).hexdigest()


def sign(key, descriptor):
    payload = encode(descriptor)
    return dict(key_id="local", payload=b64encode(payload).decode(),
                signature=b64encode(key.sign(payload)).decode())


def documents(build_result, url, key):
    """Only serve the v1 documents needed to resolve the quaternion kernel."""
    api = Path(os.environ.get("OPENTANUKI_API", ROOT.parent / "api")).resolve()
    if not (api/"generator/leaders.py").is_file():
        raise RuntimeError("Set OPENTANUKI_API to a checkout of opentanuki/api with v1 leaderboards")
    sys.path.insert(0, str(api))
    try:
        from generator.leaders import project
        from generator.native import measurements, check_profile
    finally:
        sys.path.pop(0)
    records, backends, raw, typed = build_result
    r = records[0]
    slug, mid = r["family"], r["map"]
    sha = digest(raw)
    binary_path = f"binaries/{sha}.so"
    system = dict(os="linux", architecture=platform.machine(), abi_version=r["abi_version"])
    artifact = dict(**system, sha256=sha, layouts=[r["layout"]], data_types=sorted(r["symbols"]))
    implementations, exports = [], []
    for r in records:
        ids = dict(algorithm=r["algorithm"], circuit=r["circuit"])
        variants = []
        for backend in sorted(r["variants"]):
            v = r["variants"][backend]
            variants.append(dict(id=v["kernel"], backend=backend, architecture=v["architecture"],
                                 requires=v["requires"], fused_multiply_add=v["fused_multiply_add"],
                                 artifacts=[artifact] if backend in backends else []))
            if backend not in backends:
                continue
            for dtype, symbol in r["symbols"].items():
                exports.append(dict(**ids, implementation=r["id"], map=mid, kernel=v["kernel"],
                                    dtype=dtype, layout=r["layout"], requires=v["requires"], symbol=symbol))
        impl = dict(**ids, id=r["id"], slug=slug+"-"+r["slug"], circuit_revision=1, parameters={},
                    instance=mid, basis=r["basis"], input_dimensions=r["input_dimensions"],
                    output_dimension=r["output_dimension"], domain=None, batched=r["batched"],
                    layouts=[r["layout"], "planar"], data_types=sorted(r["symbols"]), conditions={"assumptions": []},
                    default=r.get("default", False), kernels=variants)
        implementations.append(impl)
    desc = dict(**system, sha256=sha, size_bytes=len(raw), format="so", source_revision=REVISION,
                url=url + "/" + binary_path, exports=exports)
    # Keep the new library separate. Existing NumPy floating-point clients
    # neither download GMP-backed code nor acquire a dependency on it.
    typed_sha = digest(typed)
    typed_path = f"binaries/{typed_sha}.so"
    typed_exports = []
    impls = {mid: implementations}
    slugs = {slug: mid}
    for family, impl, export in coefficients.candidates(typed_sha, system):
        impls.setdefault(export["map"], []).append(impl)
        slugs[family] = export["map"]
        typed_exports.append(export)
    typed_desc = dict(**system, sha256=typed_sha, size_bytes=len(typed), format="so",
                      source_revision=REVISION, url=url + "/" + typed_path, exports=typed_exports)
    complex_export = next(e for e in typed_exports if e["dtype"] == "complex128")
    complex_record = dict(records[1], id=complex_export["implementation"],
                          symbols={"complex128": complex_export["symbol"]},
                          variants={"scalar": {"kernel": complex_export["kernel"]}})
    rows = benchmark(records, backends, sha, raw)
    rows += benchmark([complex_record], ["scalar"], typed_sha, typed, complex_only=True)
    for row in rows:
        check_profile(row, system)
        measurements(row)
    names = {key: dict(collection="maps", name=name.replace("-", " ").capitalize())
             for name, key in slugs.items()}
    files = {
        "index.json": {"collections": {"maps": "index/maps.json"}},
        "index/maps.json": dict(collection="maps", ids=names, slugs=slugs, aliases={}),
        f"artifacts/{sha}.json": sign(key, desc),
        f"artifacts/{typed_sha}.json": sign(key, typed_desc),
    }
    for map_id, choices in impls.items():
        candidates = dict(map=map_id, revision=1, implementations=choices)
        data = rows if map_id == mid else []
        performance = dict(map=map_id, revision=1, measurements=data)
        token = digest(rfc8785.dumps([candidates, performance]))
        candidates["selection_id"] = performance["selection_id"] = token
        path = f"maps/{map_id}/"
        files[path+"kernels.json"] = candidates
        files[path+"performance.json"] = performance
        files[path+"leaders.json"] = project(candidates, data)
    uid = uuid.uuid4().hex
    snapshot = gzip.compress(encode(dict(update=uid, files={p: d for p, d in files.items()
                                                            if not p.endswith("/leaders.json")})), mtime=0)
    snap_path = f"snapshots/{uid}/catalogue.json.gz"
    files["manifest.json"] = dict(api_version="1.0.0", update=uid, previous_update=None,
        generated_at=datetime.now(timezone.utc).isoformat(), api_revision="local-fixture",
        database_revision=DATABASE, kernels_revision=REVISION, proof_graphs_revision="unused",
        publication_policy="lean-verified", statistics={"maps": {"current": len(impls), "retired": 0}},
        native_index=digest(encode([desc, typed_desc])), attestations_revision=digest(encode([])),
        signing_keys=["local"], revocations=dict(keys=[], artifacts=[]),
        trust_revision=digest(key.public_key().public_bytes_raw()),
        snapshot=dict(url=snap_path, sha256=digest(snapshot), size_bytes=len(snapshot)))
    return {**{p: encode(d) for p, d in files.items()}, binary_path: raw, typed_path: typed, snap_path: snapshot}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        if self.server.verbose:
            super().log_message(fmt, *args)

    def do_GET(self):
        self.server.requests.append(self.path)
        body = self.server.files.get(self.path[4:]) if self.path.startswith("/v1/") else None
        if body is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json" if self.path.endswith(".json") else "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def site(built, port=0):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    key = Ed25519PrivateKey.generate()
    server.url = f"http://127.0.0.1:{server.server_port}/v1"
    server.requests = []
    server.verbose = False
    try:
        server.files = documents(built, server.url, key)
    except BaseException:
        server.server_close()
        raise
    server.config = dict(url=server.url, public_key=b64encode(key.public_key().public_bytes_raw()).decode())
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--config", type=Path, default=ROOT/".local/client.json")
    args = parser.parse_args()
    with site(build(), args.port) as server:
        server.verbose = True
        args.config.parent.mkdir(parents=True, exist_ok=True)
        args.config.write_bytes(encode(server.config))
        print("Serving", server.url, flush=True)
        print("Client configuration:", args.config.absolute(), flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
