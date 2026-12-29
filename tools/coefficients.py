"""Build scalar v1 exports from C000010 and the pinned fastCD field core."""
from hashlib import sha256
import os
from pathlib import Path
import re
import shlex
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
FASTCD = Path(os.environ.get("OPENTANUKI_FASTCD", ROOT.parent/"fastcd"))
FASTCD_REVISION = "af730aa9b843d77eab3dccd8732a4200eefa56ea"
KINDS = {"int64": "integer", "rational64": "rational", "complex128": "complex",
         "gf32": "gf", "mod32": "mod", "ring32": "ring", "group32": "group", "loop32": "loop"}


def entries():
    for kind, op in KINDS.items():
        table = op in ("group", "loop")
        width = 1 if table else 4
        slug = (op if table else "quaternion") + "-multiplication"
        yield dict(kind=kind, op=op, width=width, slug=slug, map="local-"+slug if table else "M000001",
                   algorithm=f"local-{op}-product" if table else "A000009",
                   circuit=f"local-{op}-table" if table else "C000010",
                   implementation="local-impl-"+kind, kernel="local-scalar-"+kind,
                   symbol="ot_coeff_v1_"+kind, rows="product" if table else op)


def exports():
    return "\n".join('''OT_API const ot_coeff_v1 {symbol} = {{
    .magic=OT_COEFF_MAGIC, .dtype="{kind}", .algorithm="{algorithm}",
    .info={{.id="{implementation}", .map="{slug}", .circuit="{circuit}",
           .arity=2, .input_dimensions=(const size_t[]){{{width},{width}}},
           .output_dimension={width}, .kernels={{[OT_SCALAR]="{kernel}"}}}},
    .create={op}_init, .destroy=free, .evaluate={rows}_rows
}};'''.format(**e) for e in entries())


def gates(source):
    """Lower each pinned binary assignment to an operation on typed slots."""
    slots = {f"{v}[{i}]": f"{v}[{i}]" for i in range(4) for v in ("x", "y")}
    output = []
    for line in source.splitlines():
        if "=" not in line:
            continue
        m = re.fullmatch(r"\s*(?:const V )?(\w+(?:\[\d\])?) = (\S+) ([-+*]) (\S+);", line)
        if not m:
            raise ValueError(f"Unsupported circuit assignment {line}")
        name, a, op, b = m.groups()
        dst = name if name.startswith("out[") else f"v[{len(output)}]"
        operation = {"+": "ADD", "-": "SUB", "*": "MUL"}[op]
        output.append(f"{operation}({dst}, {slots[a]}, {slots[b]});")
        slots[name] = dst
    if len(output) != 28 or not all(f"out[{j}]" in slots for j in range(4)):
        raise ValueError("Expected the complete direct quaternion circuit")
    return "\n".join(output)+"\n", len(output)


def build(root):
    family = root/"kernels/quaternion-multiplication"
    code, count = gates((family/"direct/circuit.inc").read_text())
    with TemporaryDirectory() as folder:
        out = Path(folder)
        for line in (ROOT/"tools/fastcd.sha256").read_text().splitlines():
            expected, name = line.split("  ", 1)
            data = (FASTCD/name).read_bytes()
            if sha256(data).hexdigest() != expected:
                raise ValueError(f"Expected {name} from fastCD {FASTCD_REVISION}")
            (out/name).parent.mkdir(parents=True, exist_ok=True)
            (out/name).write_bytes(data)
        (out/"gates.inc").write_text(code)
        (out/"exports.inc").write_text(exports())
        cc = shlex.split(os.environ.get("CC", "cc"))
        subprocess.run([*cc, "-std=c17", "-O3", "-fPIC", "-fvisibility=hidden", "-DOT_BUILD",
                        "-fno-fast-math", "-ffp-contract=off", "-fno-strict-aliasing",
                        "-Wall", "-Wextra", "-shared", "-Wl,-z,defs", f"-DOT_GATE_COUNT={count}",
                        "-I"+str(ROOT/"include"), "-I"+str(family), "-I.", "-Iinclude",
                        ROOT/"src/coefficients.c", "src/finite/field.c", "-lgmp", "-lm",
                        "-o", "coefficients.so"], cwd=out, check=True)
        return (out/"coefficients.so").read_bytes()


def candidates(sha, system):
    """Use local IDs so official float-only kernel records stay unchanged."""
    for e in entries():
        dt, w = e["kind"], e["width"]
        artifact = dict(**system, sha256=sha, data_types=[dt], layouts=["row-major"])
        k = dict(id=e["kernel"], backend="scalar", architecture="generic", requires=[],
                 fused_multiply_add=False, artifacts=[artifact])
        impl = dict(id=e["implementation"], slug=e["slug"]+"-"+dt, circuit_revision=1,
                    parameters={}, instance=e["map"], basis=["1", "i", "j", "k"] if w == 4 else None,
                    input_dimensions=[w,w], output_dimension=w, domain=None, batched=True,
                    layouts=["row-major"], data_types=[dt], conditions={"assumptions": []},
                    default=True, kernels=[k], algorithm=e["algorithm"], circuit=e["circuit"])
        export = {key: e[key] for key in ("algorithm", "implementation", "map", "circuit", "kernel", "symbol")}
        export.update(dtype=dt, layout="row-major", requires=[])
        yield e["slug"], impl, export
