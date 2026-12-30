![Open TANUKI](https://opentanuki.com/assets/opentanuki.png)

# Open TANUKI - v1.0.0

Open TANUKI is an open database for algebraic complexity theory and arithmetic
algorithms, written for researchers who study what it costs to compute algebraic
maps and for engineers who need fast and accurate arithmetic in their own code.
For each structure it covers, such as an algebra, a group, or a loop, Open
TANUKI collects the maps that the structure carries, what is proved about the
cost of computing them, and the algorithms, circuits, and native kernels that
compute them. Every result on the [website](https://opentanuki.com/) has a proof
checked in [Lean](https://lean-lang.org/), and the circuits come with generated
Lean proofs that they compute their maps.

This repository holds `opentanuki`, the Python package of Open TANUKI. It looks
up a map in the [Open TANUKI API](https://github.com/opentanuki/api), chooses
one of the map's native kernels from signed measurements, and runs exactly that
kernel on NumPy arrays, so a single call gives you the most stable or the
fastest measured way to compute the map on your computer. The coefficients can
be real or complex floating-point numbers, exact integers or rationals, or
elements of finite fields and finite rings, and finite groups, loops, and rings
given by their multiplication tables work the same way.

The package runs no native code that it has not verified. Every library it
downloads must carry a valid Ed25519 signature from a key that ships with the
package, and the package also checks the library's digest, platform, and
interface before it loads anything.

The canonical source repository is
[github.com/opentanuki/opentanuki](https://github.com/opentanuki/opentanuki).

## The Open TANUKI repositories

Open TANUKI is developed in ten repositories. This README, the
[database](https://github.com/opentanuki/database), and the
[API](https://github.com/opentanuki/api) carry the full documentation, and the
README of every other repository introduces it and points back to these three.

| Repository | What it holds |
|---|---|
| [opentanuki](https://github.com/opentanuki/opentanuki) | The Python package, which runs measured kernels on NumPy arrays |
| [database](https://github.com/opentanuki/database) | The records: structures, maps, results, algorithms, circuits, implementations, and their sources |
| [api](https://github.com/opentanuki/api) | The generator and the specification of the static API at `api.opentanuki.com` |
| [kernels](https://github.com/opentanuki/kernels) | Native C kernels for the maps, with their tests and measurements |
| [lean-proofs](https://github.com/opentanuki/lean-proofs) | The Lean proofs of results, circuits, and kernel accuracy |
| [opentanuki.com](https://github.com/opentanuki/opentanuki.com) | The website, built from the database |
| [proof-graph](https://github.com/opentanuki/proof-graph) | The tool that draws reviewable graphs of Lean proofs |
| [proof-graphs](https://github.com/opentanuki/proof-graphs) | The published proof graphs |
| [circuit-graph](https://github.com/opentanuki/circuit-graph) | The tool that draws the graph of a circuit |
| [circuit-graphs](https://github.com/opentanuki/circuit-graphs) | A place for published circuit graphs, empty for now |

## Installation

`opentanuki` requires CPython 3.10 or newer on Linux, NumPy 2, and
`cryptography` 42 or newer. To install it from PyPI with `pip`, run:

```sh
pip install opentanuki
```

The package can also be built from source from this repository. This also
requires a C17 compiler and the Python development headers. To build and install
it from the repository root, run:

```sh
python -m pip install .
```

The arithmetic itself runs in native libraries, which the package downloads when
you first bind a map and keeps in a private cache. The library for exact
coefficients needs the GMP runtime. The package reads the CPU model from
`/proc/cpuinfo` and needs a NumPy `longdouble` with at least 64 bits of
significand.

## Running a kernel

After importing `opentanuki`, you can bind a map with `ot.algorithm.get` and
call the result like a function. Here's an example with quaternion
multiplication, where the last axis of each array holds the four coefficients of
a quaternion in the order `1, i, j, k`:

```python
import numpy as np
import opentanuki as ot

multiply = ot.algorithm.get(map="quaternion-multiplication")

rng = np.random.default_rng(44)
x, y = rng.standard_normal((2, 4096, 4))
z = multiply(x, y)

print(multiply.kernel, multiply.backend)  # The one kernel every call runs
print(multiply.reason)                    # Why it was chosen
print(multiply.selection)                 # The measurement behind the choice
```

The map can be named by its slug, as here, or by its identifier `M000001`.
You can also start with an algorithm, a circuit, or a kernel. For example,
these calls narrow the choice to the eleven-product quaternion algorithm,
one circuit for it, and one scalar kernel of that circuit, respectively.

```python
method = ot.algorithm.get(algorithm="A000006")
program = ot.algorithm.get(circuit="C000007")
scalar = ot.algorithm.get(kernel="K000031")
```

Algorithms and circuits accept an identifier or a canonical slug. A kernel
takes its identifier. Each selector works alone, and when you combine them
the chosen kernel must match every selector. For instance,
`ot.algorithm.get(circuit="C000007", strategy="fastest")` ranks only kernels
of that circuit. An explicit kernel bypasses ranking. If the selectors
conflict or no eligible build exists, the call raises `LookupError`.
Catalogue entries can exist before a runnable implementation is available.

With no explicit kernel or strategy, the binding runs the kernel with the lowest maximum observed error
among those your computer can run, and `strategy="fastest"` runs the one with
the lowest median time measured on your CPU model:

```python
fast = ot.algorithm.get(map="quaternion-multiplication", strategy="fastest", batch_size=4096)
out = np.empty_like(x)
fast(x, y, out=out)
```

| Strategy | Selection rule |
|---|---|
| omitted, `most-stable` (alias `most-accurate`) | The kernel with the lowest maximum observed error among those this computer can run. Stability rankings hold on every CPU |
| `fastest` | The kernel with the lowest median nanoseconds per product on a dedicated run on this CPU model |

Both strategies compare the kernels of one map with each other. The default
error metric is `relative-l2` with normalization `l2`, which divides the
Euclidean length of each quaternion's error by the length of the reference
product, and a measured maximum applies only to the inputs that were tested.
`fastest` needs timings from your CPU model and raises `LookupError` on other
CPUs, while `batch_size` and `profile_id` choose among its measured profiles.
The API breaks ties by kernel ID, artifact digest, and benchmark ID in that
order.

A few more keywords narrow the choice. `backend="scalar"` restricts any strategy
to one instruction set, an explicit kernel such as `kernel="K000031"` bypasses
ranking, and `max_mean_error`, `max_observed_error`, and `max_proven_error` are
inclusive tolerances that need applicable evidence. A request that no kernel
meets raises `LookupError`, which lists each kernel's unmet requirement and the
strategies that have data.

A binding never substitutes another kernel, so `kernel_for(n)` returns `kernel`
for every `n`, although a vector kernel may finish a partial final vector with
scalar code. Take a fresh binding to pick up a leaderboard update.

## Choosing the coefficients

Pass the coefficient type as `dtype=` and use the same dtype for the binding,
both inputs, and any `out` array. Each quaternion still occupies four array
entries in the order `1, i, j, k`, and all the loops run inside the downloaded C
library.

| Coefficients | Pass as `dtype=` | One example coefficient |
|---|---|---|
| Real | `np.float64` (default), `np.float32` | `0.25` |
| Complex | `np.complex128` | `1+2j` |
| Integer | `np.int64` | `-3` |
| Rational | `ot.rational` | `(3, 5)` |
| Prime field | `ot.GF(7)` | `6` |
| Extension field | `ot.GF(3, "x^2 + 1")` | `(2, 1)` |
| Integers modulo n | `ot.Zmod(12)` | `11` |
| Polynomial quotient | `ot.Zmod(8, "x^2")` | `(5, 7)` |
| Finite commutative ring | `ot.ring(add, mul)` | Index into both tables |

For example, this multiplies quaternions over the field with nine elements,
Z/3[x]/(x^2 + 1), where the pair `(2, 1)` stands for 2 + x:

```python
F = ot.GF(3, "x^2 + 1")
multiply = ot.algorithm.get(map="quaternion-multiplication", dtype=F)
x = np.array([(2, 1), (0, 0), (0, 0), (0, 0)], dtype=F)
print(multiply(x, x).tolist())  # [(0, 1), (0, 0), (0, 0), (0, 0)]
```

The modulus can also be given as a mapping from exponents to coefficients, such
as `{2: 1, 0: 1}`, but not as a list, whose order would be ambiguous. Primes
range from 2 through 2^31 - 1, and the polynomial must be monic, meaning that
its highest coefficient is 1. `ot.Zmod` accepts any modulus from 2 through 2^32
- 1 and permits reducible polynomials. Both types store one native `uint32` per
residue, and you supply canonical residues from 0 through the modulus minus one.
Extensions of degree 2 through 12 store their coefficients in the aligned fields
`c0`, `c1`, ... in ascending order. The scalar core of
[fastCD](https://github.com/TANUKI-CD/fastCD) checks the prime and the
polynomial when you bind and performs the field arithmetic, including
characteristic two.

Rational coefficients are exact:

```python
multiply = ot.algorithm.get(map="M000001", dtype=ot.rational)
x = np.array([(1, 2), (1, 3), (0, 1), (0, 1)], dtype=ot.rational)
print(multiply(x, x).tolist())  # [(5, 36), (1, 3), (0, 1), (0, 1)]
```

A rational stores its numerator `num` and denominator `den` as signed int64
values. Initialize every denominator, including those of zeros, since a zero
denominator raises `ZeroDivisionError`. GMP handles the intermediate fractions,
and outputs are reduced with positive denominators. Integer arithmetic uses
checked wide intermediates with a GMP fallback, and a final value outside the
storage range raises `OverflowError`. If a call raises, discard the contents of
any `out` array you supplied.

The field, quotient, and table types keep their parameters in NumPy dtype
metadata, which NumPy's own dtype equality can ignore, so reuse the original
dtype whenever you construct arrays or deserialize them. The binding checks the
metadata on its inputs and outputs. Ordinary NumPy operators on the storage
words do not implement these rings.

Complex coefficients use the measured leaderboard like real ones. Exact
coefficients have a single compatible implementation in scalar C, which the
binding uses with `selection` set to `None`, so a `fastest` request for them
raises `LookupError`.

## Finite groups, loops, and rings

A finite group or loop enters as its multiplication table, an n by n array of
indices from 0 through n - 1 whose entry in row i and column j is the index of
the product of i and j. Index 0 is the identity. In a loop every row and column
is a permutation, and a group must also be associative. The products act
elementwise on matching arrays of any shape:

```python
G = ot.group([[0, 1], [1, 0]])
product = ot.algorithm.get(map="group-multiplication", dtype=G)
x = np.array([1, 1, 0], dtype=G)
print(product(x, x))  # [0 0 0]
```

`ot.loop(table)` works the same way with `map="loop-multiplication"`. Groups and
loops alone lack the addition that quaternion coefficients need, so a finite
commutative ring takes both of its tables in `ot.ring(add, mul)`, with the
additive identity at index 0. The package copies the tables into an immutable
context and checks the laws in C when you bind, which takes quadratic space and
up to cubic time in the number of elements, so prefer `ot.GF` or `ot.Zmod` when
their compact representations apply.

## Arrays

Inputs must be base `numpy.ndarray` objects of the same shape `(..., 4)` with
native-endian, aligned, C-contiguous storage. The binding performs no implicit
cast, broadcasting, or layout conversion, and it rejects subclasses such as
masked arrays. A writable `out=` array of the same dtype and shape that overlaps
neither input saves allocating the output, while the two inputs may overlap each
other. Keep the buffers stable during a call, since the extension releases the
interpreter lock for batches of 256 or more products.

## Trust and offline use

The package trusts only the public keys that ship with it. The default
`ot.Client()` reads `https://api.opentanuki.com/v1` over HTTPS from approved
hosts and verifies the Ed25519 signatures on the manifest, the leaderboards, and
each artifact descriptor, together with their rollback counters and expiry
times. Before a binding loads a library, it checks the signed export, the file
size, the SHA-256 digest, the platform, the C library, the ABI, the
implementation's dimensions, the fused multiply-add flag, and the availability
of the backend. A profile from the website without a signed artifact can never
authorize a kernel.

Each ranked binding refreshes the map's signed leaderboard even when the
manifest is unchanged. It then verifies the exact export it chose, and repeated
calls on the prepared kernel use neither the network nor the disk. Without a
network, `ot.algorithm.get` raises an `ot.OfflineError` that names the last
verified update, while bindings already loaded stay pinned until you discard
them.

The cache lives in a private directory (mode 0700) and is replaced atomically.
Revocations and rollback counters persist under `$XDG_STATE_HOME/opentanuki`, so
cleaning the cache cannot undo them. A native library runs inside the Python
process, so load native code only from sources you trust.

## Running the API locally

You can run the whole chain on your own machine: two quaternion kernels are
benchmarked, published by the API generator, and served over loopback to the
package. The local server needs Linux, CPython 3.10 or newer with development
headers, and GCC or Clang with 128-bit integers and the GMP development headers
(`libgmp-dev` on Debian). It uses sibling checkouts of [the
API](https://github.com/opentanuki/api), [the
kernels](https://github.com/opentanuki/kernels), and
[fastCD](https://github.com/TANUKI-CD/fastCD), which you can name with
`OPENTANUKI_API`, `OPENTANUKI_KERNELS`, and `OPENTANUKI_FASTCD` or prepare at
the pinned revisions with these commands:

```bash
git clone https://github.com/opentanuki/api.git ../api
git -C ../api checkout --detach d3e3884a8b0ca4fe8af90b2d95a5c5895a980713
git clone --filter=blob:none --no-checkout https://github.com/opentanuki/kernels.git ../kernels
git -C ../kernels sparse-checkout set include src tools schemas \
  kernels/quaternion-multiplication/11-products kernels/quaternion-multiplication/direct
git -C ../kernels checkout --detach 5d54d2d51e25cb630143ece1be1a08770215cc13
git clone --filter=blob:none --no-checkout https://github.com/TANUKI-CD/fastCD.git ../fastcd
git -C ../fastcd sparse-checkout set include/fastcd src/finite
git -C ../fastcd checkout --detach af730aa9b843d77eab3dccd8732a4200eefa56ea
python3 -m venv .venv
source .venv/bin/activate
export CC=cc
python -m pip install '.[demo]'
python -m tools.demo
python -m unittest -v
```

The demo benchmarks both implementations, publishes the native leaders with the
API generator, downloads the real and exact libraries into an empty cache, stops
the server, and checks every coefficient domain offline. Each measurement uses a
fixed sample of 4,096 quaternion pairs, and its timings include the call through
the extension into a preallocated output and use 31 trials after warmup. A local
run describes only your machine, run-to-run variation can change the winner, and
the local benchmark IDs are temporary.

For interactive use, leave the server running in a separate terminal with the
same environment:

```bash
python -m tools.local_site
```

The server writes its URL and a temporary public key to `.local/client.json`,
and only a loopback test client accepts such a key:

```python
import json

local = json.load(open(".local/client.json"))
client = ot.Client(local["url"], trusted_keys=local["trusted_keys"])
multiply = ot.algorithm.get(map="quaternion-multiplication", client=client)
```

Restarting the server requires a new client. The local server publishes
quaternion multiplication and two table products under local identifiers,
separate from the official kernels of Open TANUKI. Its build checks the 24
upstream files listed in `tools/fixture.sha256` before compiling the
implementations I000007 (circuit C000007, eleven products) and I000010 (circuit
C000010, direct), and for the exact library it compiles the direct circuit over
each coefficient domain and links the field core listed in
`tools/fastcd.sha256`. An optional check reads 17 records of the database,
compares the official candidates and measured winners with the API generator,
and validates the local documents and export inventory:

```bash
python -m tools.check_v1 /path/to/api /path/to/database
```

## Documentation

- [The API
  specification](https://github.com/opentanuki/api/blob/main/SPECIFICATION.md)
  and [building the
  API](https://github.com/opentanuki/api/blob/main/BUILDING.md)
- [Writing Open TANUKI
  records](https://github.com/opentanuki/database/blob/main/docs/catalogue.md)
  and [checking Open
  TANUKI](https://github.com/opentanuki/database/blob/main/docs/validation.md)
- [The kernel
  specification](https://github.com/opentanuki/kernels/blob/main/SPECIFICATION.md)
- [Writing proof
  graphs](https://github.com/opentanuki/proof-graph/blob/main/docs/graphs.md)
  and [checking proof
  graphs](https://github.com/opentanuki/proof-graph/blob/main/docs/checking.md)

## Licensing

The source is distributed under the [MIT license](https://github.com/opentanuki/opentanuki/blob/main/LICENSE).

## Attribution

Open TANUKI is created and maintained by Algebraity (Harrison Lemley). The field arithmetic of the exact library comes from [fastCD](https://github.com/TANUKI-CD/fastCD), whose MIT notice is in [`tools/LICENSE.fastCD`](https://github.com/opentanuki/opentanuki/blob/main/tools/LICENSE.fastCD).
