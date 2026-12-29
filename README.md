# Open TANUKI for Python

This v1 development build selects a measured quaternion multiplication
kernel through a local API and runs it directly on NumPy arrays. The wheel
contains the C extension. The signed library containing the arithmetic is
downloaded separately.

## Select a kernel

Start the local server as described below. From the package repository run

```python
import numpy as np
import opentanuki as ot

client = ot.Client(".local/client.json")
options = dict(map="quaternion-multiplication", client=client, batch_size=4096)
multiply = ot.algorithm.get(**options)
fast = ot.algorithm.get(strategy="fastest", **options)

rng = np.random.default_rng(44)
x, y = rng.standard_normal((2, 4096, 4))
z = multiply(x, y)
out = np.empty_like(x)
fast(x, y, out=out)
print(multiply.selection)       # Measured accuracy winner
print(multiply.kernel_for(4096))  # Kernel chosen for 4,096 products
```

Set `OPENTANUKI_CONFIG` to the configuration path to omit `client=`.
The ID `M000001` and the slug `quaternion-multiplication` both work.

| Strategy | Selection rule |
|---|---|
| `default` or omitted | Select the most accurate implementation and let C choose a backend for each batch |
| `most-accurate` or `most_accurate` | Pin the exact kernel with the lowest maximum observed error |
| `fastest` | Pin the exact kernel with the lowest median nanoseconds per product on the matching dedicated run |

The default error metric is `relative-l2` with normalization `l2`. For each
quaternion this divides the Euclidean length of the error by the length of
the reference product. A measured maximum applies only to the test inputs.
The API breaks ties by kernel ID, artifact digest and benchmark ID in order.

For ranked selection, `batch_size` specifies the measured workload. Omit it
when only one profile matches. Supply `profile_id` to distinguish multiple
protocols or workloads. A missing or ambiguous match raises `LookupError`.
The default keeps the accuracy winner's implementation and signed library.
The native dispatcher considers the CPU, precision and actual batch size
on each call. For example, one product can use scalar code and a larger
batch can use AVX-512. The score in `multiply.selection` describes the
measured kernel and workload. Use `multiply.kernel_for(n)` to see the
kernel chosen for n products. A vector kernel can use scalar code for
its final partial vector.

Pass `backend="scalar"` to use that backend of the winning implementation.
An explicit kernel ID such as `kernel="K000031"` bypasses ranking entirely.
Use a fresh binding to pick up a leaderboard update. A profile from the
website without a signed artifact cannot authorize kernel execution.

## Choose the coefficient dtype

Use the same dtype for the binding, both input arrays and any preallocated
output. Each quaternion still occupies four array entries in the order
`1, i, j, k`. All hot loops run inside the downloaded C library.

| Coefficients | Pass as `dtype=` | One example coefficient |
|---|---|---|
| Real | `np.float64` (default), `np.float32` | `0.25` |
| Complex | `np.complex128` | `1+2j` |
| Integer | `np.int64` | `-3` |
| Rational | `ot.rational` | `(3, 5)` |
| Prime field | `ot.GF(7)` | `6` |
| Extension field | `ot.GF(3, [1, 0, 1])` | `(2, 1)` |
| Integers modulo n | `ot.Zmod(12)` | `11` |
| Polynomial quotient | `ot.Zmod(8, [0, 0, 1])` | `(5, 7)` |
| Finite commutative ring | `ot.ring(add, mul)` | Index into both tables |

For example, multiply quaternions over the nine-element field. The list
`[1, 0, 1]` describes the polynomial 1 + t². Its coefficients are in
ascending order. The pair `(2, 1)` represents 2 + t.

```python
F = ot.GF(3, [1, 0, 1])
multiply = ot.algorithm.get(map="quaternion-multiplication", dtype=F, client=client)
x = np.array([(2, 1), (0, 0), (0, 0), (0, 0)], dtype=F)
print(multiply(x, x).tolist())  # [(0, 1), (0, 0), (0, 0), (0, 0)]
```

The fastCD scalar core checks the prime and polynomial at binding time
and performs field arithmetic, including characteristic two. Primes range
from 2 through 2³¹−1. `Zmod` accepts any modulus from 2 through 2³²−1
and permits reducible polynomials. Both use one native uint32 per residue.
Supply canonical residues from 0 through modulus minus one. Extension
degrees 2 through 12 use aligned fields `c0`, `c1`, … in ascending order.
The polynomial must be monic, meaning its highest coefficient is 1.

```python
multiply = ot.algorithm.get(map="M000001", dtype=ot.rational, client=client)
x = np.array([(1, 2), (1, 3), (0, 1), (0, 1)], dtype=ot.rational)
print(multiply(x, x).tolist())  # [(5, 36), (1, 3), (0, 1), (0, 1)]
```

Rational fields `num` and `den` are signed int64. Initialize every
denominator, including for zero. Zero denominators raise `ZeroDivisionError`.
GMP handles intermediate fractions, and outputs are reduced with positive
denominators. Integer arithmetic uses checked wide intermediates with a
GMP fallback. A final value outside the storage range raises `OverflowError`.
If a call raises, discard the contents of any supplied `out` array.

The field, quotient and table constructors store their parameters in
NumPy dtype metadata. NumPy's own dtype equality can ignore these tags.
The binding checks them on inputs and outputs. Reuse the original dtype
when constructing arrays and after serialization. Ordinary NumPy operators
on the storage words do not implement these rings.

The complex kernel uses the measured leaderboard. Exact arithmetic uses
the sole compatible exact implementation with `selection=None`. An
unmeasured `fastest` request raises `LookupError`. The new kernels use
scalar C. Existing real kernels retain automatic SIMD dispatch.

## Finite groups, loops and rings

Use an n by n multiplication table of indices from 0 through n−1. Row i,
column j gives the index of the product in that order. Index 0 denotes
the identity for groups and loops. A loop has an identity and each row
and column is a permutation. A group additionally requires associativity.
These products operate elementwise on matching arrays of any shape.

```python
G = ot.group([[0, 1], [1, 0]])
product = ot.algorithm.get(map="group-multiplication", dtype=G, client=client)
x = np.array([1, 1, 0], dtype=G)
print(product(x, x))  # [0 0 0]
```

Use `ot.loop(table)` with `map="loop-multiplication"`. Groups and loops
alone lack the addition needed for quaternion coefficients. For a finite
commutative ring, `ot.ring(add, mul)` takes both tables with additive
identity at index 0. Table data are copied into an immutable context and
the laws are checked in C at binding time. This takes quadratic space and
up to cubic time in the number of elements. Prefer `GF` or `Zmod` when
their compact representations apply.

## Run the local example

Use Linux, a C17 compiler, CPython 3.10+ with development headers, a CPU
model in /proc/cpuinfo and a NumPy long double with at least 64 bits of
significand. Tests ran on CPython 3.12 on x86-64. The development server
uses sibling checkouts of [the API](https://github.com/opentanuki/api)
and [the kernels](https://github.com/opentanuki/kernels), plus a pinned
[fastCD](https://github.com/TANUKI-CD/fastCD) checkout. Building the
coefficient library needs GCC or Clang with 128-bit integers and GMP
development headers (libgmp-dev on Debian). The client needs the GMP
runtime for that library and has no checkout dependencies.

From the Python repository, use existing checkouts via `OPENTANUKI_API`,
`OPENTANUKI_KERNELS` and `OPENTANUKI_FASTCD`, or prepare fresh siblings with these commands.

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

The demo benchmarks both implementations, uses the v1 API generator to
publish native leaders, downloads the real and coefficient libraries
into an empty cache, stops the server and checks all domains offline. Each measurement uses a
fixed sample of 4,096 quaternion pairs. Timings include the call through
the extension into a preallocated output and use 31 trials after warmup.
The dedicated local run measures this machine only. Run-to-run timing
variation can change the winner. The local benchmark IDs are temporary.

For interactive use, leave the following running in a separate terminal
with the same environment.

```bash
python -m tools.local_site
```

The server writes its URL and temporary public key to `.local/client.json`.
Only use a configuration generated by a trusted local build. Restarting
the server requires a new Client. Every ranked binding refreshes the map's
`leaders.json` even when the manifest is unchanged. The client checks the
candidate revision and selection digest, then verifies the exact winning
export. It skips the measurements file and catalogue snapshot. Repeated
calls on the prepared kernel use no network or disk.

## Array contract

Each last axis holds the coefficients of one quaternion in the basis
`[1, i, j, k]`, real coefficient first. Inputs must have the same shape
`(..., 4)` and native-endian, aligned, C-contiguous storage. The default
is float64. Select `dtype=np.float32` for float32. There is no implicit
cast, broadcasting or layout conversion. A writable, disjoint `out=`
array of the same dtype and shape avoids allocating the output. Inputs
may overlap each other. Keep buffers stable during a call. The compiled
extension releases the interpreter lock for batches of 256 or more products.

## Scope and provenance

The local server serves quaternion multiplication (M000001) plus two
local table products. The build checks the 24 upstream files listed
in tools/fixture.sha256 before compiling I000007 (C000007, eleven products)
and I000010 (C000010, direct). It includes a copy of the matching ABI 3
header. For the second library the server compiles the direct circuit
over each supported domain and links the field core listed in
tools/fastcd.sha256. Its MIT notice is in tools/LICENSE.fastCD. The
signed v1 exports use local IDs, separate from the catalogue's official
real kernels. The optional check reads 17 database records and compares
the official candidates and measured winners with the v1 generator.
It also validates the new local documents and export inventory.

```bash
python -m tools.check_v1 /path/to/api /path/to/database
```

This client accepts only the configured IPv4 loopback server. Published
releases will need separate production trust and HTTPS configuration.
A binding checks the Ed25519 signature, signed export, file size, SHA-256,
platform, ABI, implementation dimensions and backend availability. The cache
uses a private directory (mode 0700) and atomic replacement. Revocations
observed during refresh persist across bindings with the same key and cache.
Already loaded callables stay pinned until discarded. Use trusted native
code only. The shared library executes in the Python process.
