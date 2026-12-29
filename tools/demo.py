"""Select measured leaders via local HTTP, then execute them with the server offline."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

import numpy as np
import opentanuki as ot
from .local_site import build, encode, site
from .measure import BATCH, inputs


def main():
    with TemporaryDirectory() as folder, site(build()) as server:
        config = Path(folder)/"client.json"
        config.write_bytes(encode(server.config))
        client = ot.Client(config, cache_dir=Path(folder)/"cache")
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            kernels = []
            for dtype in (np.float64, np.float32, np.complex128):
                options = dict(map="quaternion-multiplication", client=client, dtype=dtype, batch_size=BATCH)
                kernels.append(("default", ot.algorithm.get(**options)))
                for strategy in ("fastest", "most-accurate"):
                    kernels.append((strategy, ot.algorithm.get(strategy=strategy, **options)))
            two = [[0, 1], [1, 0]]
            domains = [
                ("integers", np.int64, 0, 1), ("rational", ot.rational, (0, 1), (1, 1)),
                ("GF(7)", ot.GF(7), 0, 1), ("GF(9)", ot.GF(3, [1, 0, 1]), (0, 0), (1, 0)),
                ("Z/8Z", ot.Zmod(8), 0, 1),
                ("quotient", ot.Zmod(8, [0, 0, 1]), (0, 0), (1, 0)),
                ("table ring", ot.ring(two, [[0, 0], [0, 1]]), 0, 1),
            ]
            exact = [(name, ot.algorithm.get(map="M000001", client=client, dtype=dt), zero, one)
                     for name, dt, zero, one in domains]
            tables = [ot.algorithm.get(map=name+"-multiplication", client=client, dtype=make(two))
                      for name, make in (("group", ot.group), ("loop", ot.loop))]
            requests = server.requests
            print("Local v1 API", server.url)
            print("Leaderboard reads", sum(p.endswith("/leaders.json") for p in requests))
            print("Library downloads", sum(p.endswith(".so") for p in requests))
            if sum(p.endswith(".so") for p in requests) != 2:
                raise RuntimeError("Expected one download per library")
            if any("performance.json" in p or "snapshot" in p for p in requests):
                raise RuntimeError("Unexpected bulk download")
        finally:
            server.shutdown()
            worker.join()
        print("Server stopped. Executing", BATCH, "products per kernel")
        for strategy, mul in kernels:
            x, y, ref = inputs(mul.dtype.type)
            out = np.empty_like(x)
            mul(x, y, out=out)
            pick = mul.selection
            diff = out - ref
            errors = np.sqrt((abs(diff)**2).sum(axis=1) / (abs(ref)**2).sum(axis=1))
            if not np.isfinite(errors).all() or errors.max() > 64*np.finfo(mul.dtype).eps:
                raise RuntimeError("Incorrect product")
            if pick.strategy == "most-accurate" and float(errors.max()) != pick.score:
                raise RuntimeError("Observed maximum did not reproduce")
            np.testing.assert_array_equal(mul(x[0], y[0]), out[0])
            print(mul.dtype.name, strategy, mul.implementation, "measured", pick.kernel,
                  "single", mul.kernel_for(1), "batch", mul.kernel_for(BATCH), pick.metric, pick.score)

        for name, mul, zero, one in exact:
            i = np.array([zero, one, zero, zero], dtype=mul.dtype)
            j = np.array([zero, zero, one, zero], dtype=mul.dtype)
            k = np.array([zero, zero, zero, one], dtype=mul.dtype)
            np.testing.assert_array_equal(mul(np.tile(i, (BATCH, 1)), np.tile(j, (BATCH, 1))),
                                          np.tile(k, (BATCH, 1)))
            print(name, "verified", mul.kernel_for(BATCH))
        for mul in tables:
            x = np.ones(BATCH, dtype=mul.dtype)
            np.testing.assert_array_equal(mul(x, x), np.zeros_like(x))
            print(mul.map, "verified", mul.kernel_for(BATCH))


if __name__ == "__main__":
    main()
