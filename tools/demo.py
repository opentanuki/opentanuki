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
            for dtype in (np.float64, np.float32):
                options = dict(map="quaternion-multiplication", client=client, dtype=dtype, batch_size=BATCH)
                kernels.append(("default", ot.algorithm.get(**options)))
                for strategy in ("fastest", "most-accurate"):
                    kernels.append((strategy, ot.algorithm.get(strategy=strategy, **options)))
            requests = server.requests
            print("Local v1 API", server.url)
            print("Leaderboard reads", sum(p.endswith("/leaders.json") for p in requests))
            print("Library downloads", sum(p.endswith(".so") for p in requests))
            if sum(p.endswith(".so") for p in requests) != 1:
                raise RuntimeError("Expected one library download")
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
            errors = np.sqrt((diff*diff).sum(axis=1) / (ref*ref).sum(axis=1))
            if not np.isfinite(errors).all() or errors.max() > 64*np.finfo(mul.dtype).eps:
                raise RuntimeError("Incorrect product")
            if pick.strategy == "most-accurate" and float(errors.max()) != pick.score:
                raise RuntimeError("Observed maximum did not reproduce")
            np.testing.assert_array_equal(mul(x[0], y[0]), out[0])
            print(mul.dtype.name, strategy, mul.implementation, "measured", pick.kernel,
                  "single", mul.kernel_for(1), "batch", mul.kernel_for(BATCH), pick.metric, pick.score)


if __name__ == "__main__":
    main()
