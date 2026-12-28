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
            kernels = [ot.algorithm.get(map="quaternion-multiplication", client=client,
                                        strategy=strategy, dtype=dtype, batch_size=BATCH)
                       for dtype in (np.float64, np.float32)
                       for strategy in ("fastest", "most-accurate")]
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
        for mul in kernels:
            x, y, ref = inputs(mul.dtype.type)
            out = np.empty_like(x)
            mul(x, y, out=out)
            pick = mul.selection
            diff = out - ref
            errors = np.sqrt((diff*diff).sum(axis=1) / (ref*ref).sum(axis=1))
            if errors.max() > 64*np.finfo(mul.dtype).eps:
                raise RuntimeError("Incorrect product")
            if pick.strategy == "most-accurate" and float(errors.max()) != pick.score:
                raise RuntimeError("Observed maximum did not reproduce")
            print(mul.dtype.name, pick.strategy, mul.implementation, pick.kernel, pick.backend,
                  pick.metric, pick.score)


if __name__ == "__main__":
    main()
