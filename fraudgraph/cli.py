"""fraudgraph train | bench | serve"""
from __future__ import annotations

import argparse

from .generator import GeneratorConfig


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="fraudgraph", description="Real-time UPI fraud-ring detection")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="generate stream, replay, train, evaluate, save bundle")
    t.add_argument("--out", default="artifacts/fraudgraph.joblib")
    t.add_argument("--users", type=int, default=4000)
    t.add_argument("--days", type=int, default=60)
    t.add_argument("--train-days", type=float, default=40)
    t.add_argument("--seed", type=int, default=42)

    b = sub.add_parser("bench", help="end-to-end /score latency (features + model) over N requests")
    b.add_argument("--model", default="artifacts/fraudgraph.joblib")
    b.add_argument("-n", type=int, default=2000)

    s = sub.add_parser("serve", help="run the scoring API")
    s.add_argument("--model", default="artifacts/fraudgraph.joblib")
    s.add_argument("--port", type=int, default=8000)

    args = p.parse_args(argv)
    if args.cmd == "train":
        from .pipeline import save, train

        cfg = GeneratorConfig(n_users=args.users, days=args.days, seed=args.seed)
        path = save(train(cfg, args.train_days), args.out)
        print(f"\nsaved {path}")
    elif args.cmd == "bench":
        import os
        import time

        import numpy as np
        from fastapi.testclient import TestClient

        os.environ["FRAUDGRAPH_MODEL"] = args.model
        from .service import app

        c = TestClient(app)
        rng = np.random.default_rng(0)
        lat = []
        for i in range(args.n):
            body = {"sender": f"U{rng.integers(4000):05d}", "receiver": f"M{rng.integers(300):04d}",
                    "amount": float(np.exp(rng.normal(6.4, 0.9))), "device_id": f"Dbench{i % 500}",
                    "ip": f"100.64.0.{i % 150}", "channel": "P2M"}
            start = time.perf_counter()
            c.post("/score", json=body).raise_for_status()
            lat.append((time.perf_counter() - start) * 1000)
        lat = np.array(lat)
        print(f"{args.n} requests through the API: p50 {np.percentile(lat, 50):.2f} ms, "
              f"p95 {np.percentile(lat, 95):.2f} ms, p99 {np.percentile(lat, 99):.2f} ms")
    else:
        import os

        import uvicorn

        os.environ["FRAUDGRAPH_MODEL"] = args.model
        uvicorn.run("fraudgraph.service:app", host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
