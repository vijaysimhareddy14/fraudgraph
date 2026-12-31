"""Replay a transaction stream through the engine in true time order.

Fraud reports are scheduled at ts + label_delay and delivered to the engine
only when the stream clock passes that time, exactly as a live system would
receive them from chargebacks or customer complaints.
"""
from __future__ import annotations

import heapq
import time

import numpy as np
import pandas as pd

from .engine import ALL_FEATURES, FeatureEngine
from .events import Transaction


def replay(txns: list[Transaction], engine: FeatureEngine | None = None,
           measure_latency: bool = False) -> tuple[pd.DataFrame, FeatureEngine, np.ndarray]:
    engine = engine or FeatureEngine()
    pending: list[tuple[float, str]] = []  # (arrival_ts, account)
    rows, latencies = [], []
    for t in sorted(txns, key=lambda x: x.ts):
        while pending and pending[0][0] <= t.ts:
            engine.add_label(heapq.heappop(pending)[1])
        if measure_latency:
            start = time.perf_counter()
            feats = engine.process(t)
            latencies.append(time.perf_counter() - start)
        else:
            feats = engine.process(t)
        rows.append({"txn_id": t.txn_id, "ts": t.ts, "amount": t.amount, "is_fraud": t.is_fraud, **feats})
        if t.is_fraud:
            heapq.heappush(pending, (t.ts + t.label_delay, t.sender))
    df = pd.DataFrame(rows, columns=["txn_id", "ts", "amount", "is_fraud", *ALL_FEATURES])
    return df, engine, np.array(latencies)
