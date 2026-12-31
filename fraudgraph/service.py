"""Real-time scoring API.

    fraudgraph train --out artifacts/fraudgraph.joblib
    FRAUDGRAPH_MODEL=artifacts/fraudgraph.joblib uvicorn fraudgraph.service:app

POST /score   score a payment before it is authorised: approve / review / block + reasons
POST /label   report a confirmed fraud account (feeds the graph immediately)
GET  /health  model info and the evaluation it shipped with
"""
from __future__ import annotations

import os
import threading
import time
import uuid
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .events import Transaction
from .model import reasons
from .pipeline import Bundle, load

app = FastAPI(title="FraudGraph", version="0.1.0")
_lock = threading.Lock()  # the engine's state is shared; keep read-score-update atomic


class PaymentIn(BaseModel):
    sender: str = Field(min_length=1, max_length=64)
    receiver: str = Field(min_length=1, max_length=64)
    amount: float = Field(gt=0, le=1e7)
    device_id: str = Field(min_length=1, max_length=128)
    ip: str = Field(min_length=1, max_length=64)
    channel: str = Field("P2P", pattern="^(P2P|P2M)$")
    ts: float | None = Field(None, description="seconds on the stream clock; defaults to now")
    txn_id: str | None = None


class LabelIn(BaseModel):
    account: str = Field(min_length=1, max_length=64)


@lru_cache(maxsize=1)
def bundle() -> Bundle:
    path = os.environ.get("FRAUDGRAPH_MODEL", "artifacts/fraudgraph.joblib")
    if not os.path.exists(path):
        raise RuntimeError(f"model not found at {path}; run `fraudgraph train` first")
    return load(path)


_clock_offset: float | None = None


def _now() -> float:
    """Map wall-clock time onto the end of the training stream, so live
    traffic continues the history the engine was warmed with."""
    global _clock_offset
    if _clock_offset is None:
        last = max((a.recent[-1][0] for a in bundle().engine.accounts.values() if a.recent), default=0.0)
        _clock_offset = last - time.time()
    return time.time() + _clock_offset


@app.get("/health")
def health() -> dict:
    b = bundle()
    return {"status": "ok", "features": len(b.features), "review_threshold": round(b.review_threshold, 4),
            "block_threshold": round(b.block_threshold, 4), "evaluation": b.reports,
            "feature_latency_us": {k: round(v, 1) for k, v in b.latency_us.items()}}


@app.post("/score")
def score(p: PaymentIn) -> dict:
    b = bundle()
    start = time.perf_counter()
    with _lock:
        t = Transaction(txn_id=p.txn_id or uuid.uuid4().hex[:12], ts=p.ts if p.ts is not None else _now(),
                        sender=p.sender, receiver=p.receiver, amount=p.amount, device_id=p.device_id,
                        ip=p.ip, channel=p.channel)
        feats = b.engine.process(t)
    prob = float(b.model.predict_proba(pd.DataFrame([feats])[b.features])[0, 1])
    decision = "block" if prob >= b.block_threshold else "review" if prob >= b.review_threshold else "approve"
    return {"txn_id": t.txn_id, "risk_score": round(prob, 4), "decision": decision,
            "reasons": reasons(feats, b.baseline) if decision != "approve" else [],
            "latency_ms": round((time.perf_counter() - start) * 1000, 2)}


@app.post("/label")
def label(body: LabelIn) -> dict:
    b = bundle()
    with _lock:
        if body.account not in b.engine.accounts:
            raise HTTPException(404, f"unknown account {body.account}")
        b.engine.add_label(body.account)
    return {"account": body.account, "status": "marked as confirmed fraud"}
