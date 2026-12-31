import math

import numpy as np
import pandas as pd
import pytest

from fraudgraph.engine import ALL_FEATURES, TXN_FEATURES, FeatureEngine, UnionFind
from fraudgraph.events import Transaction
from fraudgraph.generator import GeneratorConfig, generate
from fraudgraph.model import evaluate, reasons, temporal_split, train_and_evaluate
from fraudgraph.replay import replay

DAY, HOUR = 86_400.0, 3600.0
SMALL = GeneratorConfig(n_users=1500, days=45, n_rings=20, takeovers=40, seed=2)


def tx(i, ts, sender, receiver="M1", amount=500.0, device=None, ip="1.1.1.1", fraud=0, delay=0.0, channel="P2M"):
    return Transaction(txn_id=f"t{i}", ts=ts, sender=sender, receiver=receiver, amount=amount,
                       device_id=device or f"D_{sender}", ip=ip, channel=channel, is_fraud=fraud, label_delay=delay)


@pytest.fixture(scope="module")
def stream():
    txns = generate(SMALL)
    df, engine, _ = replay(txns)
    return txns, df, engine


# --- generator ----------------------------------------------------------------------
def test_generator_is_deterministic_and_imbalanced():
    a, b = generate(SMALL), generate(SMALL)
    assert [t.txn_id for t in a[:500]] == [t.txn_id for t in b[:500]]
    rate = sum(t.is_fraud for t in a) / len(a)
    assert 0.005 < rate < 0.04
    assert all(x.ts <= y.ts for x, y in zip(a, a[1:]))
    assert any(math.isinf(t.label_delay) for t in a if t.is_fraud)  # some fraud is never reported


# --- point-in-time correctness ----------------------------------------------------------
def test_features_ignore_the_future(stream):
    txns, df, _ = stream
    k = len(txns) // 2
    prefix, _, _ = replay(txns[:k])
    pd.testing.assert_frame_equal(df.iloc[:k][ALL_FEATURES].reset_index(drop=True),
                                  prefix[ALL_FEATURES].reset_index(drop=True))


def test_fraud_label_only_visible_after_report_arrives():
    txns = [
        tx(1, 0.0, "F1", "MULE", fraud=1, delay=2 * DAY),
        tx(2, 1 * DAY, "F1", "MULE"),       # report not in yet
        tx(3, 3 * DAY, "F1", "MULE"),       # report arrived at day 2
        tx(4, 3 * DAY + 1, "X", "MULE"),    # receiver has now been paid by a known fraudster
    ]
    df, _, _ = replay(txns)
    assert df.loc[1, "sender_is_known_fraud"] == 0
    assert df.loc[2, "sender_is_known_fraud"] == 1
    assert df.loc[3, "receiver_known_fraud_senders"] == 1


def test_unreported_fraud_never_leaks():
    df, engine, _ = replay([tx(1, 0, "F1", fraud=1, delay=float("inf")), tx(2, 50 * DAY, "F1")])
    assert df.loc[1, "sender_is_known_fraud"] == 0 and "F1" not in engine.known_fraud


# --- feature arithmetic ----------------------------------------------------------------
def test_velocity_amount_and_device_features():
    e = FeatureEngine()
    for i, ts in enumerate([0, 600, 1200, 30 * HOUR]):
        f = e.process(tx(i, ts, "A", amount=100.0))
    assert f["velocity_24h"] == 0 and f["velocity_1h"] == 0          # previous three are > 24h old
    f = e.process(tx(9, 30 * HOUR + 60, "A", amount=100.0, device="NEW"))
    assert f["velocity_1h"] == 1 and f["new_device"] == 1.0 and f["sender_txn_count"] == 4
    e2 = FeatureEngine()
    for i, amt in enumerate([100, 110, 95, 105, 100]):
        e2.process(tx(i, i * HOUR, "B", amount=amt))
    assert e2.score_features(tx(99, 6 * HOUR, "B", amount=100_000))["amount_z"] > 5


def test_shared_device_builds_ring_and_propagates_fraud():
    e = FeatureEngine()
    for i, acct in enumerate(["R1", "R2", "R3"]):
        e.process(tx(i, i, acct, device="SHARED"))
    e.process(tx(10, 10, "LONER", device="OWN"))
    f = e.score_features(tx(11, 11, "R1", device="SHARED"))
    assert f["ring_size"] == 3 and f["device_accounts"] == 3
    e.add_label("R2")
    f = e.score_features(tx(12, 12, "R3", device="SHARED"))
    assert f["ring_known_fraud"] == 1 and f["device_known_fraud"] == 1
    assert e.score_features(tx(13, 13, "LONER", device="OWN"))["ring_known_fraud"] == 0


def test_kiosk_devices_stop_linking_after_cap():
    e = FeatureEngine()
    cap = FeatureEngine.MAX_LINK_DEVICE_ACCOUNTS
    for i in range(cap + 10):
        e.process(tx(i, i, f"P{i}", device="KIOSK"))
    assert e.rings.size[e.rings.find("P0")] == cap  # later users are not glued into one giant cluster


def test_union_find():
    uf = UnionFind()
    uf.union("a", "b"); uf.union("c", "d"); uf.fraud[uf.find("c")] += 1
    root = uf.union("b", "d")
    assert uf.size[root] == 4 and uf.fraud[root] == 1 and uf.find("a") == uf.find("c")


# --- evaluation -------------------------------------------------------------------------
def test_temporal_split_never_trains_on_the_future(stream):
    _, df, _ = stream
    train, test = temporal_split(df, train_days=30)
    assert train["ts"].max() < test["ts"].min()


def test_operating_point_respects_1pct_fpr():
    rng = np.random.default_rng(0)
    y = (rng.random(20_000) < 0.02).astype(int)
    score = rng.normal(y * 2.0, 1.0)
    r = evaluate(y, score, np.ones_like(score), "x")
    legit_flagged = ((score >= r.threshold) & (y == 0)).sum() / (y == 0).sum()
    assert legit_flagged <= 0.0101 and 0 < r.recall_at_1pct_fpr < 1


def test_graph_features_beat_transaction_only(stream):
    _, df, _ = stream
    base = train_and_evaluate(df, TXN_FEATURES, "txn", 30, seed=2)[1]
    graph = train_and_evaluate(df, ALL_FEATURES, "graph", 30, seed=2)[1]
    assert graph.pr_auc > base.pr_auc + 0.08
    assert graph.recall_at_1pct_fpr > base.recall_at_1pct_fpr


def test_reasons_are_plain_english():
    baseline = {"device_accounts": (1.0, 1.0), "receiver_fan_in_24h": (1.0, 1.0), "amount_log": (6.0, 1.0)}
    out = reasons({"device_accounts": 9.0, "receiver_fan_in_24h": 5.0, "amount_log": 6.2}, baseline)
    assert out == ["device shared by many accounts", "receiver collecting from many senders (mule pattern)"]


# --- service ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from fastapi.testclient import TestClient

    from fraudgraph import service
    from fraudgraph.pipeline import save, train

    path = tmp_path_factory.mktemp("m") / "fg.joblib"
    save(train(SMALL, train_days=30, verbose=False), path)
    import os
    os.environ["FRAUDGRAPH_MODEL"] = str(path)
    service.bundle.cache_clear()
    service._clock_offset = None
    return TestClient(service.app)


def test_api_scores_and_explains(client):
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["review_threshold"] <= health["block_threshold"]

    normal = client.post("/score", json={"sender": "U00010", "receiver": "M0005", "amount": 450,
                                         "device_id": "DU00010_0", "ip": "100.64.0.10", "channel": "P2M"}).json()
    assert normal["decision"] == "approve" and normal["latency_ms"] < 500

    # A brand-new account on a shared device, paying a fresh receiver lots of money at night, repeatedly.
    for i in range(6):
        client.post("/score", json={"sender": f"NEW{i}", "receiver": "COLLECTOR", "amount": 4999,
                                    "device_id": "FARM-1", "ip": "185.220.0.1", "ts": 1e9 + i})
    client.post("/label", json={"account": "NEW0"})
    risky = client.post("/score", json={"sender": "NEW6", "receiver": "COLLECTOR", "amount": 4999,
                                        "device_id": "FARM-1", "ip": "185.220.0.1", "ts": 1e9 + 10}).json()
    assert risky["risk_score"] > normal["risk_score"]
    assert risky["decision"] in ("review", "block") and risky["reasons"]


def test_api_validation(client):
    assert client.post("/score", json={"sender": "a", "receiver": "b", "amount": -5,
                                       "device_id": "d", "ip": "i"}).status_code == 422
    assert client.post("/label", json={"account": "nobody-ever"}).status_code == 404
