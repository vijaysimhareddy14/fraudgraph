# FraudGraph 🕸️

**Real-time detection of UPI fraud rings.** FraudGraph scores every payment *before* it is authorised. It combines per-account behaviour with an entity graph of accounts, devices, IPs and receivers, built incrementally from the live stream, so that coordinated rings and mule accounts stand out even when each single payment looks normal.

```
$ fraudgraph train
stream: 143,992 transactions, 1,235 fraud (0.86%), 60 days | train first 40 days, test the rest
feature latency per transaction: p50 12 us, p99 31 us

features            PR-AUC  ROC-AUC    recall  precision INR caught
txn-only             0.634    0.990     81.5%      43.1%      83.7%
txn+graph            0.905    0.998     95.5%      50.2%      95.6%

recall / precision / INR caught at a 1% false-positive rate
```

| | Transaction features only | + Graph features |
|---|---|---|
| PR-AUC | 0.634 | **0.905** |
| Fraud caught at 1% false positives | 81.5% | **95.5%** |
| Fraud value (INR) stopped | 83.7% | **95.6%** |
| Feature computation | — | **12 µs p50 / 31 µs p99** per payment |
| API end to end (features + model + HTTP) | — | **~4.5 ms p50** |

*Measured on the bundled synthetic stream (see [Data](#data)). The lift from graph features is stable across seeds (+0.15 PR-AUC on 3 of 3 seeds tested).*

## Example

```bash
curl -X POST localhost:8000/score -H 'content-type: application/json' -d '{
  "sender": "NEW6", "receiver": "COLLECTOR", "amount": 4999,
  "device_id": "FARM-1", "ip": "185.220.0.1"}'
```
```json
{
  "risk_score": 0.9924,
  "decision": "block",
  "reasons": ["device used by a confirmed fraudster", "night-time payment", "device shared by many accounts"],
  "latency_ms": 2.04
}
```

## How it works

```
payment ─▶ FeatureEngine.score_features ─▶ model ─▶ approve / review / block + reasons
              │  reads state built only from        ▲
              │  EARLIER events                      │ fraud reports arrive days later
              ▼                                      │ (chargebacks) via add_label()
           FeatureEngine.update  ── entity graph: account ─ device ─ IP ─ receiver
                                    union-find rings, velocity windows, Welford stats
```

**23 features, computed in one pass per payment**

| Group | Features |
|---|---|
| Transaction (14) | log amount, amount z-score vs the sender's own history (Welford), round amount, hour (cyclic), night flag, account age, lifetime count, 1h / 24h velocity, 24h spend, new-device flag, device count, P2P flag |
| Graph (9) | accounts per device, accounts per IP, linked-cluster (ring) size, confirmed fraud in the cluster, confirmed fraud on the device, receiver 24h fan-in, confirmed fraudsters who paid the receiver, receiver / sender confirmed-fraud flags |

**Design decisions**

| Decision | Why |
|---|---|
| **Point-in-time features** | Every feature uses only events before the payment. Offline numbers therefore match what a live system would see; a test checks this directly |
| **Delayed labels** | Fraud reports arrive 1–12 days late and 15% never arrive. Labels enter the graph only when they would really arrive, so "known fraud" features can't cheat |
| **Union-find rings** | Accounts sharing a device are merged in near O(1). Devices with more than 25 accounts (shop kiosks) stop linking, so one kiosk can't glue the whole city into one "ring" |
| **Temporal split** | Train on days 1–40, test on 41–60. No shuffling: the model is always judged on the future |
| **Metric = PR-AUC + recall at 1% FPR** | With <1% fraud, ROC-AUC looks great for almost any model (0.990 even without graph features). The business question is how much fraud we stop if we may bother at most 1 in 100 genuine customers |
| **Two thresholds** | *review* at 1% FPR, *block* at ~0.1% FPR, so the riskiest payments stop automatically and borderline ones go to a human |
| **Plain-English reasons** | Each flagged payment lists the features furthest above typical genuine behaviour, so an analyst knows why |

## Data

No public UPI dataset exists, so `fraudgraph/generator.py` simulates one and deliberately makes it **hard**:

- **Fraud:** rings of 4–12 accounts that reuse devices only some of the time; sleeper accounts that pay merchants normally before striking; mule accounts that fan money in and layer it out; account takeovers, 40% of them from the victim's own phone (SIM-swap / OTP scams).
- **Genuine behaviour that looks suspicious:** shared family phones, kiosk phones used by 10–30 people, VPN users, CGNAT IPs shared by dozens, new sign-ups throughout, round-number rent payments, festival spending bursts, small merchants with high fan-in.

The first version of the generator was too easy (PR-AUC 1.000), so it was rebuilt with the overlaps above. Treat the numbers as a demonstration of the method, not a claim about production performance.

## Quick start

```bash
git clone https://github.com/vijaysimhareddy14/fraudgraph.git && cd fraudgraph
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,api]"

pytest -q                 # 14 tests
fraudgraph train          # generate, replay, train, evaluate, save artifacts/fraudgraph.joblib
fraudgraph bench -n 2000  # API latency
fraudgraph serve          # http://localhost:8000/docs
```

| Endpoint | |
|---|---|
| `POST /score` | `{sender, receiver, amount, device_id, ip, channel}` → risk score, decision, reasons, latency |
| `POST /label` | `{account}` marks a confirmed fraudster; the graph uses it from the next payment on |
| `GET /health` | thresholds, latency and the evaluation the model shipped with |

## Tests that guard against leakage

- **Future-blind:** replaying only the first half of the stream yields exactly the same features for those rows as replaying all of it.
- **Label timing:** a fraudster is invisible as "known fraud" until the report arrives, and unreported fraud never leaks.
- **Temporal split:** every training row is earlier than every test row.
- **Operating point:** the chosen threshold really flags ≤ 1% of genuine payments.
- **Ablation:** graph features must beat transaction-only by ≥ 0.08 PR-AUC.
- **Kiosk cap:** heavily shared devices stop merging clusters.

## Layout

```
fraudgraph/
├── events.py      # Transaction, LabelEvent
├── generator.py   # synthetic UPI stream with rings, mules, takeovers, delayed labels
├── engine.py      # streaming point-in-time features + union-find entity graph
├── replay.py      # time-ordered replay with delayed label delivery + latency timing
├── model.py       # gradient boosting, temporal split, metrics at 1% FPR, reasons
├── pipeline.py    # train -> evaluate -> save bundle (model + warm graph state)
├── service.py     # FastAPI /score /label /health
└── cli.py         # fraudgraph train | bench | serve
```

## Roadmap

- [ ] GraphSAGE node embeddings (PyTorch Geometric) as extra features, compared against the hand-built graph features
- [ ] Kafka consumer in place of the in-process replay; Redis-backed state for multiple workers
- [ ] Probability calibration and cost-based thresholds (INR lost vs review cost)
- [ ] Drift monitoring on feature distributions

## License

MIT · All data is synthetic.
