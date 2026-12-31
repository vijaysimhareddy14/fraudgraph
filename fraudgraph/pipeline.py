"""End-to-end training run and model bundle persistence."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np

from .engine import ALL_FEATURES, TXN_FEATURES, FeatureEngine
from .generator import GeneratorConfig, generate
from .model import EvalReport, genuine_baseline, top_importances, train_and_evaluate
from .replay import replay


@dataclass
class Bundle:
    model: object
    features: list[str]
    review_threshold: float  # 1% false-positive-rate operating point
    block_threshold: float  # stricter: ~0.1% false-positive rate
    baseline: dict
    engine: FeatureEngine  # warm state, so the service starts with history
    reports: list[dict]
    importances: list[tuple[str, float]]
    latency_us: dict


def train(cfg: GeneratorConfig | None = None, train_days: float = 40, verbose: bool = True) -> Bundle:
    cfg = cfg or GeneratorConfig()
    txns = generate(cfg)
    df, engine, lat = replay(txns, measure_latency=True)
    latency = {"p50": float(np.percentile(lat, 50) * 1e6), "p99": float(np.percentile(lat, 99) * 1e6),
               "max": float(lat.max() * 1e6)}
    reports, results = [], {}
    for label, feats in (("txn-only", TXN_FEATURES), ("txn+graph", ALL_FEATURES)):
        model, rep, test, score = train_and_evaluate(df, feats, label, train_days, seed=cfg.seed)
        reports.append(rep)
        results[label] = (model, test, score)
    model, test, score = results["txn+graph"]
    legit_scores = score[test["is_fraud"].to_numpy() == 0]
    block = float(np.quantile(legit_scores, 0.999))
    bundle = Bundle(
        model=model, features=ALL_FEATURES, review_threshold=reports[1].threshold,
        block_threshold=max(block, reports[1].threshold), baseline=genuine_baseline(df, ALL_FEATURES),
        engine=engine, reports=[asdict(r) for r in reports],
        importances=top_importances(model, test[ALL_FEATURES], test["is_fraud"]), latency_us=latency)
    if verbose:
        n, f = len(df), int(df["is_fraud"].sum())
        print(f"stream: {n:,} transactions, {f:,} fraud ({f / n:.2%}), {cfg.days} days | "
              f"train first {train_days:.0f} days, test the rest")
        print(f"feature latency per transaction: p50 {latency['p50']:.0f} us, p99 {latency['p99']:.0f} us\n")
        print(EvalReport.header())
        for r in reports:
            print(r.row())
        print("\nrecall / precision / INR caught at a 1% false-positive rate\n\ntop features (permutation importance, PR-AUC drop):")
        for name, imp in bundle.importances[:6]:
            print(f"  {name:<30}{imp:.3f}")
    return bundle


def save(bundle: Bundle, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    return path


def load(path: str | Path) -> Bundle:
    return joblib.load(path)
