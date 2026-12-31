"""Training, temporal evaluation and explanations."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from .engine import FEATURE_REASONS

DAY = 86_400.0


def make_model(seed: int = 0) -> HistGradientBoostingClassifier:
    # class_weight balances the ~1.5% positive rate without resampling.
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50,
        l2_regularization=1.0, class_weight="balanced", early_stopping=True,
        validation_fraction=0.15, random_state=seed)


def temporal_split(df: pd.DataFrame, train_days: float, gap_days: float = 0.0):
    """Train on the first `train_days`, test on everything after `train_days + gap_days`.
    No shuffling: the model is always evaluated on the future."""
    cut = df["ts"].min() + train_days * DAY
    return df[df["ts"] < cut], df[df["ts"] >= cut + gap_days * DAY]


@dataclass
class EvalReport:
    label: str
    n_test: int
    fraud_rate: float
    pr_auc: float
    roc_auc: float
    recall_at_1pct_fpr: float
    precision_at_1pct_fpr: float
    fraud_amount_caught: float  # share of fraudulent INR stopped at that operating point
    threshold: float

    def row(self) -> str:
        return (f"{self.label:<18}{self.pr_auc:>8.3f}{self.roc_auc:>9.3f}{self.recall_at_1pct_fpr:>10.1%}"
                f"{self.precision_at_1pct_fpr:>11.1%}{self.fraud_amount_caught:>11.1%}")

    @staticmethod
    def header() -> str:
        return f"{'features':<18}{'PR-AUC':>8}{'ROC-AUC':>9}{'recall':>10}{'precision':>11}{'INR caught':>11}"


def evaluate(y: np.ndarray, score: np.ndarray, amount: np.ndarray, label: str, max_fpr: float = 0.01) -> EvalReport:
    """Operating point: the highest recall with false-positive rate <= max_fpr,
    i.e. at most 1 in 100 genuine payments is held for review."""
    fpr, tpr, thr = roc_curve(y, score)
    ok = np.flatnonzero(fpr <= max_fpr)
    i = ok[np.argmax(tpr[ok])]
    threshold = float(thr[i])
    flagged = score >= threshold
    tp = flagged & (y == 1)
    return EvalReport(
        label=label, n_test=len(y), fraud_rate=float(y.mean()),
        pr_auc=float(average_precision_score(y, score)), roc_auc=float(roc_auc_score(y, score)),
        recall_at_1pct_fpr=float(tpr[i]),
        precision_at_1pct_fpr=float(tp.sum() / max(flagged.sum(), 1)),
        fraud_amount_caught=float(amount[tp].sum() / max(amount[y == 1].sum(), 1e-9)),
        threshold=threshold)


def train_and_evaluate(df: pd.DataFrame, features: list[str], label: str, train_days: float = 40,
                       seed: int = 0):
    train, test = temporal_split(df, train_days)
    model = make_model(seed).fit(train[features], train["is_fraud"])
    score = model.predict_proba(test[features])[:, 1]
    return model, evaluate(test["is_fraud"].to_numpy(), score, test["amount"].to_numpy(), label), test, score


def top_importances(model, X: pd.DataFrame, y: pd.Series, k: int = 8, seed: int = 0) -> list[tuple[str, float]]:
    """Permutation importance on held-out data, scored by PR-AUC."""
    sample = X.sample(min(len(X), 20_000), random_state=seed)
    r = permutation_importance(model, sample, y.loc[sample.index], scoring="average_precision",
                               n_repeats=3, random_state=seed)
    order = np.argsort(-r.importances_mean)[:k]
    return [(X.columns[i], float(r.importances_mean[i])) for i in order]


def reasons(features: dict[str, float], baseline: dict[str, float], k: int = 3) -> list[str]:
    """Plain-English reasons: features furthest above the typical genuine value
    (in units of its spread). Cheap enough to run on every request."""
    scored = []
    for name, (median, spread) in baseline.items():
        if name in FEATURE_REASONS and name in features:
            z = (features[name] - median) / spread if spread > 0 else 0.0
            if z > 1.5:
                scored.append((z, FEATURE_REASONS[name]))
    return [r for _, r in sorted(scored, reverse=True)[:k]]


def genuine_baseline(df: pd.DataFrame, features: list[str]) -> dict[str, tuple[float, float]]:
    legit = df[df["is_fraud"] == 0]
    out = {}
    for f in features:
        q1, med, q3 = legit[f].quantile([0.25, 0.5, 0.75])
        spread = float(q3 - q1) or float(legit[f].std()) or 1.0
        out[f] = (float(med), spread)
    return out
