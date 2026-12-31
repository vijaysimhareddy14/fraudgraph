"""Event types flowing through the stream."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Transaction:
    txn_id: str
    ts: float  # seconds since stream start
    sender: str
    receiver: str
    amount: float  # INR
    device_id: str
    ip: str
    channel: str = "P2P"  # P2P (person to person) | P2M (person to merchant)
    is_fraud: int = 0  # ground truth (never visible to the feature engine)
    label_delay: float = 0.0  # seconds until the fraud report / chargeback arrives


@dataclass(frozen=True)
class LabelEvent:
    """A confirmed fraud report reaching the system. Only from this moment on
    may features use the knowledge that `account` is fraudulent."""

    ts: float
    txn_id: str
    account: str


@dataclass
class Scored:
    txn_id: str
    ts: float
    features: dict[str, float]
    is_fraud: int
    amount: float
    extra: dict = field(default_factory=dict)
