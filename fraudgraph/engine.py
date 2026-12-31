"""Streaming, point-in-time feature engine.

For each transaction, `score_features` reads state built ONLY from earlier
events, then `update` folds the transaction into the state. Fraud labels enter
through `add_label` when the report actually arrives, never at transaction
time. This is what makes the offline evaluation honest: the model sees
exactly what a live system would have seen at that moment.

State kept per entity (all O(1) or amortised O(1) per event):
  account  : first seen, recent timestamps, running amount mean/variance (Welford), devices
  device   : accounts that used it, known fraudsters among them
  ip       : accounts seen on it
  receiver : recent inbound (ts, sender) for 24h fan-in, known-fraud senders
  rings    : union-find over accounts linked by a shared device, with
             component size and known-fraud count kept at the root
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field

from .events import Transaction

HOUR, DAY = 3600.0, 86_400.0

TXN_FEATURES = [
    "amount_log", "amount_z", "round_amount", "hour_sin", "hour_cos", "is_night",
    "sender_age_days", "sender_txn_count", "velocity_1h", "velocity_24h", "amount_24h_log",
    "new_device", "sender_n_devices", "is_p2p",
]
GRAPH_FEATURES = [
    "device_accounts", "ip_accounts", "ring_size", "ring_known_fraud", "device_known_fraud",
    "receiver_fan_in_24h", "receiver_known_fraud_senders", "receiver_is_known_fraud",
    "sender_is_known_fraud",
]
ALL_FEATURES = TXN_FEATURES + GRAPH_FEATURES

FEATURE_REASONS = {
    "amount_z": "amount unusual for this sender", "amount_log": "large amount",
    "round_amount": "round amount", "is_night": "night-time payment",
    "sender_age_days": "new account", "velocity_1h": "many payments in the last hour",
    "velocity_24h": "many payments in the last 24h", "new_device": "new device for this account",
    "device_accounts": "device shared by many accounts", "ip_accounts": "IP shared by many accounts",
    "ring_size": "part of a large linked-account cluster",
    "ring_known_fraud": "linked to confirmed fraud accounts",
    "device_known_fraud": "device used by a confirmed fraudster",
    "receiver_fan_in_24h": "receiver collecting from many senders (mule pattern)",
    "receiver_known_fraud_senders": "receiver paid by confirmed fraudsters",
    "receiver_is_known_fraud": "receiver is a confirmed fraud account",
    "sender_is_known_fraud": "sender is a confirmed fraud account",
}


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.size: dict[str, int] = {}
        self.fraud: dict[str, int] = {}

    def add(self, x: str) -> None:
        if x not in self.parent:
            self.parent[x], self.size[x], self.fraud[x] = x, 1, 0

    def find(self, x: str) -> str:
        self.add(x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:  # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> str:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        self.fraud[ra] += self.fraud[rb]
        return ra


@dataclass
class _Account:
    first_seen: float
    recent: deque = field(default_factory=deque)  # (ts, amount) within 24h
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0
    devices: set = field(default_factory=set)


class FeatureEngine:
    # A device used by this many accounts is a shared terminal, not a ring
    # link; stop growing clusters through it so they don't snowball.
    MAX_LINK_DEVICE_ACCOUNTS = 25

    def __init__(self) -> None:
        self.accounts: dict[str, _Account] = {}
        self.device_accounts: dict[str, set] = defaultdict(set)
        self.device_fraud: dict[str, int] = defaultdict(int)
        self.ip_accounts: dict[str, set] = defaultdict(set)
        self.inbound: dict[str, deque] = defaultdict(deque)  # (ts, sender)
        self.receiver_fraud_senders: dict[str, set] = defaultdict(set)
        self.paid: dict[str, set] = defaultdict(set)  # sender -> receivers (for label propagation)
        self.known_fraud: set[str] = set()
        self.rings = UnionFind()

    # --- labels ------------------------------------------------------------------
    def add_label(self, account: str) -> None:
        """A fraud report for `account` has just arrived."""
        if account in self.known_fraud:
            return
        self.known_fraud.add(account)
        self.rings.fraud[self.rings.find(account)] += 1
        acc = self.accounts.get(account)
        for d in (acc.devices if acc else ()):
            self.device_fraud[d] += 1
        for r in self.paid.get(account, ()):
            self.receiver_fraud_senders[r].add(account)

    # --- read path ---------------------------------------------------------------
    def score_features(self, t: Transaction) -> dict[str, float]:
        acc = self.accounts.get(t.sender)
        hour = (t.ts % DAY) / HOUR
        if acc:
            while acc.recent and acc.recent[0][0] < t.ts - DAY:
                acc.recent.popleft()
            std = math.sqrt(acc.m2 / (acc.n - 1)) if acc.n > 1 else 0.0
            amount_z = (math.log1p(t.amount) - acc.mean) / std if acc.n >= 3 and std > 1e-6 else 0.0
            v1h = sum(1 for ts, _ in acc.recent if ts >= t.ts - HOUR)
            v24 = len(acc.recent)
            amt24 = sum(a for _, a in acc.recent)
            age = (t.ts - acc.first_seen) / DAY
            new_device = float(t.device_id not in acc.devices)
            n_dev, n_txn = len(acc.devices), acc.n
        else:
            amount_z, v1h, v24, amt24, age, new_device, n_dev, n_txn = 0.0, 0, 0, 0.0, 0.0, 1.0, 0, 0

        inbound = self.inbound.get(t.receiver)
        if inbound:
            while inbound and inbound[0][0] < t.ts - DAY:
                inbound.popleft()
            fan_in = len({s for _, s in inbound} | {t.sender})
        else:
            fan_in = 1
        root = self.rings.find(t.sender)
        amt = round(t.amount, 2)
        return {
            "amount_log": math.log1p(t.amount),
            "amount_z": float(max(-10.0, min(10.0, amount_z))),
            "round_amount": float(amt % 100 == 0 or amt % 100 == 99 or amt % 500 == 0),
            "hour_sin": math.sin(2 * math.pi * hour / 24),
            "hour_cos": math.cos(2 * math.pi * hour / 24),
            "is_night": float(hour < 5),
            "sender_age_days": age,
            "sender_txn_count": float(n_txn),
            "velocity_1h": float(v1h),
            "velocity_24h": float(v24),
            "amount_24h_log": math.log1p(amt24),
            "new_device": new_device if n_txn else 0.0,
            "sender_n_devices": float(n_dev),
            "is_p2p": float(t.channel == "P2P"),
            "device_accounts": float(len(self.device_accounts[t.device_id] | {t.sender})),
            "ip_accounts": float(len(self.ip_accounts[t.ip] | {t.sender})),
            "ring_size": float(self.rings.size[root]),
            "ring_known_fraud": float(self.rings.fraud[root]),
            "device_known_fraud": float(self.device_fraud.get(t.device_id, 0)),
            "receiver_fan_in_24h": float(fan_in),
            "receiver_known_fraud_senders": float(len(self.receiver_fraud_senders.get(t.receiver, ()))),
            "receiver_is_known_fraud": float(t.receiver in self.known_fraud),
            "sender_is_known_fraud": float(t.sender in self.known_fraud),
        }

    # --- write path --------------------------------------------------------------
    def update(self, t: Transaction) -> None:
        acc = self.accounts.get(t.sender)
        if acc is None:
            acc = self.accounts[t.sender] = _Account(first_seen=t.ts)
        acc.recent.append((t.ts, t.amount))
        x = math.log1p(t.amount)
        acc.n += 1
        delta = x - acc.mean
        acc.mean += delta / acc.n
        acc.m2 += delta * (x - acc.mean)

        if t.device_id not in acc.devices:
            acc.devices.add(t.device_id)
            if t.sender in self.known_fraud:
                self.device_fraud[t.device_id] += 1
        users = self.device_accounts[t.device_id]
        if t.sender not in users:
            if len(users) < self.MAX_LINK_DEVICE_ACCOUNTS:
                for other in list(users)[:1]:  # one link is enough to join the clusters
                    self.rings.union(t.sender, other)
            users.add(t.sender)
        self.rings.add(t.sender)
        self.ip_accounts[t.ip].add(t.sender)

        self.inbound[t.receiver].append((t.ts, t.sender))
        self.paid[t.sender].add(t.receiver)
        if t.sender in self.known_fraud:
            self.receiver_fraud_senders[t.receiver].add(t.sender)

    def process(self, t: Transaction) -> dict[str, float]:
        feats = self.score_features(t)
        self.update(t)
        return feats
