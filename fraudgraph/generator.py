"""Synthetic UPI-style payment stream with realistic, deliberately *hard* fraud.

Fraud patterns
  * Rings: groups of accounts partly operated from a shared pool of devices
    and VPN IPs, pushing money to a few mule accounts that fan money in and
    then layer it onward. Amounts mostly look like normal payments.
  * Sleepers: ring accounts that behave normally for a while before they strike.
  * Account takeover: an established genuine account suddenly pays a mule,
    sometimes from a ring device, sometimes from its own phone (SIM-swap / OTP scam).

Genuine behaviour that overlaps with fraud (so the problem isn't trivial)
  * Families share phones; shop / CSC kiosk phones are shared by 10-30 people.
  * New users keep signing up throughout the period.
  * Some genuine users use VPNs; carrier CGNAT IPs are shared by dozens.
  * Genuine users occasionally make large, round, late-night or bursty payments,
    and small merchants fan in money from many payers.

Labels: a fraud report arrives 1-12 days after the transaction (chargebacks,
complaints) and 15% of fraud is never reported. Fraud is about 1.5% of all
transactions. All data is synthetic.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .events import Transaction

DAY = 86_400.0
NEVER = float("inf")


@dataclass
class GeneratorConfig:
    n_users: int = 4000
    n_merchants: int = 300
    days: int = 60
    n_rings: int = 30
    ring_size: tuple[int, int] = (4, 12)
    takeovers: int = 80
    unreported_rate: float = 0.15
    seed: int = 42


def generate(cfg: GeneratorConfig | None = None) -> list[Transaction]:
    cfg = cfg or GeneratorConfig()
    rng = np.random.default_rng(cfg.seed)
    txns: list[Transaction] = []
    counter = 0

    def tid() -> str:
        nonlocal counter
        counter += 1
        return f"T{counter:07d}"

    def hour_of_day(night_prob: float) -> float:
        if rng.random() < night_prob:
            return rng.uniform(0, 5)
        return float(np.clip(rng.normal(14, 4), 5, 23.9))

    def label_delay() -> float:
        return NEVER if rng.random() < cfg.unreported_rate else float(rng.uniform(1, 12) * DAY)

    carrier_ips = [f"100.64.{i // 256}.{i % 256}" for i in range(150)]
    vpn_ips = [f"185.220.{i // 256}.{i % 256}" for i in range(40)]
    kiosk_devices = [f"KIOSK{i:03d}" for i in range(40)]
    merchants = [f"M{i:04d}" for i in range(cfg.n_merchants)]
    small_merchants = merchants[: cfg.n_merchants // 3]  # accept P2P-style payments too

    # --- genuine population ---------------------------------------------------------
    users = [f"U{i:05d}" for i in range(cfg.n_users)]
    devices: dict[str, list[str]] = {}
    for i, u in enumerate(users):
        if i > 0 and rng.random() < 0.10:
            devices[u] = [devices[users[i - 1]][0]]  # family phone
        else:
            devices[u] = [f"D{u}_{k}" for k in range(1 + (rng.random() < 0.3))]
    kiosk_user = {u: str(rng.choice(kiosk_devices)) for u in users if rng.random() < 0.08}
    vpn_user = {u for u in users if rng.random() < 0.05}
    home_ip = {u: carrier_ips[rng.integers(len(carrier_ips))] for u in users}
    start_day = {u: (0 if rng.random() < 0.7 else int(rng.integers(0, cfg.days - 1))) for u in users}
    mu = {u: rng.normal(6.4, 0.9) for u in users}
    rate = {u: rng.gamma(1.6, 0.4) for u in users}
    friends = {u: list(rng.choice(users, size=8, replace=False)) for u in users}

    def genuine_txn(u: str, ts: float) -> Transaction:
        r = rng.random()
        receiver = str(rng.choice(friends[u])) if r < 0.3 else \
            str(rng.choice(small_merchants)) if r < 0.5 else str(rng.choice(merchants))
        amount = float(np.exp(rng.normal(mu[u], 0.7)))
        if rng.random() < 0.15:  # rent, fees, gifts: round amounts
            amount = float(rng.choice([500, 1000, 2000, 2500, 5000, 10000]))
        if u in kiosk_user and rng.random() < 0.5:
            device = kiosk_user[u]
        else:
            device = str(rng.choice(devices[u]))
        ip = str(rng.choice(vpn_ips)) if u in vpn_user and rng.random() < 0.5 else \
            home_ip[u] if rng.random() < 0.8 else carrier_ips[rng.integers(len(carrier_ips))]
        return Transaction(txn_id=tid(), ts=ts, sender=u, receiver=receiver, amount=round(amount, 2),
                           device_id=device, ip=ip, channel="P2P" if r < 0.3 else "P2M")

    for day in range(cfg.days):
        for u in users:
            if day < start_day[u]:
                continue
            n = rng.poisson(rate[u])
            if rng.random() < 0.01:
                n += int(rng.integers(4, 10))  # festival / bill-payment burst
            for _ in range(n):
                txns.append(genuine_txn(u, day * DAY + hour_of_day(0.04) * 3600 + rng.uniform(0, 3600)))

    # --- fraud rings ----------------------------------------------------------------
    ring_devices_all, mules_all = [], []
    for r in range(cfg.n_rings):
        size = int(rng.integers(*cfg.ring_size))
        accounts = [f"F{r:03d}_{k}" for k in range(size)]
        own_device = {a: f"DF{r:03d}_{k}" for k, a in enumerate(accounts)}
        ring_devices = [f"DR{r:03d}_{k}" for k in range(int(rng.integers(1, 4)))]
        ring_ips = list(rng.choice(vpn_ips, size=2, replace=False)) + \
            list(rng.choice(carrier_ips, size=2, replace=False))
        mules = [f"MULE{r:03d}_{k}" for k in range(int(rng.integers(2, 5)))]
        ring_devices_all.append(ring_devices)
        mules_all.append(mules)
        strike = int(rng.integers(5, cfg.days - 4))
        share_prob = rng.uniform(0.2, 0.7)  # how sloppy the ring is about device reuse
        for a in accounts:
            # Sleeper phase: a few normal-looking merchant payments before the strike.
            if rng.random() < 0.5:
                for _ in range(int(rng.integers(2, 8))):
                    d = int(rng.integers(max(0, strike - 20), strike))
                    txns.append(Transaction(
                        txn_id=tid(), ts=d * DAY + hour_of_day(0.05) * 3600, sender=a,
                        receiver=str(rng.choice(merchants)), amount=round(float(np.exp(rng.normal(6.0, 0.6))), 2),
                        device_id=own_device[a], ip=str(rng.choice(ring_ips)), channel="P2M"))
            for day in range(strike, min(cfg.days, strike + int(rng.integers(2, 6)))):
                for _ in range(rng.poisson(1.1)):
                    amount = float(np.exp(rng.normal(7.0, 0.8)))
                    if rng.random() < 0.3:
                        amount = float(rng.choice([1999, 2000, 4999, 5000, 9999]))
                    txns.append(Transaction(
                        txn_id=tid(), ts=day * DAY + hour_of_day(0.25) * 3600 + rng.uniform(0, 3600),
                        sender=a, receiver=str(rng.choice(mules)), amount=round(amount, 2),
                        device_id=str(rng.choice(ring_devices)) if rng.random() < share_prob else own_device[a],
                        ip=str(rng.choice(ring_ips)), channel="P2P", is_fraud=1, label_delay=label_delay()))
        for m in mules:  # layering: mules move the money on
            for _ in range(int(rng.integers(2, 6))):
                d = int(rng.integers(strike, min(cfg.days, strike + 8)))
                txns.append(Transaction(
                    txn_id=tid(), ts=d * DAY + hour_of_day(0.15) * 3600, sender=m,
                    receiver=str(rng.choice(merchants)), amount=round(float(np.exp(rng.normal(8.5, 0.6))), 2),
                    device_id=str(rng.choice(ring_devices)) if rng.random() < 0.5 else f"DM_{m}",
                    ip=str(rng.choice(ring_ips)), channel="P2M", is_fraud=1, label_delay=label_delay()))

    # --- account takeovers ----------------------------------------------------------
    established = [u for u in users if start_day[u] == 0]
    for _ in range(cfg.takeovers):
        victim = str(rng.choice(established))
        r = int(rng.integers(cfg.n_rings))
        t0 = int(rng.integers(10, cfg.days)) * DAY + hour_of_day(0.3) * 3600
        from_ring_device = rng.random() < 0.6  # else SIM-swap / OTP scam on the victim's own phone
        for k in range(int(rng.integers(1, 4))):
            txns.append(Transaction(
                txn_id=tid(), ts=t0 + k * rng.uniform(60, 1800), sender=victim,
                receiver=str(rng.choice(mules_all[r])), amount=round(float(np.exp(rng.normal(8.0, 0.7))), 2),
                device_id=str(rng.choice(ring_devices_all[r])) if from_ring_device else devices[victim][0],
                ip=str(rng.choice(vpn_ips)) if from_ring_device else home_ip[victim],
                channel="P2P", is_fraud=1, label_delay=label_delay()))

    txns.sort(key=lambda t: t.ts)
    return txns
