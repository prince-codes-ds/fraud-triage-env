"""Seeded synthetic card-payments world.

Every world contains five kinds of planted fraud plus near-miss decoys for each.
The answer key (`World.truth`) is recorded while planting and never enters the
database the agent can query.
"""
from __future__ import annotations

import random
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta

EPOCH = datetime(2026, 1, 1)
DAYS = 60
MIN, HOUR, DAY = 1, 60, 1440  # all internal times are UTC minutes since EPOCH

COUNTRIES = {"US": -300, "GB": 0, "AE": 240, "IN": 330, "SG": 480, "JP": 540}
CATEGORIES = ["grocery", "transit", "electronics", "fashion", "fuel", "dining", "digital"]

SCHEMA = """
CREATE TABLE countries(country TEXT PRIMARY KEY, utc_offset_min INTEGER);
CREATE TABLE customers(customer_id TEXT PRIMARY KEY, home_country TEXT, address_id TEXT);
CREATE TABLE merchants(merchant_id TEXT PRIMARY KEY, category TEXT);
CREATE TABLE transactions(txn_id TEXT PRIMARY KEY, customer_id TEXT, merchant_id TEXT,
  device_id TEXT, channel TEXT, country TEXT, ts_local TEXT, amount REAL, status TEXT);
CREATE TABLE refunds(refund_id TEXT PRIMARY KEY, txn_id TEXT, amount REAL, reason TEXT);
CREATE TABLE account_events(event_id TEXT PRIMARY KEY, customer_id TEXT, event_type TEXT,
  country TEXT, ts_local TEXT);
"""


@dataclass
class Customer:
    cid: str
    home: str
    address: str
    device: str


@dataclass
class World:
    seed: int
    db: sqlite3.Connection
    truth: dict = field(default_factory=dict)
    customer_ids: list = field(default_factory=list)


class _Builder:
    def __init__(self, seed: int, n_background: int):
        self.r = random.Random(seed)
        self.n_background = n_background
        self.txns: list[dict] = []
        self.refunds: list[dict] = []
        self.events: list[dict] = []
        self.customers: list[Customer] = []
        # IDs are drawn from shuffled pools so that ID order says nothing about
        # which rows were planted.
        self._cust_ids = self._pool("C", 1000, 9999)
        self._dev_ids = self._pool("D", 10000, 99999)
        self._addr_ids = self._pool("A", 1000, 9999)
        self.merchants = [(m, self.r.choice(CATEGORIES)) for m in self._pool("M", 100, 999)[:30]]

    def _pool(self, prefix, lo, hi):
        return [f"{prefix}{n}" for n in self.r.sample(range(lo, hi + 1), min(900, hi - lo + 1))]

    # -- primitives ---------------------------------------------------------
    def new_device(self):
        return self._dev_ids.pop()

    def customer(self, address=None, background=True, n=None, online_only=False):
        c = Customer(self._cust_ids.pop(), self.r.choice(list(COUNTRIES)),
                     address or self._addr_ids.pop(), self.new_device())
        self.customers.append(c)
        if background:
            self.background(c, n or self.r.randint(9, 18), online_only)
        return c

    def txn(self, c, t, amount, *, device=None, merchant=None, channel="online",
            country=None, status="approved"):
        row = dict(customer_id=c.cid, t=t, amount=round(amount, 2), device_id=device or c.device,
                   merchant_id=merchant or self.r.choice(self.merchants)[0], channel=channel,
                   country=country or c.home, status=status)
        self.txns.append(row)
        return row

    def refund(self, txn, amount=None, reason="customer_request"):
        self.refunds.append(dict(txn=txn, amount=round(amount or txn["amount"], 2), reason=reason))

    def event(self, c, t, kind):
        self.events.append(dict(customer_id=c.cid, t=t, event_type=kind, country=c.home))

    def background(self, c, n, online_only=False):
        """Ordinary spending: home country, own device, always under $300."""
        times = [self.r.randint(0, 5 * DAY)] + [self.r.randint(5 * DAY, (DAYS - 3) * DAY)
                                                for _ in range(n - 1)]
        rows = []
        for i, t in enumerate(times):
            rows.append(self.txn(
                c, t, self.r.uniform(6, 290),
                channel="online" if online_only else self.r.choice(["online", "card_present"]),
                status="approved" if i == 0 or self.r.random() < 0.95 else "declined"))
        return rows

    def when(self):
        return self.r.randint(12 * DAY, (DAYS - 10) * DAY)

    # -- planted patterns and decoys ----------------------------------------
    def card_testing(self):
        def burst(c, t, n, spacing=(1, 2)):
            merchant = self.r.choice(self.merchants)[0]
            for _ in range(n):
                self.txn(c, t, self.r.uniform(0.5, 4.8), merchant=merchant,
                         status=self.r.choice(["approved", "declined"]))
                t += self.r.randint(*spacing)
            return t

        hits = []
        for _ in range(self.r.randint(2, 4)):
            c = self.customer()
            end = burst(c, self.when(), self.r.randint(5, 6), (1, 1))
            self.txn(c, end + self.r.randint(20, 20 * HOUR), self.r.uniform(320, 900))
            hits.append(c.cid)
        # Decoys: no follow-up, late follow-up, declined follow-up, slow drip.
        burst(self.customer(), self.when(), 6, (1, 1))
        c = self.customer()
        self.txn(c, burst(c, self.when(), 6, (1, 1)) + self.r.randint(30, 60) * HOUR, 610)
        c = self.customer()
        self.txn(c, burst(c, self.when(), 6, (1, 1)) + 3 * HOUR, 540, status="declined")
        c = self.customer()
        self.txn(c, burst(c, self.when(), 6, (25, 60)) + 2 * HOUR, 480)
        return sorted(hits)

    def account_takeover(self):
        hits, exposure = [], 0.0
        kinds = ["password_reset", "email_change"]
        for _ in range(self.r.randint(2, 4)):
            c, t, dev = self.customer(), self.when(), self.new_device()
            self.event(c, t, self.r.choice(kinds))
            big = self.txn(c, t + self.r.randint(10, 20 * HOUR), self.r.uniform(520, 1900), device=dev)
            exposure += big["amount"]
            for _ in range(self.r.randint(1, 3)):
                x = self.txn(c, t + self.r.randint(21 * HOUR, 46 * HOUR),
                             self.r.uniform(40, 400), device=dev)
                exposure += x["amount"]
            if not hits or self.r.random() < 0.6:  # always at least one refund
                back = round(big["amount"] * self.r.uniform(0.2, 0.7), 2)
                self.refund(big, back, "merchant_recall")
                exposure -= back
            # Must be excluded from exposure: declined, or outside 48 hours.
            self.txn(c, t + 22 * HOUR, 700, device=dev, status="declined")
            self.txn(c, t + self.r.randint(60, 90) * HOUR, self.r.uniform(50, 280), device=dev)
            hits.append(c.cid)
        # Decoys: new phone without a reset, reset then known device, reset then
        # a late purchase, reset after the purchase, plain login.
        c = self.customer()
        self.txn(c, self.when(), 1150, device=self.new_device())
        c, t = self.customer(), self.when()
        self.event(c, t, "password_reset")
        self.txn(c, t + 5 * HOUR, 990)
        c, t = self.customer(), self.when()
        self.event(c, t, "email_change")
        self.txn(c, t + self.r.randint(55, 100) * HOUR, 870, device=self.new_device())
        c, t = self.customer(), self.when()
        self.txn(c, t, 760, device=self.new_device())
        self.event(c, t + 6 * HOUR, "password_reset")
        c, t = self.customer(), self.when()
        self.event(c, t, "login")
        self.txn(c, t + 2 * HOUR, 1300, device=self.new_device())
        return sorted(hits), round(exposure, 2)

    def device_ring(self):
        def share(members, dev):
            for c in members:
                self.txn(c, self.when(), self.r.uniform(30, 280), device=dev)

        hits = []
        for _ in range(self.r.randint(1, 2)):
            ring = [self.customer() for _ in range(self.r.randint(4, 6))]
            share(ring, self.new_device())
            hits += [c.cid for c in ring]
        # Decoys: a household on one address, and a device shared by only three.
        home = self._addr_ids.pop()
        share([self.customer(address=home) for _ in range(5)], self.new_device())
        share([self.customer() for _ in range(3)], self.new_device())
        return sorted(hits)

    def refund_abuse(self):
        def buyer(n, k, reason):
            c = self.customer(background=False)
            rows = [self.txn(c, self.r.randint(0, (DAYS - 3) * DAY), self.r.uniform(20, 280))
                    for _ in range(n)]
            for x in self.r.sample(rows, k):
                self.refund(x, reason=reason)
            return c.cid

        hits = []
        for _ in range(self.r.randint(2, 4)):
            n = self.r.randint(7, 14)
            hits.append(buyer(n, n // 2 + self.r.randint(1, 2), "customer_request"))
        # Decoys: product recall, too few purchases, exactly half.
        buyer(10, 8, "merchant_recall")
        buyer(4, 3, "customer_request")
        buyer(10, 5, "customer_request")
        return sorted(hits)

    def impossible_travel(self):
        def pair():
            while True:
                a, b = self.r.sample(list(COUNTRIES), 2)
                if COUNTRIES[a] - COUNTRIES[b] >= 240:
                    return a, b  # a is well ahead of b on the clock

        hits = []
        for _ in range(self.r.randint(2, 3)):
            (a, b), c, t = pair(), self.customer(online_only=True), self.when()
            c.home = a
            self.txn(c, t, 85, channel="card_present", country=a)
            self.txn(c, t + self.r.randint(20, 150), 140, channel="card_present", country=b)
            hits.append(c.cid)
        # Decoy: local clocks look minutes apart, true gap is over four hours.
        (a, b), c, t = pair(), self.customer(online_only=True), self.when()
        c.home = a
        gap = COUNTRIES[a] - COUNTRIES[b] + self.r.randint(10, 60)
        self.txn(c, t, 95, channel="card_present", country=a)
        self.txn(c, t + gap, 60, channel="card_present", country=b)
        # Decoys: second purchase online, second purchase declined.
        for kw in ({"channel": "online"}, {"channel": "card_present", "status": "declined"}):
            (a, b), c, t = pair(), self.customer(online_only=True), self.when()
            c.home = a
            self.txn(c, t, 70, channel="card_present", country=a)
            self.txn(c, t + 60, 120, country=b, **kw)
        return sorted(hits)

    # -- assembly -----------------------------------------------------------
    def build(self, seed):
        truth = {"card_testing": self.card_testing()}
        truth["account_takeover"], truth["takeover_exposure"] = self.account_takeover()
        truth["device_ring"] = self.device_ring()
        truth["refund_abuse"] = self.refund_abuse()
        truth["impossible_travel"] = self.impossible_travel()
        for _ in range(self.n_background):
            c = self.customer()
            approved = [x for x in self.txns if x["customer_id"] == c.cid and x["status"] == "approved"]
            for x in self.r.sample(approved, self.r.randint(0, 2)):
                self.refund(x)
            if self.r.random() < 0.3:
                self.event(c, self.when(), self.r.choice(["password_reset", "email_change", "login"]))
        return World(seed, self._to_sqlite(), truth, sorted(c.cid for c in self.customers))

    def _to_sqlite(self):
        def local(t, country):
            return (EPOCH + timedelta(minutes=t + COUNTRIES[country])).strftime("%Y-%m-%d %H:%M:%S")

        db = sqlite3.connect(":memory:")
        db.executescript(SCHEMA)
        db.executemany("INSERT INTO countries VALUES(?,?)", COUNTRIES.items())
        db.executemany("INSERT INTO merchants VALUES(?,?)", sorted(self.merchants))
        db.executemany("INSERT INTO customers VALUES(?,?,?)",
                       sorted((c.cid, c.home, c.address) for c in self.customers))
        # Rows are shuffled before insertion so rowid order leaks nothing either.
        for rows in (self.txns, self.refunds, self.events):
            self.r.shuffle(rows)
        for i, x in enumerate(self.txns):
            x["txn_id"] = f"T{100000 + i}"
        db.executemany("INSERT INTO transactions VALUES(?,?,?,?,?,?,?,?,?)", [
            (x["txn_id"], x["customer_id"], x["merchant_id"], x["device_id"], x["channel"],
             x["country"], local(x["t"], x["country"]), x["amount"], x["status"]) for x in self.txns])
        db.executemany("INSERT INTO refunds VALUES(?,?,?,?)", [
            (f"R{1000 + i}", x["txn"]["txn_id"], x["amount"], x["reason"])
            for i, x in enumerate(self.refunds)])
        db.executemany("INSERT INTO account_events VALUES(?,?,?,?,?)", [
            (f"E{1000 + i}", x["customer_id"], x["event_type"], x["country"],
             local(x["t"], x["country"])) for i, x in enumerate(self.events)])
        db.commit()
        return db


def make_world(seed: int, n_background: int = 60) -> World:
    return _Builder(seed, n_background).build(seed)
