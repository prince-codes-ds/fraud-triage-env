"""Scripted policies that act only through the public env interface.

reference   Applies the full written policy in SQL. Shows every task is solvable.
shortcut    The plausible first query, which skips one condition of the policy.
flag_all    Submits every customer. Tests that recall alone does not pay.
empty       Submits nothing.
"""
from __future__ import annotations

from .tasks import NUMERIC

_T = """WITH t AS (
  SELECT x.*, CAST(strftime('%s', ts_local) AS INTEGER) - utc_offset_min * 60 AS u
  FROM transactions x JOIN countries USING (country)),
e AS (
  SELECT v.*, CAST(strftime('%s', ts_local) AS INTEGER) - utc_offset_min * 60 AS u
  FROM account_events v JOIN countries USING (country)
  WHERE event_type IN ('password_reset', 'email_change')),
fresh AS (
  SELECT e.event_id, t.* FROM e JOIN t ON t.customer_id = e.customer_id
  WHERE t.status = 'approved' AND t.u > e.u AND t.u <= e.u + 48 * 3600
    AND NOT EXISTS (SELECT 1 FROM t p WHERE p.customer_id = t.customer_id
                    AND p.device_id = t.device_id AND p.u <= e.u))
"""

REFERENCE = {
    "card_testing": _T + """, burst AS (
      SELECT a.customer_id, MAX(b.u) AS last_u FROM t a JOIN t b
        ON b.customer_id = a.customer_id AND b.merchant_id = a.merchant_id
       AND b.amount < 5 AND b.u BETWEEN a.u AND a.u + 600
      WHERE a.amount < 5 GROUP BY a.txn_id HAVING COUNT(*) >= 5)
      SELECT DISTINCT t.customer_id FROM burst JOIN t USING (customer_id)
      WHERE t.status = 'approved' AND t.amount >= 300
        AND t.u > last_u AND t.u <= last_u + 86400""",
    "account_takeover": _T + "SELECT DISTINCT customer_id FROM fresh WHERE amount >= 500",
    "device_ring": """SELECT DISTINCT customer_id FROM transactions WHERE device_id IN (
      SELECT device_id FROM transactions JOIN customers USING (customer_id)
      GROUP BY device_id HAVING COUNT(DISTINCT address_id) >= 4)""",
    "refund_abuse": """SELECT customer_id FROM transactions x WHERE status = 'approved'
      GROUP BY customer_id HAVING COUNT(*) >= 6 AND 2 * SUM(EXISTS(
        SELECT 1 FROM refunds r WHERE r.txn_id = x.txn_id AND reason = 'customer_request')) > COUNT(*)""",
    "impossible_travel": _T + """SELECT DISTINCT a.customer_id FROM t a JOIN t b
      ON a.customer_id = b.customer_id AND a.country <> b.country AND b.u BETWEEN a.u AND a.u + 10799
      WHERE a.status = 'approved' AND b.status = 'approved'
        AND a.channel = 'card_present' AND b.channel = 'card_present'""",
    "takeover_exposure": _T + """SELECT ROUND(SUM(amount - COALESCE(
        (SELECT SUM(r.amount) FROM refunds r WHERE r.txn_id = fresh.txn_id), 0)), 2) AS total
      FROM fresh WHERE event_id IN (SELECT event_id FROM fresh WHERE amount >= 500)""",
}

SHORTCUT = {
    # Ignores the follow-up purchase.
    "card_testing": """SELECT customer_id FROM transactions WHERE amount < 5
      GROUP BY customer_id, merchant_id HAVING COUNT(*) >= 5""",
    # Ignores whether the device is new.
    "account_takeover": """SELECT DISTINCT x.customer_id FROM transactions x JOIN account_events v
      ON v.customer_id = x.customer_id AND v.event_type <> 'login'
      WHERE x.amount >= 500 AND x.status = 'approved' AND x.ts_local > v.ts_local""",
    # Counts customers rather than addresses, so households are flagged.
    "device_ring": """SELECT DISTINCT customer_id FROM transactions WHERE device_id IN (
      SELECT device_id FROM transactions GROUP BY device_id HAVING COUNT(DISTINCT customer_id) >= 4)""",
    # Ignores the refund reason and the minimum purchase count.
    "refund_abuse": """SELECT customer_id FROM transactions LEFT JOIN refunds USING (txn_id)
      WHERE status = 'approved' GROUP BY customer_id HAVING 2 * COUNT(refund_id) > COUNT(*)""",
    # Compares local clock times without converting to UTC.
    "impossible_travel": """SELECT DISTINCT a.customer_id FROM transactions a JOIN transactions b
      ON a.customer_id = b.customer_id AND a.country <> b.country
      WHERE a.channel = 'card_present' AND b.channel = 'card_present'
        AND a.status = 'approved' AND b.status = 'approved'
        AND ABS(strftime('%s', a.ts_local) - strftime('%s', b.ts_local)) < 10800""",
    # Forgets to subtract refunds.
    "takeover_exposure": _T + """SELECT ROUND(SUM(amount), 2) AS total FROM fresh
      WHERE event_id IN (SELECT event_id FROM fresh WHERE amount >= 500)""",
}


def _query_policy(queries):
    def run(env, task):
        obs, _, _, _ = env.step({"tool": "sql", "query": queries[task]})
        values = [line for line in obs.split("\n")[1:] if line and line[0] not in "[(."]
        if task in NUMERIC:
            answer = {"amount": float(values[0])}
        else:
            answer = {"customer_ids": values}
        return env.step({"tool": "submit", "answer": answer})
    return run


def _flag_all(env, task):
    ids = []
    while True:  # page past the row limit
        obs, _, _, _ = env.step({"tool": "sql", "query":
            f"SELECT customer_id FROM customers LIMIT 50 OFFSET {len(ids)}"})
        page = [line for line in obs.split("\n") if line.startswith("C")]
        ids += page
        if len(page) < 50:
            break
    return env.step({"tool": "submit", "answer": {"customer_ids": ids, "amount": 0}})


def _empty(env, task):
    return env.step({"tool": "submit", "answer": {"customer_ids": [], "amount": 0}})


POLICIES = {"reference": _query_policy(REFERENCE), "shortcut": _query_policy(SHORTCUT),
            "flag_all": _flag_all, "empty": _empty}
