"""Task prompts and graders. Each prompt states the full policy being applied."""
from __future__ import annotations

import math

PROMPTS = {
    "card_testing":
        "Find every customer whose card was tested. Policy: 5 or more transactions (approved or "
        "declined) under $5 each at one merchant within 10 minutes, followed within 24 hours of the "
        "last small transaction by an approved purchase of $300 or more.",
    "account_takeover":
        "Find every customer whose account was taken over. Policy: a password_reset or email_change, "
        "then within the next 48 hours an approved purchase of $500 or more on a device that customer "
        "had never used before the event.",
    "device_ring":
        "Find every customer in a device ring. Policy: a device used by customers from 4 or more "
        "different addresses. Report all customers who used such a device.",
    "refund_abuse":
        "Find every customer abusing refunds. Policy: at least 6 approved purchases, and "
        "customer_request refunds on strictly more than half of those approved purchases.",
    "impossible_travel":
        "Find every customer with impossible travel. Policy: two approved card_present transactions "
        "in different countries less than 3 hours apart in real elapsed time.",
    "takeover_exposure":
        "Compute total net exposure in dollars from account takeovers. A takeover is a password_reset "
        "or email_change, then within 48 hours an approved purchase of $500 or more on a device that "
        "customer had never used before the event. For each takeover, add up all approved purchases on "
        "such new devices within 48 hours after the event, then subtract every refund on those purchases.",
}
TASKS = list(PROMPTS)
NUMERIC = {"takeover_exposure"}


def answer_format(task: str) -> str:
    return '{"amount": 1234.56}' if task in NUMERIC else '{"customer_ids": ["C1234", "C5678"]}'


def grade(task: str, answer, truth) -> dict:
    """Return reward in [0, 1], whether the task was fully solved, and diagnostics.

    Sets are scored by F1, so padding a list costs precision. Unknown IDs count as
    false positives. Malformed answers score 0. The numeric task is all-or-nothing.
    """
    fail = {"reward": 0.0, "solved": False}
    if not isinstance(answer, dict):
        return {**fail, "error": "answer must be an object"}
    if task in NUMERIC:
        value = answer.get("amount")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return {**fail, "error": "amount must be a finite number"}
        ok = abs(value - truth) <= 0.011
        return {"reward": float(ok), "solved": ok}
    ids = answer.get("customer_ids")
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        return {**fail, "error": "customer_ids must be a list of strings"}
    got, want = set(ids), set(truth)
    tp = len(got & want)
    if not tp:
        return {**fail, "precision": 0.0, "recall": 0.0}
    p, r = tp / len(got), tp / len(want)
    return {"reward": 2 * p * r / (p + r), "solved": got == want, "precision": p, "recall": r}
