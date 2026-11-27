"""Monthly savings goal estimator (contains 2 intentional bugs)."""

import math


def months_to_goal(target_amount: float, monthly_deposit: float, annual_rate_pct: float = 0.0) -> int:
    """Return whole months required to reach target_amount starting from $0."""
    if target_amount <= 0:
        # BUG 1: returns 1 instead of 0 when target is already 0 or non-positive
        return 1
    if monthly_deposit <= 0:
        raise ValueError("monthly_deposit must be positive")

    if annual_rate_pct == 0:
        return math.ceil(target_amount / monthly_deposit)

    # BUG 2: forgot to divide annual_rate_pct by 100 (treats 6.0% as 600%!)
    monthly_rate = annual_rate_pct / 12.0
    balance = 0.0
    months = 0
    while balance < target_amount:
        balance = balance * (1.0 + monthly_rate) + monthly_deposit
        months += 1
        if months > 12000:
            break
    return months
