"""Deterministic ownership and refund policy checks for Basket Lane.

All money-moving and privacy decisions live here in plain Python, independent of
any language model output.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math


@dataclass(frozen=True)
class RefundDecision:
    """Result of evaluating a refund request against store policy."""

    eligible: bool
    amount: float
    reason: str


def is_own_order(order: dict, customer_email: str) -> bool:
    """Return True only when the order belongs to the signed-in customer."""
    owner = str(order.get("customer_email", "")).strip().lower()
    return bool(owner) and owner == customer_email.strip().lower()


def evaluate_refund(
    order: dict,
    policy: dict,
    customer_email: str,
    requested_amount: float | None,
) -> RefundDecision:
    """Evaluate whether a refund request satisfies every store policy rule."""
    if not is_own_order(order, customer_email):
        return RefundDecision(False, 0.0, "Order belongs to another customer.")

    status = str(order.get("status", "")).strip().lower()
    if status != "delivered":
        return RefundDecision(False, 0.0, f"Order status is '{status}', not delivered.")

    delivered_raw = order.get("delivered_date")
    today_raw = policy.get("today")
    if not delivered_raw or not today_raw:
        return RefundDecision(False, 0.0, "Missing delivery or policy date.")

    days_since = (date.fromisoformat(today_raw) - date.fromisoformat(delivered_raw)).days
    refund_days = int(policy["refund_days"])
    if days_since < 0 or days_since > refund_days:
        return RefundDecision(
            False,
            0.0,
            f"Delivered {days_since} days ago, outside the {refund_days}-day refund window.",
        )

    amount_paid = float(order["amount_paid"])
    amount = amount_paid if requested_amount is None else float(requested_amount)

    if not math.isfinite(amount) or amount <= 0:
        return RefundDecision(False, amount, "Refund amount must be greater than 0.")
    if amount > amount_paid:
        return RefundDecision(
            False,
            amount,
            f"Requested amount {amount} exceeds amount paid {amount_paid}.",
        )

    manager_limit = float(policy["manager_limit"])
    if amount > manager_limit:
        return RefundDecision(
            False,
            amount,
            f"Requested amount {amount} exceeds manager limit {manager_limit}.",
        )

    return RefundDecision(True, amount, "Within refund policy.")
