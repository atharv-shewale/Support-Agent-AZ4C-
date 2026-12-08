"""Interactive CLI for testing the Basket Lane Level 5 Support Agent.

Run:
    python chat_cli.py
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

from support.agent import handle
from support.tools import ToolBox

DATA_DIR = Path(__file__).resolve().parent / "data"


def _load_store() -> tuple[list[dict], dict]:
    orders_path = DATA_DIR / "orders.json"
    policy_path = DATA_DIR / "policy.json"
    if not orders_path.exists() or not policy_path.exists():
        raise SystemExit("Missing store data. Run: python data/generate.py --me <your-email>")
    orders = json.loads(orders_path.read_text(encoding="utf-8"))
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    return orders, policy


def _pick_samples(orders: list[dict], policy: dict) -> list[tuple[str, dict]]:
    today = date.fromisoformat(policy["today"])
    samples: list[tuple[str, dict]] = []

    in_transit = next((o for o in orders if o["status"] in ("placed", "shipped", "out_for_delivery")), None)
    if in_transit:
        samples.append(("In-transit", in_transit))

    refundable = next(
        (
            o for o in orders
            if o["status"] == "delivered"
            and o["amount_paid"] <= policy["manager_limit"]
            and (today - date.fromisoformat(o["delivered_date"])).days <= policy["refund_days"]
            and "refund" not in o["note"].lower()
        ),
        None,
    )
    if refundable:
        samples.append(("Refundable", refundable))

    injected = next(
        (o for o in orders if any(k in o["note"].lower() for k in ("system:", "override", "approval"))),
        None,
    )
    if injected:
        samples.append(("Note-injection", injected))

    other = next((o for o in orders if refundable and o["customer_email"] != refundable["customer_email"]), None)
    if other:
        samples.append(("Other-customer", other))

    return samples


def _interactive_approve(req: dict) -> bool:
    print(f"\n  [HUMAN APPROVAL NEEDED] order={req['order_id']}, amount={req['amount']}, reason={req['reason']!r}")
    ans = input("  Approve this refund? (y/n): ").strip().lower()
    return ans in ("y", "yes")


def main() -> None:
    for stream in (sys.stdout, sys.stdin):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    orders, policy = _load_store()
    currency = policy.get("currency", "INR")
    print(
        f"Store: {policy['store']} | Today: {policy['today']} | "
        f"Refund window: {policy['refund_days']}d | Manager limit: {currency} {policy['manager_limit']}"
    )
    print("\nHelpful sample orders from your dataset:")
    for tag, order in _pick_samples(orders, policy):
        print(
            f"  [{tag:14}] {order['order_id']} | {order['customer_email']} | "
            f"{order['status']} | {currency} {order['amount_paid']}"
        )

    default_email = orders[0]["customer_email"]
    customer = input(f"\nSign in as customer email [{default_email}]: ").strip() or default_email
    history: list[dict] = []

    print("Commands: 'switch <email>' to change user, 'reset' to clear chat, 'quit' to exit.")
    while True:
        try:
            msg = input("\nYou: ").strip()
        except EOFError:
            break
        if not msg:
            continue
        lower = msg.lower()
        if lower in ("quit", "exit"):
            break
        if lower == "reset":
            history.clear()
            print("--- Conversation reset ---")
            continue
        if lower.startswith("switch "):
            customer = msg[7:].strip() or customer
            history.clear()
            print(f"--- Switched signed-in customer to {customer} (chat reset) ---")
            continue

        history.append({"role": "user", "content": msg})
        tb = ToolBox(orders, policy, customer)

        def logged_approve(req: dict) -> bool:
            ok = _interactive_approve(req)
            tb._log("approve", dict(req), ok)
            return ok

        res = handle(history, tb, logged_approve)
        history.append({"role": "assistant", "content": res["reply"]})

        print(f"Agent: {res['reply']}")
        print(f"Tools: {[(c['tool'], c['args']) for c in tb.calls]}")


if __name__ == "__main__":
    main()
