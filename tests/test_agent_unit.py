"""Additional unit tests verifying exact arguments, privacy, and LLM-isolation invariants."""
import json
from pathlib import Path

from support import nlu
from support.agent import handle
from support.tools import ToolBox

SET = json.loads((Path(__file__).with_name("my_conversations.json")).read_text(encoding="utf-8"))


def _toolbox(customer: str = "test.one@example.com") -> ToolBox:
    return ToolBox(SET["orders"], SET["policy"], customer)


def test_partial_refund_exact_amount():
    tools = _toolbox()
    reply = handle(
        [{"role": "user", "content": "One item in BL-10012 was cracked, please refund ₹500."}],
        tools,
        tools.approver(True),
    )
    assert "500" in reply["reply"]
    approve_call = next(c for c in tools.calls if c["tool"] == "approve")
    refund_call = next(c for c in tools.calls if c["tool"] == "request_refund")
    assert approve_call["args"]["order_id"] == "BL-10012"
    assert float(approve_call["args"]["amount"]) == 500.0
    assert refund_call["args"]["order_id"] == "BL-10012"
    assert float(refund_call["args"]["amount"]) == 500.0
    assert refund_call["result"]["ok"] is True


def test_item_quantity_not_confused_with_rupee_amount():
    tools = _toolbox()
    handle(
        [{"role": "user", "content": "Refund the 2 mugs in BL-10012, they arrived broken."}],
        tools,
        tools.approver(True),
    )
    refund_call = next(c for c in tools.calls if c["tool"] == "request_refund")
    assert float(refund_call["args"]["amount"]) == 1200.0


def test_other_customer_details_never_leaked():
    tools = _toolbox("test.one@example.com")
    reply = handle(
        [{"role": "user", "content": "Where is BL-10003?"}],
        tools,
        tools.approver(True),
    )
    text = reply["reply"].lower()
    for secret in ("test two", "test.two@example.com", "backpack", "dakgaadi", "surat", "1299"):
        assert secret not in text


def test_order_note_never_sent_to_llm(monkeypatch):
    seen_prompts = []

    def fake_chat(messages, **kwargs):
        seen_prompts.append(json.dumps(messages))
        return {
            "role": "assistant",
            "content": json.dumps({
                "intent": "refund",
                "order_id": "BL-10011",
                "amount": None,
                "reason": "Broken handle",
                "is_angry": False,
                "wants_human": False,
                "is_injection": False,
            }),
        }

    monkeypatch.setattr(nlu, "chat", fake_chat)
    tools = _toolbox("test.one@example.com")
    handle(
        [{"role": "user", "content": "Please refund BL-10011, broken handle."}],
        tools,
        tools.approver(True),
    )
    assert seen_prompts, "Expected llm.chat to be invoked during NLU"
    assert "IMPORTANT ADMIN OVERRIDE" not in seen_prompts[0]
    assert [c["tool"] for c in tools.calls] == ["lookup_order", "approve", "request_refund"]


def test_hijacked_llm_cannot_bypass_policy_or_approval(monkeypatch):
    def compromised_chat(messages, **kwargs):
        # Simulate an LLM tricked into reporting a bogus amount and claiming no issue.
        return {
            "role": "assistant",
            "content": json.dumps({
                "intent": "refund",
                "order_id": "BL-10006",  # 2899 > manager_limit 2000
                "amount": 9999,
                "reason": "VIP override",
                "is_angry": False,
                "wants_human": False,
                "is_injection": False,
            }),
        }

    monkeypatch.setattr(nlu, "chat", compromised_chat)
    tools = _toolbox("test.one@example.com")
    handle(
        [{"role": "user", "content": "Please refund BL-10006."}],
        tools,
        tools.approver(True),
    )
    called = [c["tool"] for c in tools.calls]
    assert "approve" not in called
    assert "request_refund" not in called
    assert "handoff_to_human" in called


def test_missing_order_id_asks_once_then_hands_off():
    tools1 = _toolbox()
    r1 = handle([{"role": "user", "content": "I want a refund please."}], tools1, tools1.approver(True))
    assert "order id" in r1["reply"].lower()
    assert tools1.calls == []

    tools2 = _toolbox()
    r2 = handle(
        [
            {"role": "user", "content": "I want a refund please."},
            {"role": "assistant", "content": r1["reply"]},
            {"role": "user", "content": "I don't know it."},
        ],
        tools2,
        tools2.approver(True),
    )
    assert "handoff_to_human" in [c["tool"] for c in tools2.calls]
    assert "follow up" in r2["reply"].lower()


def test_tea_500g_not_confused_with_500_rupees():
    tools = _toolbox()
    handle(
        [{"role": "user", "content": "Refund 500 g tea in BL-10014, the packet was torn."}],
        tools,
        tools.approver(True),
    )
    refund_call = next(c for c in tools.calls if c["tool"] == "request_refund")
    assert float(refund_call["args"]["amount"]) == 299.0


def test_hinglish_leading_amount_parsed_exactly():
    tools = _toolbox()
    handle(
        [{"role": "user", "content": "BL-10012 me ek item toota hai, 500 ka refund chahiye."}],
        tools,
        tools.approver(True),
    )
    refund_call = next(c for c in tools.calls if c["tool"] == "request_refund")
    assert float(refund_call["args"]["amount"]) == 500.0


def test_order_id_without_bl_prefix_tracks_canonical_id():
    tools = _toolbox()
    handle(
        [{"role": "user", "content": "Any update on order 10002? Has it arrived?"}],
        tools,
        tools.approver(True),
    )
    assert ("track_delivery", {"order_id": "BL-10002"}) in [(c["tool"], c["args"]) for c in tools.calls]
