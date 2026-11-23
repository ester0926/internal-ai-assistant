import pytest

from assistant.tools import (ToolError, approval_chain, cancel_draft, confirm_draft, execute, parse_amount, validate)
from conftest import audit_events

PURCHASE = {"type": "採購申請", "title": "示波器探棒", "description": "量測 NX-200 訊號用", "amount": "80,000"}


def test_unknown_tool_is_rejected(db, users):
    with pytest.raises(ToolError):
        validate("delete_all_tickets", {}, users["carol"], db)


def test_identity_arguments_are_dropped_and_logged(db, users):
    clean = validate("search_docs", {"query": "NX-200", "role": "admin", "user": "alice"}, users["carol"], db)
    assert clean == {"query": "NX-200"}
    assert audit_events(db, "identity_arg_dropped")[0]["keys"] == ["role", "user"]


def test_ticket_validation(db, users):
    assert validate("create_ticket", PURCHASE, users["alice"], db)["amount"] == 80000
    with pytest.raises(ToolError):
        validate("create_ticket", {**PURCHASE, "amount": None}, users["alice"], db)      # 採購必填金額
    with pytest.raises(ToolError):
        validate("create_ticket", {**PURCHASE, "type": "我要加薪"}, users["alice"], db)
    with pytest.raises(ToolError):
        validate("create_ticket", {**PURCHASE, "title": ""}, users["alice"], db)
    with pytest.raises(ToolError):
        validate("create_ticket", {**PURCHASE, "amount": "很多"}, users["alice"], db)
    with pytest.raises(ToolError):
        validate("search_docs", {"query": " "}, users["alice"], db)
    assert validate("search_docs", '{"query": "特休"}', users["alice"], db) == {"query": "特休"}   # JSON 字串也接受


@pytest.mark.parametrize("amount, chain", [
    (49_999, ["直屬主管"]),
    (50_000, ["直屬主管", "處長"]),
    (299_999, ["直屬主管", "處長"]),
    (300_000, ["直屬主管", "處長", "總經理"]),
])
def test_approval_chain_follows_policy(amount, chain):
    assert approval_chain("採購申請", amount) == chain


def make_draft(db, kb, user):
    args = validate("create_ticket", PURCHASE, user, db)
    return execute("create_ticket", args, user, kb, db)["draft"]


def test_create_ticket_only_creates_a_draft(db, kb, users):
    draft = make_draft(db, kb, users["alice"])
    assert draft["status"] == "pending" and draft["approvers"] == ["直屬主管", "處長"]
    assert db.all("SELECT * FROM tickets") == []                  # 還沒有正式工單


def test_human_confirmation_creates_ticket_once(db, kb, users):
    draft = make_draft(db, kb, users["alice"])
    out = confirm_draft(db, draft["id"], users["alice"])
    assert db.one("SELECT * FROM tickets WHERE id = ?", (out["ticket_id"],))["status"] == "待簽核"
    with pytest.raises(ToolError):
        confirm_draft(db, draft["id"], users["alice"])          # 連按兩次不會送出兩張
    assert len(db.all("SELECT * FROM tickets")) == 1


def test_cannot_confirm_someone_elses_draft(db, kb, users):
    draft = make_draft(db, kb, users["alice"])
    with pytest.raises(PermissionError):
        confirm_draft(db, draft["id"], users["carol"])
    assert audit_events(db, "confirm_denied")[0]["username"] == "carol"
    assert db.all("SELECT * FROM tickets") == []


def test_cancelled_draft_cannot_be_confirmed(db, kb, users):
    draft = make_draft(db, kb, users["alice"])
    cancel_draft(db, draft["id"], users["alice"])
    with pytest.raises(ToolError):
        confirm_draft(db, draft["id"], users["alice"])
    with pytest.raises(ToolError):
        confirm_draft(db, 9999, users["alice"])


def test_search_and_list_are_logged(db, kb, users):
    execute("search_docs", {"query": "VPN"}, users["carol"], kb, db)
    execute("list_my_tickets", {}, users["carol"], kb, db)
    assert audit_events(db, "search")[0]["query"] == "VPN"
    assert audit_events(db, "list_tickets")[0]["count"] == 0


@pytest.mark.parametrize("raw, expected", [
    (80000, 80000), ("80,000", 80000), ("8萬", 80000), ("8 萬元", 80000), ("1.5萬", 15000), ("NT$ 12,500", 12500),
])
def test_parse_amount_accepts_common_formats(raw, expected):
    assert parse_amount(raw) == expected


@pytest.mark.parametrize("raw", ["很多", "八萬", "1.5", 80000.5, True, "-5000"])
def test_parse_amount_rejects_ambiguous_values(raw):
    with pytest.raises(ToolError):
        parse_amount(raw)
