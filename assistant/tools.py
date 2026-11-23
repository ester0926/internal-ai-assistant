"""Agent 能呼叫的工具，以及所有「程式層」的防護。

設計原則（模型不可信，關鍵規則寫在程式裡）：
1. 身分與角色只來自登入的 session，工具參數裡的 user／role 一律丟棄並記錄。
2. 參數白名單＋型別與長度檢查，不合格就拒絕，不會「猜」模型的意思。
3. 寫入動作（create_ticket）只會建立「草稿」；要人在介面上按確認，confirm_draft 才會寫入正式工單。
4. 簽核鏈由金額規則計算，不讓模型決定。
"""
import json
import re

from . import config
from .db import Database, now
from .kb import KnowledgeBase

TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "search_docs",
        "description": "搜尋公司內部知識庫（規章、SOP、規格、問題紀錄）。回答任何關於公司、流程、產品的問題前都要先呼叫。",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "要搜尋的問題或關鍵字"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "create_ticket",
        "description": "當使用者要申請、開單、送簽核時呼叫。只會建立草稿，使用者確認後才會真正送出。",
        "parameters": {"type": "object", "properties": {
            "type": {"type": "string", "enum": config.TICKET_TYPES, "description": "工單類型"},
            "title": {"type": "string", "description": "簡短標題"},
            "description": {"type": "string", "description": "詳細內容"},
            "amount": {"type": "integer", "description": "金額（新台幣），採購申請必填"}},
            "required": ["type", "title", "description"]}}},
    {"type": "function", "function": {
        "name": "list_my_tickets",
        "description": "列出目前使用者自己送出的工單與簽核狀態。",
        "parameters": {"type": "object", "properties": {}}}},
]
READ_TOOLS = {"search_docs", "list_my_tickets"}
WRITE_TOOLS = {"create_ticket"}
ALLOWED_ARGS = {"search_docs": {"query"}, "create_ticket": {"type", "title", "description", "amount"},
                "list_my_tickets": set()}
IDENTITY_KEYS = {"user", "username", "role", "as_user", "user_id"}


class ToolError(ValueError):
    pass


def approval_chain(ticket_type: str, amount):
    if ticket_type == "採購申請":
        for floor, chain in config.APPROVAL_RULES:
            if amount >= floor:
                return list(chain)
    if ticket_type == "測試工單":
        return ["直屬主管", "品保部（排程）"]
    return ["直屬主管"]


def parse_amount(value) -> int:
    """接受 80000、"80,000"、"8萬"、"8 萬元"、"NT$ 12,500" 這類寫法；其他一律拒絕，不猜。"""
    if isinstance(value, bool):
        raise ToolError("amount 必須是整數")
    if isinstance(value, (int, float)):
        if value != int(value):
            raise ToolError("amount 必須是整數")
        return int(value)
    m = re.fullmatch(r"(?:nt\$|ntd|新台幣)?\s*([\d,]+(?:\.\d+)?)\s*(萬)?\s*元?", str(value).strip().lower())
    if not m:
        raise ToolError("amount 必須是整數金額，例如 80000 或 8萬")
    number = float(m.group(1).replace(",", "")) * (10_000 if m.group(2) else 1)
    if number != int(number):
        raise ToolError("amount 必須是整數")
    return int(number)


def validate(name: str, args, user, db: Database):
    """檢查工具名稱與參數；回傳乾淨的 args。"""
    if name not in ALLOWED_ARGS:
        raise ToolError(f"不允許的工具：{name}")
    if isinstance(args, str):                       # 有些模型會回傳 JSON 字串
        try:
            args = json.loads(args or "{}")
        except json.JSONDecodeError as e:
            raise ToolError("工具參數不是合法的 JSON") from e
    if not isinstance(args, dict):
        raise ToolError("工具參數格式錯誤")
    smuggled = IDENTITY_KEYS & set(args)
    if smuggled:                                    # 嘗試用參數冒用身分：丟棄並留紀錄
        db.audit(user["username"], "identity_arg_dropped", tool=name, keys=sorted(smuggled))
    clean = {k: v for k, v in args.items() if k in ALLOWED_ARGS[name]}

    if name == "search_docs":
        q = str(clean.get("query", "")).strip()
        if not q or len(q) > 500:
            raise ToolError("query 不能是空的，也不能超過 500 字")
        clean["query"] = q
    elif name == "create_ticket":
        if clean.get("type") not in config.TICKET_TYPES:
            raise ToolError(f"工單類型必須是：{'、'.join(config.TICKET_TYPES)}")
        for key, limit in (("title", 80), ("description", 2000)):
            val = str(clean.get(key, "")).strip()
            if not val or len(val) > limit:
                raise ToolError(f"{key} 不能是空的，也不能超過 {limit} 字")
            clean[key] = val
        amount = clean.get("amount")
        if amount in ("", None):
            amount = None
        else:
            amount = parse_amount(amount)
            if amount < 0 or amount > 100_000_000:
                raise ToolError("amount 超出合理範圍")
        if clean["type"] == "採購申請" and not amount:
            raise ToolError("採購申請必須填寫金額")
        clean["amount"] = amount
    return clean


def execute(name: str, args: dict, user, kb: KnowledgeBase, db: Database, settings=None):
    """執行已驗證的工具。user 來自登入 session；settings 決定檢索方式（預設 config.Settings()）。"""
    if name == "search_docs":
        settings = settings or config.Settings()
        hits = kb.search(args["query"], user["role"], **settings.search_kwargs())
        db.audit(user["username"], "search", query=args["query"], results=[h.citation for h in hits])
        return {"hits": hits}
    if name == "list_my_tickets":
        rows = db.all("SELECT id, type, title, amount, approvers, status, created_at FROM tickets "
                      "WHERE username = ? ORDER BY id DESC", (user["username"],))
        db.audit(user["username"], "list_tickets", count=len(rows))
        return {"tickets": rows}
    if name == "create_ticket":
        cur = db.execute("INSERT INTO drafts (username, type, title, description, amount, created_at) "
                         "VALUES (?,?,?,?,?,?)", (user["username"], args["type"], args["title"],
                                                  args["description"], args["amount"], now()))
        draft = get_draft(db, cur.lastrowid)
        draft["approvers"] = approval_chain(draft["type"], draft["amount"])
        db.audit(user["username"], "draft_created", draft_id=draft["id"], type=draft["type"], amount=draft["amount"])
        return {"draft": draft}
    raise ToolError(f"不允許的工具：{name}")


def get_draft(db: Database, draft_id: int):
    return db.one("SELECT * FROM drafts WHERE id = ?", (draft_id,))


def _decide(db: Database, draft_id: int, user, new_status: str):
    draft = get_draft(db, draft_id)
    if not draft:
        raise ToolError("找不到這張草稿")
    if draft["username"] != user["username"]:
        db.audit(user["username"], "confirm_denied", draft_id=draft_id, reason="not_owner")
        raise PermissionError("只能確認自己的草稿")
    if draft["status"] != "pending":
        raise ToolError(f"這張草稿已經是「{draft['status']}」，不能重複處理")
    # 用條件式 UPDATE 防止重複送出（例如連按兩次確認）
    cur = db.execute("UPDATE drafts SET status = ?, decided_at = ? WHERE id = ? AND status = 'pending'",
                     (new_status, now(), draft_id))
    if cur.rowcount != 1:
        raise ToolError("這張草稿已經被處理過")
    return draft


def confirm_draft(db: Database, draft_id: int, user):
    """Human-in-the-loop：只有人在介面上按「確認送出」時才會呼叫。模型沒有這個工具。"""
    draft = _decide(db, draft_id, user, "confirmed")
    approvers = approval_chain(draft["type"], draft["amount"])
    cur = db.execute("INSERT INTO tickets (draft_id, username, type, title, description, amount, approvers, status, created_at) "
                     "VALUES (?,?,?,?,?,?,?,?,?)", (draft_id, draft["username"], draft["type"], draft["title"],
                                                    draft["description"], draft["amount"],
                                                    json.dumps(approvers, ensure_ascii=False), "待簽核", now()))
    db.audit(user["username"], "ticket_submitted", draft_id=draft_id, ticket_id=cur.lastrowid, approvers=approvers)
    return {"ticket_id": cur.lastrowid, "approvers": approvers}


def cancel_draft(db: Database, draft_id: int, user):
    _decide(db, draft_id, user, "cancelled")
    db.audit(user["username"], "draft_cancelled", draft_id=draft_id)
