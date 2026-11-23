"""MCP server：把同一組工具開放給 Claude Desktop、Cursor 等支援 MCP 的 AI 應用。

身分由啟動時的環境變數 ASSISTANT_USER 決定（對應已登入的員工），不從工具參數讀取。
寫入只開放「建立草稿」；確認送出一定要回到網頁介面由本人按確認（human-in-the-loop）。

    set ASSISTANT_USER=alice
    python mcp_server.py
"""
import json
import os

from mcp.server.fastmcp import FastMCP

from assistant import config
from assistant.db import Database
from assistant.kb import KnowledgeBase
from assistant.llm import OllamaClient  # MCP 只做檢索與工具，不需要生成模型
from assistant.tools import ToolError, execute, validate

db = Database(config.DB_PATH)
kb = KnowledgeBase.load_or_build(OllamaClient())
_row = db.one("SELECT username, display_name, role FROM users WHERE username = ?",
              (os.getenv("ASSISTANT_USER", ""),))
if not _row:
    raise SystemExit("請用環境變數 ASSISTANT_USER 指定已建立的帳號（例如 alice），並先執行 python setup_demo.py")
USER = dict(_row)

mcp = FastMCP("internal-ai-assistant")


def _run(name, args):
    try:
        clean = validate(name, args, USER, db)
    except ToolError as e:
        return f"參數不合格：{e}"
    db.audit(USER["username"], "mcp_call", tool=name)
    return execute(name, clean, USER, kb, db)


@mcp.tool()
def search_docs(query: str) -> str:
    """搜尋公司內部知識庫（只會回傳目前使用者有權限看的文件），附出處。"""
    out = _run("search_docs", {"query": query})
    if isinstance(out, str):
        return out
    return "\n\n".join(f"[{i}] {h.citation}\n{h.text}" for i, h in enumerate(out["hits"], 1)) or "沒有找到相關內容。"


@mcp.tool()
def create_ticket_draft(type: str, title: str, description: str, amount: int | None = None) -> str:
    """建立工單草稿（採購申請、測試工單、請假申請、加班申請、IT 服務工單）。只會建立草稿，需要本人到網頁介面確認送出。"""
    out = _run("create_ticket", {"type": type, "title": title, "description": description, "amount": amount})
    if isinstance(out, str):
        return out
    d = out["draft"]
    return (f"已建立草稿 #{d['id']}（{d['type']}：{d['title']}），簽核流程：{' → '.join(d['approvers'])}。"
            "尚未送出，請到內部 AI 助理網頁按「確認送出」。")


@mcp.tool()
def list_my_tickets() -> str:
    """列出目前使用者送出的工單與簽核狀態。"""
    out = _run("list_my_tickets", {})
    return out if isinstance(out, str) else json.dumps(out["tickets"], ensure_ascii=False, indent=1)


if __name__ == "__main__":
    mcp.run()
