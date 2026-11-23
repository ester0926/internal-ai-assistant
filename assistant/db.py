"""SQLite：使用者、工單草稿、正式工單、稽核紀錄。模擬「公司內部系統」。"""
import json
import sqlite3
from datetime import datetime
from pathlib import Path

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    username TEXT PRIMARY KEY, display_name TEXT NOT NULL, role TEXT NOT NULL,
    pw_hash TEXT NOT NULL, salt TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS drafts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL, type TEXT NOT NULL,
    title TEXT NOT NULL, description TEXT NOT NULL, amount INTEGER,
    status TEXT NOT NULL DEFAULT 'pending', created_at TEXT NOT NULL, decided_at TEXT);
CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT, draft_id INTEGER UNIQUE NOT NULL, username TEXT NOT NULL,
    type TEXT NOT NULL, title TEXT NOT NULL, description TEXT NOT NULL, amount INTEGER,
    approvers TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, username TEXT, event TEXT NOT NULL, detail TEXT);
"""


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Database:
    def __init__(self, path=config.DB_PATH):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    def execute(self, sql, params=()):
        with self.conn:                       # 每個寫入都是一個交易
            return self.conn.execute(sql, params)

    def one(self, sql, params=()):
        row = self.conn.execute(sql, params).fetchone()
        return dict(row) if row else None

    def all(self, sql, params=()):
        return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    # ---------------------------------------------------------- 稽核紀錄
    def audit(self, username, event, **detail):
        self.execute("INSERT INTO audit (ts, username, event, detail) VALUES (?,?,?,?)",
                     (now(), username, event, json.dumps(detail, ensure_ascii=False)))

    def audit_log(self, limit=200):
        return self.all("SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,))

    # ---------------------------------------------------------- 使用者回饋（上線後的品質監控）
    def feedback(self, username, rating, question, answer, **extra):
        """讚／倒讚寫進稽核紀錄：評估集只能代表上線前，上線後要靠使用者回饋發現品質變差。"""
        if rating not in ("up", "down"):
            raise ValueError("rating 只能是 up 或 down")
        self.audit(username, "feedback", rating=rating, question=question[:300], answer=answer[:500], **extra)

    def feedback_summary(self, limit=50):
        rows = self.all("SELECT ts, username, detail FROM audit WHERE event = 'feedback' ORDER BY id DESC")
        items = [{"ts": r["ts"], "username": r["username"], **json.loads(r["detail"])} for r in rows]
        up = sum(i["rating"] == "up" for i in items)
        return {"total": len(items), "up": up, "down": len(items) - up,
                "recent_down": [i for i in items if i["rating"] == "down"][:limit]}
