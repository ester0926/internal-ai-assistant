"""登入與密碼：PBKDF2-SHA256＋隨機 salt，密碼不存明碼。"""
import hashlib
import hmac
import secrets

from . import config
from .db import Database, now

ITERATIONS = 200_000


def hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), ITERATIONS).hex()


def create_user(db: Database, username: str, password: str, role: str, display_name: str = ""):
    if role not in config.ROLES:
        raise ValueError(f"未知的角色：{role}")
    if len(password) < 6:
        raise ValueError("密碼至少 6 碼")
    salt = secrets.token_hex(16)
    db.execute("INSERT OR REPLACE INTO users VALUES (?,?,?,?,?,?)",
               (username, display_name or username, role, hash_password(password, salt), salt, now()))


def authenticate(db: Database, username: str, password: str):
    """成功回傳 {username, display_name, role}；失敗回傳 None。成功和失敗都寫進稽核紀錄。"""
    row = db.one("SELECT * FROM users WHERE username = ?", (username,))
    ok = bool(row) and hmac.compare_digest(hash_password(password, row["salt"]), row["pw_hash"])
    db.audit(username, "login_success" if ok else "login_failed")
    if not ok:
        return None
    return {"username": row["username"], "display_name": row["display_name"], "role": row["role"]}
