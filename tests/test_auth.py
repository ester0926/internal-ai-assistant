from assistant.auth import authenticate, create_user, hash_password
from conftest import audit_events
import pytest


def test_login_success_and_failure(db):
    assert authenticate(db, "alice", "demo1234")["role"] == "rd"
    assert authenticate(db, "alice", "wrong") is None
    assert authenticate(db, "nobody", "demo1234") is None
    events = [r["event"] for r in db.all("SELECT event FROM audit ORDER BY id")]
    assert events == ["login_success", "login_failed", "login_failed"]


def test_password_is_not_stored_in_plain_text(db):
    row = db.one("SELECT * FROM users WHERE username = 'alice'")
    assert "demo1234" not in row["pw_hash"]
    assert row["pw_hash"] == hash_password("demo1234", row["salt"])
    other = db.one("SELECT * FROM users WHERE username = 'bob'")
    assert row["salt"] != other["salt"] and row["pw_hash"] != other["pw_hash"]   # 每人不同 salt


def test_create_user_validation(db):
    with pytest.raises(ValueError):
        create_user(db, "eve", "demo1234", "superuser")
    with pytest.raises(ValueError):
        create_user(db, "eve", "123", "employee")
