"""測試不需要 Ollama：用假的 embedding 與假的 LLM，專注驗證程式層的規則（權限、驗證、人工確認）。"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assistant import config  # noqa: E402
from assistant.auth import create_user  # noqa: E402
from assistant.db import Database  # noqa: E402
from assistant.kb import KnowledgeBase  # noqa: E402
from assistant.text import tokenize  # noqa: E402


class FakeEmbedder:
    """把 token 雜湊到 512 維的詞袋向量：同樣的字詞 → 相近的向量，足以測試流程。"""
    embed_model = "fake"

    def embed(self, texts):
        out = []
        for t in texts:
            v = np.zeros(512, dtype=np.float32)
            for tok in tokenize(t):
                v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 512] += 1
            out.append(v.tolist())
        return out


class FakeLLM(FakeEmbedder):
    """依序回傳預先排好的回覆；沒排的就回一段固定答案。記錄收到的訊息供檢查。"""

    def __init__(self, replies=None):
        self.replies, self.calls = list(replies or []), []

    def chat(self, messages, tools=None, json_mode=False, temperature=0.1):
        self.calls.append({"messages": messages, "tools": bool(tools), "json_mode": json_mode})
        if self.replies:
            return self.replies.pop(0)
        return {"role": "assistant", "content": "根據資料回答 [1]。"}


def tool_call(name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]}


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "test.db")
    for name, role in (("alice", "rd"), ("bob", "qa"), ("carol", "employee"), ("admin", "admin")):
        create_user(d, name, "demo1234", role, name)
    return d


@pytest.fixture
def kb(tmp_path):
    return KnowledgeBase.build(FakeEmbedder(), docs_dir=config.DOCS_DIR, index_dir=tmp_path / "index")


@pytest.fixture
def users():
    return {n: {"username": n, "display_name": n, "role": r}
            for n, r in (("alice", "rd"), ("bob", "qa"), ("carol", "employee"), ("admin", "admin"))}


def audit_events(db, event):
    return [json.loads(r["detail"] or "{}") | {"username": r["username"]}
            for r in db.all("SELECT * FROM audit WHERE event = ? ORDER BY id", (event,))]
