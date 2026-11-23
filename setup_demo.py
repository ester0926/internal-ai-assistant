"""初始化示範環境：建立示範帳號、建立知識庫索引。

    python setup_demo.py            # 帳號＋索引（需要 Ollama 與 bge-m3）
    python setup_demo.py --users    # 只建帳號
"""
import sys

from assistant import config
from assistant.auth import create_user
from assistant.db import Database
from assistant.kb import KnowledgeBase
from assistant.llm import OllamaClient

DEMO_USERS = [  # (帳號, 密碼, 角色, 顯示名稱) —— 示範用密碼，正式環境請改接公司 SSO
    ("alice", "demo1234", "rd", "Alice（研發）"),
    ("bob", "demo1234", "qa", "Bob（品保）"),
    ("carol", "demo1234", "employee", "Carol（業務）"),
    ("admin", "demo1234", "admin", "Admin（管理者）"),
]

if __name__ == "__main__":
    db = Database(config.DB_PATH)
    for u in DEMO_USERS:
        create_user(db, *u)
    print(f"已建立 {len(DEMO_USERS)} 個示範帳號 → {config.DB_PATH}")
    if "--users" not in sys.argv:
        kb = KnowledgeBase.build(OllamaClient())
        print(f"已建立索引：{len(kb.chunks)} 個小塊、{len(kb.sections)} 個小節"
              f"（本次新算 {kb.embedded_now} 個 embedding，其餘用快取）→ {config.INDEX_DIR}")
