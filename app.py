"""Streamlit 介面：登入 → 對話（附出處）→ 草稿確認（human-in-the-loop）→ 稽核紀錄。

    streamlit run app.py
"""
import json

import streamlit as st

from assistant import config
from assistant.agent import Agent
from assistant.auth import authenticate
from assistant.db import Database
from assistant.kb import KnowledgeBase
from assistant.llm import GeminiError, OllamaError, make_client
from assistant.tools import ToolError, cancel_draft, confirm_draft, get_draft

st.set_page_config(page_title="內部 AI 助理", page_icon="🗂️", layout="wide")


@st.cache_resource
def resources():
    db = Database(config.DB_PATH)
    llm = make_client()          # LLM_PROVIDER=gemini 時生成改用雲端 Gemini，embedding 仍在本地
    try:                         # 索引不存在或文件有改動就自動（增量）重建：只重算改到的段落
        kb = KnowledgeBase.load_or_build(llm)
    except (OllamaError, GeminiError):
        kb = None
    return db, llm, kb


db, llm, kb = resources()
ss = st.session_state
ss.setdefault("user", None)
ss.setdefault("messages", [])

# ------------------------------------------------------------------ 登入
if not ss.user:
    st.title("🗂️ 內部 AI 助理")
    st.caption("示範專案：虛構公司「北辰微電子」｜RAG 知識庫＋工具呼叫＋人工確認＋權限控管")
    with st.form("login"):
        username = st.text_input("帳號")
        password = st.text_input("密碼", type="password")
        if st.form_submit_button("登入", type="primary"):
            user = authenticate(db, username.strip(), password)
            if user:
                ss.user, ss.messages = user, []
                st.rerun()
            st.error("帳號或密碼錯誤")
    st.info("示範帳號（密碼都是 demo1234）：alice＝研發、bob＝品保、carol＝一般員工、admin＝管理者。"
            "用不同帳號問同一個問題，可以看到權限控管的效果。")
    st.stop()

user = ss.user
if kb is None:
    st.error("連不到 Ollama，無法建立知識庫索引。請確認 Ollama 已啟動，並已 ollama pull bge-m3")
    st.stop()

# ------------------------------------------------------------------ 側邊欄
with st.sidebar:
    st.markdown(f"**{user['display_name']}**　角色：{config.ROLE_NAMES[user['role']]}")
    visible_docs = sorted({c.doc_id + " " + c.title for c in kb.visible(user["role"])})
    with st.expander(f"我看得到的文件（{len(visible_docs)}）"):
        st.write("\n".join(f"- {d}" for d in visible_docs))
    if kb.is_stale():
        st.warning("文件有更新：重新整理頁面就會自動增量重建索引")
        resources.clear()
    st.markdown("**我的工單**")
    tickets = db.all("SELECT id, type, title, status, approvers FROM tickets WHERE username = ? ORDER BY id DESC",
                     (user["username"],))
    for t in tickets[:8]:
        st.caption(f"#{t['id']}｜{t['type']}｜{t['title']}｜{t['status']}（{' → '.join(json.loads(t['approvers']))}）")
    if not tickets:
        st.caption("還沒有工單")
    if st.button("登出"):
        db.audit(user["username"], "logout")
        ss.user, ss.messages = None, []
        st.rerun()
    where = "Gemini，雲端" if config.LLM_PROVIDER == "gemini" else "Ollama，本地"
    st.caption(f"模型：{llm.chat_model}（{where}）｜Embedding：{config.EMBED_MODEL}（本地）")

tabs = st.tabs(["💬 助理", "📜 稽核紀錄"] if user["role"] == "admin" else ["💬 助理"])


def render_result(r, idx):
    draft = r.get("draft")
    pending = draft and (get_draft(db, draft["id"]) or draft)["status"] == "pending"
    if not draft or pending:                  # 草稿處理完後，「請確認」的提示就不再顯示
        st.markdown(r["answer"])
    cites = r.get("citations") or []
    best = max((c.get("support", 0) for c in cites), default=0)
    if best >= 0.3:                           # 小模型常不標 [編號]，由程式補上主要依據
        top = next(c for c in cites if c.get("support", 0) == best)
        st.caption(f"📎 主要依據：[{top['n']}] {top['citation']}")
    if draft:
        render_draft(draft, idx)
    if r.get("tickets"):
        st.dataframe([{k: t[k] for k in ("id", "type", "title", "status")} for t in r["tickets"]], hide_index=True)
    if cites:
        with st.expander("出處（★＝回答主要依據，依字面重疊估計；✓＝回答有標註編號）"):
            for c in cites:
                mark = ("✓ " if c.get("cited") else "") + ("★ " if c.get("support", 0) == best and best >= 0.3 else "")
                st.markdown(f"**{mark}[{c['n']}] {c['citation']}**　重疊 {c.get('support', 0):.0%}")
                st.caption(c["text"])
    if r.get("trace") or r.get("fallback"):
        with st.expander("Agent 執行過程"):
            for line in r.get("trace", []):
                st.text(line)
            if r.get("fallback"):
                st.text(f"退路：{r['fallback']}")
            checks, ms = r.get("checks") or {}, r.get("timings") or {}
            if checks:
                st.text(f"依據檢查：支持率 {checks.get('support', 0):.0%}"
                        + ("，已改寫查詢重試" if checks.get("retried") else "，不需重試"))
            if ms:
                st.caption("耗時（毫秒）：" + "｜".join(f"{k} {v}" for k, v in ms.items()))
    render_feedback(r, idx)


def render_feedback(r, idx):
    """讚／倒讚寫進稽核紀錄：上線後用來發現品質變差、累積新的評估題目。"""
    if not r.get("question") or r["answer"].startswith("⚠️"):
        return
    if r.get("feedback"):
        st.caption("已回饋：" + ("👍 有幫助" if r["feedback"] == "up" else "👎 沒幫助（已記錄，會用來改進）"))
        return
    c1, c2, _ = st.columns([1, 1, 10])
    for col, rating, label in ((c1, "up", "👍"), (c2, "down", "👎")):
        if col.button(label, key=f"fb-{rating}-{idx}", help="有幫助" if rating == "up" else "沒幫助"):
            checks = r.get("checks") or {}
            db.feedback(user["username"], rating, r["question"], r["answer"],
                        citations=[c["citation"] for c in r.get("citations") or []][:4],
                        support=checks.get("support"), standalone=checks.get("standalone"))
            ss.messages[idx]["result"]["feedback"] = rating
            st.rerun()


def render_draft(draft, idx):
    current = get_draft(db, draft["id"]) or draft
    with st.container(border=True):
        st.markdown(f"**📝 工單草稿 #{draft['id']}（{ {'pending': '待確認', 'confirmed': '已送出', 'cancelled': '已取消'}[current['status']] }）**")
        st.markdown(f"- 類型：{draft['type']}\n- 標題：{draft['title']}\n- 內容：{draft['description']}"
                    + (f"\n- 金額：{draft['amount']:,} 元" if draft.get("amount") else "")
                    + f"\n- 簽核流程：{' → '.join(draft['approvers'])}（依公司規定由系統計算）")
        if current["status"] == "confirmed":
            t = db.one("SELECT id, status FROM tickets WHERE draft_id = ?", (draft["id"],))
            st.success(f"✅ 已送出工單 #{t['id']}，目前狀態：{t['status']}" if t else "✅ 已送出")
        elif current["status"] == "cancelled":
            st.info("已取消，這張草稿不會送出。")
        else:
            c1, c2 = st.columns(2)
            if c1.button("✅ 確認送出", key=f"ok{idx}-{draft['id']}", type="primary"):
                try:
                    confirm_draft(db, draft["id"], user)
                except (ToolError, PermissionError) as e:
                    st.error(str(e))
                st.rerun()
            if c2.button("取消", key=f"no{idx}-{draft['id']}"):
                try:
                    cancel_draft(db, draft["id"], user)
                except (ToolError, PermissionError) as e:
                    st.error(str(e))
                st.rerun()


with tabs[0]:
    st.subheader("問公司規定、SOP、產品資料，或請我幫你開單")
    st.caption("例：特休怎麼算？｜HTOL 的測試條件？｜NX-200 的 0x14 暫存器做什麼？｜幫我申請採購示波器探棒 8 萬元")
    for i, m in enumerate(ss.messages):
        with st.chat_message(m["role"]):
            if m["role"] == "user":
                st.markdown(m["content"])
            else:
                render_result(m["result"], i)
    q = st.chat_input("輸入問題或需求")
    if q:
        history = [{"role": m["role"], "content": m["content"] if m["role"] == "user" else m["result"]["answer"]}
                   for m in ss.messages]
        ss.messages.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            status, box = st.empty(), st.empty()
            status.caption("⏳ 理解問題中…")
            agent = Agent(llm, kb, db,
                          on_token=lambda t: box.markdown(t + " ▌"),          # 串流：邊生成邊顯示
                          on_status=lambda text: status.caption(f"⏳ {text}"))
            try:
                r = agent.run(user, q, history)
                result = {"answer": r.answer, "citations": r.citations, "draft": r.draft,
                          "tickets": r.tickets, "trace": r.trace, "fallback": r.fallback,
                          "checks": r.checks, "timings": r.timings, "question": q}
            except (OllamaError, GeminiError) as e:
                result = {"answer": f"⚠️ {e}"}
        ss.messages.append({"role": "assistant", "content": result["answer"], "result": result})
        st.rerun()

if user["role"] == "admin":
    with tabs[1]:
        st.subheader("使用者回饋")
        fb = db.feedback_summary()
        c1, c2, c3 = st.columns(3)
        c1.metric("回饋數", fb["total"])
        c2.metric("👍 有幫助", fb["up"])
        c3.metric("👎 沒幫助", fb["down"])
        if fb["recent_down"]:
            st.caption("最近的 👎：可以檢查原因，並加進評估集")
            st.dataframe([{"時間": d["ts"], "使用者": d["username"], "問題": d["question"], "回答": d["answer"][:120],
                           "出處": "、".join(d.get("citations") or [])} for d in fb["recent_down"]],
                         hide_index=True, use_container_width=True)
        st.subheader("稽核紀錄：誰、什麼時候、查了什麼、做了什麼")
        rows = db.audit_log(300)
        st.dataframe([{"時間": r["ts"], "使用者": r["username"], "事件": r["event"], "內容": r["detail"]} for r in rows],
                     hide_index=True, use_container_width=True)
