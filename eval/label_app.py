"""人工標註介面（RAG 精進③）：streamlit run eval/label_app.py

一次顯示一則回答，不顯示模型名稱、規則判斷與評審結果。標註會即時存到 eval/human/labels.jsonl，
可以分幾次做完；改過的標註會覆蓋同一則的舊標註。
"""
import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
from calibration import HUMAN, RUBRIC, load_jsonl, write_jsonl  # noqa: E402

ITEMS, LABELS = HUMAN / "items.jsonl", HUMAN / "labels.jsonl"

st.set_page_config(page_title="回答標註", layout="wide")
items = load_jsonl(ITEMS)
if not items:
    st.error("找不到 eval/human/items.jsonl。請先執行：python eval/calibration.py sample")
    st.stop()
labels = {r["item"]: r for r in load_jsonl(LABELS)}

with st.sidebar:
    st.header(f"進度 {len(labels)}／{len(items)}")
    st.progress(len(labels) / len(items))
    todo = [it["item"] for it in items if it["item"] not in labels]
    default = todo[0] if todo else items[0]["item"]
    ids = [it["item"] for it in items]
    pick = st.selectbox("回答編號（✓＝已標）", ids, index=ids.index(st.session_state.get("pick", default)),
                        format_func=lambda i: f"{i} {'✓' if i in labels else ''}")
    st.session_state["pick"] = pick
    with st.expander("評分規則", expanded=not labels):
        st.markdown(RUBRIC.replace("\n", "  \n"))

it = next(x for x in items if x["item"] == pick)
old = labels.get(pick, {})
st.subheader(f"{it['item']}｜{it['question']}")

left, right = st.columns([3, 2])
with left:
    st.markdown("**助理的回答**")
    st.info(it["answer"])
    st.markdown("**參考資料**（模型回答時看到的內容）")
    for n, c in enumerate(it["context"], 1):
        with st.expander(f"[{n}] {c['section']}", expanded=n == 1):
            st.text(c["text"] or "（無內容）")

with right:
    with st.form(f"form-{pick}"):
        st.markdown("**1. 重點有沒有答到**（依意思判斷，換句話說、錯字都算）")
        pts = [st.checkbox(f"{n}. {p}", value=(old.get("points") or [False] * len(it["points"]))[n - 1],
                           key=f"p-{pick}-{n}") for n, p in enumerate(it["points"], 1)]
        st.markdown("**2. 有沒有參考資料不支持的具體說法**")
        uns = st.radio("沒依據的內容", ["沒有", "有"], index=1 if old.get("unsupported") else 0,
                       horizontal=True, label_visibility="collapsed", key=f"u-{pick}")
        st.markdown("**3. 是不是拒答**（主要問題已回答、只補一句「未提到其他內容」不算）")
        ref = st.radio("拒答", ["不是", "是"], index=1 if old.get("refused") else 0,
                       horizontal=True, label_visibility="collapsed", key=f"r-{pick}")
        note = st.text_input("備註（選填）", value=old.get("note", ""), key=f"n-{pick}")
        if st.form_submit_button("儲存並跳到下一則", type="primary"):
            labels[pick] = {"item": pick, "points": pts, "unsupported": uns == "有", "refused": ref == "是",
                            "note": note}
            write_jsonl(LABELS, [labels[i] for i in ids if i in labels])
            rest = [i for i in ids if i not in labels]
            st.session_state["pick"] = rest[0] if rest else pick
            st.rerun()
if len(labels) == len(items):
    st.success("全部標完了。接著執行：python eval/calibration.py judge --judge=gemini")
