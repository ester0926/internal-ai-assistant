"""多輪追問改寫、串流顯示、使用者回饋。"""
import pytest

from assistant import config
from assistant.agent import Agent, is_followup
from conftest import FakeLLM, audit_events, tool_call

HISTORY = [{"role": "user", "content": "NX-200 的 0x14 暫存器是做什麼的？"},
           {"role": "assistant", "content": "NX-200 的 0x14 是 FIFO_CTRL [1]。"}]


def test_followup_detection():
    assert is_followup("那 NX-210 呢？", HISTORY)
    assert is_followup("它的 FIFO 有多大？", HISTORY)
    assert is_followup("如果是去新竹呢？", HISTORY)
    assert not is_followup("特休怎麼算？", HISTORY)            # 完整的新問題不改寫
    assert not is_followup("那 NX-210 呢？", [])                # 沒有前文


def test_followup_is_rewritten_and_used_for_search(db, kb, users):
    llm = FakeLLM([{"content": "NX-210 的 0x14 暫存器是做什麼的？"},          # 改寫
                   tool_call("search_docs", query="NX-210"),                    # 模型給的查詢漏了主題
                   {"content": "NX-210 的 0x14 是 GPIO_CTRL [1]。"}])
    r = Agent(llm, kb, db).run(users["alice"], "那 NX-210 呢？", HISTORY)
    assert r.checks["standalone"] == "NX-210 的 0x14 暫存器是做什麼的？"
    docs = {c["doc_id"] for c in r.citations}
    assert "RD-003" in docs and not docs & {"RD-001", "RD-002"}               # 型號過濾生效：沒有 NX-200 的文件
    assert "NX-210 的 0x14 暫存器" in llm.calls[2]["messages"][0]["content"]  # 回答 prompt 用獨立問題
    assert audit_events(db, "answer")[-1]["standalone"] == "NX-210 的 0x14 暫存器是做什麼的？"


def test_product_from_previous_turn_is_carried_when_rewrite_drops_it(db, kb, users):
    history = [{"role": "user", "content": "NX-210 的 UART 最高鮑率是多少？"},
               {"role": "assistant", "content": "3 Mbps [1]。"}]
    llm = FakeLLM([{"content": "FIFO 有多大？"}, tool_call("search_docs", query="FIFO"), {"content": "128 bytes [1]。"}])
    r = Agent(llm, kb, db).run(users["alice"], "它的 FIFO 有多大？", history)
    assert r.checks["standalone"].startswith("NX-210 ")
    assert {c["doc_id"] for c in r.citations} <= {"RD-003", "RD-004", "QA-003", "FAE-001"}


def test_contextualize_can_be_turned_off_for_ablation(db, kb, users):
    llm = FakeLLM([tool_call("search_docs", query="NX-210"), {"content": "答 [1]。"}])
    r = Agent(llm, kb, db, config.Settings(contextualize=False, agentic=False)).run(users["alice"], "那 NX-210 呢？", HISTORY)
    assert "standalone" not in r.checks and len(llm.calls) == 2


def test_new_question_with_history_is_not_rewritten(db, kb, users):
    llm = FakeLLM([tool_call("search_docs", query="特休"), {"content": "滿 1 年給 7 天 [1]。"}])
    r = Agent(llm, kb, db).run(users["carol"], "特休怎麼算？", HISTORY)
    assert "standalone" not in r.checks and len(llm.calls) == 2


class StreamingLLM(FakeLLM):
    def chat_stream(self, messages, temperature=0.1):
        self.calls.append({"messages": messages, "stream": True})
        yield from ["滿 1 年", "給 7 天", " [1]。"]


def test_answer_is_streamed_to_the_ui(db, kb, users):
    shown, statuses = [], []
    llm = StreamingLLM([tool_call("search_docs", query="特休 天數")])
    r = Agent(llm, kb, db, on_token=shown.append, on_status=statuses.append).run(users["carol"], "特休怎麼算？")
    assert shown == ["滿 1 年", "滿 1 年給 7 天", "滿 1 年給 7 天 [1]。"]
    assert r.answer == "滿 1 年給 7 天 [1]。" and r.citations[0]["cited"]
    assert "檢索知識庫…" in statuses and llm.calls[-1].get("stream")


def test_no_streaming_without_callback(db, kb, users):
    llm = StreamingLLM([tool_call("search_docs", query="特休 天數"), {"content": "滿 1 年給 7 天 [1]。"}])
    Agent(llm, kb, db).run(users["carol"], "特休怎麼算？")
    assert not any(c.get("stream") for c in llm.calls)


def test_feedback_is_audited_and_summarized(db):
    db.feedback("carol", "up", "特休怎麼算？", "滿 1 年給 7 天")
    db.feedback("alice", "down", "那 NX-210 呢？", "資料中沒有提到", standalone="NX-210 的 0x14？")
    s = db.feedback_summary()
    assert (s["total"], s["up"], s["down"]) == (2, 1, 1)
    assert s["recent_down"][0]["question"] == "那 NX-210 呢？" and s["recent_down"][0]["standalone"]
    with pytest.raises(ValueError):
        db.feedback("carol", "meh", "q", "a")


def test_rewrite_that_copies_the_instruction_is_rejected(db, kb, users):
    """評估 h04：3B 把指令抄進改寫結果，程式改用「前一題＋追問」當退路。"""
    history = [{"role": "user", "content": "國內出差住宿每晚上限多少？"},
               {"role": "assistant", "content": "國內住宿每晚上限新台幣 2,500 元 [1]。"}]
    llm = FakeLLM([{"content": "補上前面提到的產品型號（新竹）的國內出差住宿每晚上限是多少？"},
                   tool_call("search_docs", query="新竹"), {"content": "台北、新竹上限 3,000 元 [1]。"}])
    r = Agent(llm, kb, db, config.Settings(agentic=False)).run(users["carol"], "如果是去新竹呢？", history)
    assert r.checks["standalone"] == "國內出差住宿每晚上限多少？ 如果是去新竹呢？"
    assert any("不採用" in t for t in r.trace)
    assert any(c["doc_id"] == "POL-003" for c in r.citations)


def test_rewrite_prompt_only_contains_user_turns(db, kb, users):
    llm = FakeLLM([{"content": "NX-210 的 0x14 暫存器是做什麼的？"}, tool_call("search_docs", query="x"), {"content": "答 [1]。"}])
    Agent(llm, kb, db).run(users["alice"], "那 NX-210 呢？", HISTORY)
    prompt = llm.calls[0]["messages"][0]["content"]
    assert "NX-200 的 0x14 暫存器是做什麼的？" in prompt and "FIFO_CTRL [1]" not in prompt
