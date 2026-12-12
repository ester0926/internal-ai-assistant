"""精進③：評估方式校正（抽樣、遮蔽模型名稱、評審解析、一致性計算、報告）。"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
import calibration as cal  # noqa: E402

QS = [{"id": f"f{i:02d}", "type": "fact", "q": f"問題{i}", "keys": [["7 天", "7天"], ["主管"]]} for i in range(1, 13)]
QS += [{"id": "e01", "type": "entity", "q": "NX-210 的 0x14？", "keys": [["gpio"]]},
       {"id": "n01", "type": "neg", "q": "沒有答案", "keys": []}]


def sources(tmp_path):
    out = {}
    for name, ans in (("3b", "滿 1 年給 7 天 [1]。"), ("gem", "到職滿一年有七天特休，需主管核准 [1]。")):
        p = tmp_path / f"{name}.jsonl"
        p.write_text("\n".join(json.dumps({"id": q["id"], "answer": ans, "citations": ["POL-001#特休天數"]},
                                          ensure_ascii=False) for q in QS), encoding="utf-8")
        out[name] = p
    return out


def test_sampling_is_fixed_and_follows_quota():
    a = cal.sample_questions(QS, quota={"fact": 5, "entity": 1, "neg": 1})
    b = cal.sample_questions(QS, quota={"fact": 5, "entity": 1, "neg": 1})
    assert [q["id"] for q in a] == [q["id"] for q in b]                    # 同一個 seed，抽到同一批
    assert sum(q["type"] == "fact" for q in a) == 5 and not any(q["type"] == "neg" for q in a)   # 沒有重點的題目不抽


def test_items_hide_model_name_and_are_shuffled(tmp_path):
    items, key = cal.build_items(QS, sources(tmp_path), {"POL-001#特休天數": "滿 1 年給 7 天，需主管核准。"})
    assert len(items) == 2 * len(cal.sample_questions(QS))
    dump = json.dumps(items, ensure_ascii=False)
    assert "3b" not in dump and "gem" not in dump                          # 標註檔裡看不出是哪個模型
    assert set(key.values()) == {"3b", "gem"} and set(key) == {it["item"] for it in items}
    assert items[0]["context"][0]["text"].startswith("滿 1 年")
    order = [it["qid"] for it in items]
    assert order != sorted(order)                                          # 順序有打亂


def test_rule_labels_reproduce_known_string_errors():
    item = {"answer": "2026 Q3 的 HTOL 沒有透過的產品是 NX-210 A1 [1]。", "keys": [["nx-210"], ["不通過", "沒有通過"]],
            "context": [{"section": "QA-003#x", "text": "NX-210 A1 HTOL 不通過"}]}
    lab = cal.rule_labels(item)
    assert lab["points"] == [True, False]                                  # 「透過」被字串規則判成沒答到
    full = {"answer": "滿 1 年給 7 天 [1]。參考資料未提到其他內容。", "keys": [["7 天"]],
            "context": [{"section": "s", "text": "滿 1 年給 7 天"}]}
    assert cal.rule_labels(full)["refused"] is True                        # 完整回答後補一句也被算成拒答


def test_parse_judge_and_format_errors():
    ok = cal.parse_judge('```json\n{"points":[{"id":1,"covered":true},{"id":2,"covered":false}],'
                         '"unsupported":true,"unsupported_text":"主管","refused":false}\n```', 2)
    assert ok["points"] == [True, False] and ok["unsupported"] and not ok["refused"]
    with pytest.raises(ValueError):
        cal.parse_judge('{"points":[{"id":1,"covered":true}]}', 2)          # 少了一個重點
    with pytest.raises(ValueError):
        cal.parse_judge("我覺得答得不錯", 1)


def test_kappa():
    assert cal.cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == pytest.approx(1.0)
    assert cal.cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]) == pytest.approx(-1.0)
    assert cal.cohen_kappa([1, 1, 1], [1, 1, 1]) is None                   # 只有一種類別：無法計算
    r = cal.agreement([True, True, False], [True, False, False])
    assert (r["agree"], r["fp"], r["fn"]) == (2, 1, 0)


class FakeJudge:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def chat(self, messages, json_mode=False, temperature=0.0):
        self.calls += 1
        assert json_mode and "評分規則" in messages[0]["content"]
        return {"content": self.replies.pop(0)}


def test_run_judge_retries_once_and_resumes(tmp_path):
    items = [{"item": "A01", "question": "q", "answer": "a", "points": ["7 天"], "context": []},
             {"item": "A02", "question": "q", "answer": "a", "points": ["7 天"], "context": []}]
    good = '{"points":[{"id":1,"covered":true}],"unsupported":false,"refused":false}'
    out = tmp_path / "judge.jsonl"
    j = FakeJudge(["格式錯", good, "還是錯", "又錯"])
    rows = cal.run_judge(j, items, out)
    assert rows[0]["points"] == [True] and not rows[0]["error"]            # 第一次格式錯，重試成功
    assert rows[1]["error"]                                                # 重試後仍失敗：記錄錯誤，不猜
    j2 = FakeJudge([])
    assert len(cal.run_judge(j2, items, out)) == 2 and j2.calls == 0       # 已做過的不重做


def test_report_compares_methods_with_human(tmp_path):
    items, key = cal.build_items(QS, sources(tmp_path), {"POL-001#特休天數": "滿 1 年給 7 天，需主管核准。"})
    human = [{"item": it["item"], "points": [True, key[it["item"]] == "gem"] if len(it["points"]) == 2 else [True],
              "unsupported": False, "refused": False} for it in items]
    judge = [{"item": h["item"], "sec": 1.0, "error": "", **{k: h[k] for k in ("points", "unsupported", "refused")}}
             for h in human]
    md = cal.report(items, human, {"fake": judge}, key, {"fake": "地端"})
    assert "(c) LLM 評審：fake" in md and "κ=1.00" in md                     # 和人工完全相同的評審
    assert "## 和人工不一致的案例" in md and "七天" in md                     # 字串規則漏掉「七天」的案例被列出


def test_hybrid_only_reviews_rule_negatives(tmp_path):
    items, key = cal.build_items(QS, sources(tmp_path), {"POL-001#特休天數": "滿 1 年給 7 天，需主管核准。"})
    human = [{"item": it["item"], "points": [True, key[it["item"]] == "gem"], "unsupported": False, "refused": False}
             for it in items]
    judge = [{"item": h["item"], "sec": 1.0, "error": "", "points": [False, True], "unsupported": False,
              "refused": False} for h in human]                       # 評審把第 1 點全判錯
    md = cal.report(items, human, {"j": judge}, key, {})
    row = next(l for l in md.split("\n") if l.startswith("| (d) 混合：規則＋j 複核") )
    assert "多判 0" in row                                                # 規則判答到的不交給評審，評審錯不影響
    assert "需要複核的回答：" in md
