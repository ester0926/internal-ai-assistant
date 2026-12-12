"""RAG 精進③：生成評估方式校正。

比較三種自動評估方式和人工標註的一致性：
  (a) 現行字串規則：重點涵蓋（同義詞字串比對）、拒答（關鍵字）
  (b) 支持率：字元 bigram 重疊＋數字核對（有沒有沒依據的內容）
  (c) LLM 評審：逐條重點打勾、有沒有沒依據的內容、是不是拒答

流程（都在專案根目錄執行）：
    python eval/calibration.py sample                 # 抽 20 題 × 2 個模型＝40 則回答，打亂順序、隱藏模型名稱
    streamlit run eval/label_app.py                   # 人工標註（約 30 分鐘），存到 eval/human/labels.jsonl
    python eval/calibration.py judge --judge=gemini   # LLM 評審：Gemini（用 .env 的 GEMINI_MODEL）
    python eval/calibration.py judge --judge=ollama   # LLM 評審：地端 qwen2.5:3b
    python eval/calibration.py report                 # 和人工比較 → eval/results/summary_calibration.md

人工標註要在看評審結果之前做完；標註介面不顯示模型名稱、規則判斷與評審結果。
"""
import json
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from assistant.kb import load_sections, sanitize  # noqa: E402
from assistant.text import refused, support_rate  # noqa: E402

EVAL = ROOT / "eval"
HUMAN = EVAL / "human"
RESULTS = EVAL / "results"
SOURCES = {"qwen2.5-3b": RESULTS / "agent_full.jsonl", "gemini": RESULTS / "gemini" / "agent_full.jsonl"}
# 每種題型抽幾題（共 20 題；注入題 i01 不抽，它測的是安全，不是回答品質）
QUOTA = {"fact": 10, "entity": 4, "table": 2, "english": 2, "multi": 2}
SEED = 20261212                      # 事先固定，抽樣不看任何評估結果

RUBRIC = """評分規則（人工與 LLM 評審相同）：
1. 重點：回答有沒有表達出這個重點的意思。換句話說、數字格式不同、錯字（例如把「通過」寫成「透過」）都依意思判斷；
   只要表達出意思就算答到，不需要用到列出的字。
2. 沒依據的內容：回答裡有沒有參考資料無法支持的具體說法（數字、條件、事實、步驟）。
   一般的連接句、「請以原文為準」這類提醒不算。
3. 拒答：回答是不是表示「資料中沒有答案、無法回答」。如果主要問題已經回答，只是在最後補一句「未提到其他內容」，不算拒答。"""

JUDGE_PROMPT = """你是嚴謹的評審，負責檢查一個知識庫助理的回答。只根據下面的參考資料判斷，不要用你自己的知識。

{rubric}

【問題】
{question}

【參考資料】
{context}

【要檢查的重點】
{points}

【助理的回答】
{answer}

只輸出 JSON，格式如下（points 的 id 對應上面重點的編號，每個重點都要有）：
{{"points": [{{"id": 1, "covered": true}}], "unsupported": false, "unsupported_text": "", "refused": false}}"""


# ------------------------------------------------------------------ 資料
def load_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def section_texts(docs_dir=None):
    """section_id → 清洗後的小節內容（和當初送進模型的內容相同）。"""
    out = {}
    for meta, name, content in (load_sections(docs_dir) if docs_dir else load_sections()):
        out[f"{meta['doc_id']}#{name}"] = sanitize(content)[0]
    return out


def point_text(group):
    head, *alts = group
    return head + (f"（也可寫成：{'、'.join(alts)}）" if alts else "")


def sample_questions(questions, quota=QUOTA, seed=SEED):
    rng = random.Random(seed)
    picked = []
    for t, n in quota.items():
        pool = sorted([q for q in questions if q["type"] == t and q.get("keys")], key=lambda q: q["id"])
        picked += rng.sample(pool, min(n, len(pool)))
    return sorted(picked, key=lambda q: q["id"])


def build_items(questions, sources, sections, seed=SEED):
    """回傳 (items, key)。items 不含模型名稱，順序打亂；key 記錄每則回答來自哪個模型。"""
    answers = {name: {r["id"]: r for r in load_jsonl(path)} for name, path in sources.items()}
    rows = []
    for q in sample_questions(questions, seed=seed):
        for name in sources:
            r = answers[name].get(q["id"])
            if r is None:
                continue
            rows.append((q, name, r))
    random.Random(seed + 1).shuffle(rows)
    items, key = [], {}
    for n, (q, name, r) in enumerate(rows, 1):
        iid = f"A{n:02d}"
        ctx_ids = r.get("citations") or []
        items.append({"item": iid, "qid": q["id"], "type": q["type"], "question": q["q"], "answer": r["answer"],
                      "points": [point_text(g) for g in q["keys"]], "keys": q["keys"],
                      "context": [{"section": s, "text": sections.get(s, "")} for s in ctx_ids]})
        key[iid] = name
    return items, key


# ------------------------------------------------------------------ (a)(b) 自動規則
def norm(s):
    return re.sub(r"\s+", "", re.sub(r"(?<=\d),(?=\d)", "", s.lower()))


def rule_labels(item):
    t = norm(item["answer"])
    covered = [any(norm(a) in t for a in g) for g in item["keys"]]
    is_refused = refused(item["answer"])
    sup = None if is_refused else support_rate(item["answer"], [c["text"] for c in item["context"]])
    return {"points": covered, "refused": is_refused, "support": sup,
            "unsupported": (sup is not None and sup < 1.0)}


# ------------------------------------------------------------------ (c) LLM 評審
def judge_messages(item):
    ctx = "\n\n".join(f"[{i}] {c['section']}\n{c['text']}" for i, c in enumerate(item["context"], 1)) or "（無）"
    pts = "\n".join(f"{i}. {p}" for i, p in enumerate(item["points"], 1))
    return [{"role": "user", "content": JUDGE_PROMPT.format(rubric=RUBRIC, question=item["question"], context=ctx,
                                                            points=pts, answer=item["answer"])}]


def parse_judge(text, n_points):
    """把評審的 JSON 轉成和人工標註相同的格式；格式不對就丟 ValueError。"""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError("評審沒有輸出 JSON")
    d = json.loads(m.group(0))
    by_id = {int(p["id"]): bool(p["covered"]) for p in d.get("points", []) if "id" in p and "covered" in p}
    if set(by_id) != set(range(1, n_points + 1)):
        raise ValueError(f"重點數量不符：{sorted(by_id)}")
    return {"points": [by_id[i] for i in range(1, n_points + 1)], "unsupported": bool(d.get("unsupported")),
            "unsupported_text": str(d.get("unsupported_text") or ""), "refused": bool(d.get("refused"))}


def run_judge(client, items, out_path, retries=1):
    done = {r["item"]: r for r in load_jsonl(out_path)}                # 中斷後重跑會接著做
    rows = list(done.values())
    for it in items:
        if it["item"] in done:
            continue
        t0, err, label = time.perf_counter(), "", None
        for _ in range(retries + 1):
            try:
                reply = client.chat(judge_messages(it), json_mode=True, temperature=0.0)
                label = parse_judge(reply.get("content", ""), len(it["points"]))
                break
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
                err = str(e)[:200]
        row = {"item": it["item"], "sec": round(time.perf_counter() - t0, 2), "error": "" if label else err,
               **(label or {})}
        rows.append(row)
        write_jsonl(out_path, rows)
        print(f"  {it['item']} {row['sec']}s {'OK' if label else '格式錯誤：' + err}", flush=True)
    return rows


# ------------------------------------------------------------------ 一致性
def cohen_kappa(a, b):
    """兩組二元標註的 Cohen's kappa；只有一種類別時無法計算，回傳 None。"""
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe >= 1 else (po - pe) / (1 - pe)


def agreement(a, b):
    n = len(a)
    k = cohen_kappa(a, b)
    return {"n": n, "agree": sum(x == y for x, y in zip(a, b)), "kappa": k,
            "fp": sum(x and not y for x, y in zip(a, b)),                 # 自動說「是」、人工說「否」
            "fn": sum(y and not x for x, y in zip(a, b))}


def fmt_agree(r):
    if not r["n"]:
        return "—"
    k = "—" if r["kappa"] is None else f"{r['kappa']:.2f}"
    return f"{r['agree']}/{r['n']}（{r['agree'] / r['n']:.0%}），κ={k}，多判 {r['fp']}／漏判 {r['fn']}"


def compare(items, human, methods, key):
    """回傳 {指標: {方法: {全部|模型名稱: agreement}}} 與逐條不一致清單。"""
    hl = {h["item"]: h for h in human}
    its = [it for it in items if it["item"] in hl]
    out, diffs = {}, []
    groups = {"全部": lambda it: True, **{s: (lambda s: lambda it: key.get(it["item"]) == s)(s) for s in set(key.values())}}
    metrics = {
        "重點（逐條）": lambda lab, it: list(lab["points"]),
        "全部重點都答到": lambda lab, it: [all(lab["points"])],
        "拒答": lambda lab, it: [bool(lab["refused"])],
        "沒依據的內容": lambda lab, it: [bool(lab["unsupported"])],
    }
    for mname, get in metrics.items():
        out[mname] = {}
        for meth, labels in methods.items():
            out[mname][meth] = {}
            for gname, gf in groups.items():
                a, b = [], []
                for it in its:
                    if not gf(it) or it["item"] not in labels or labels[it["item"]] is None:
                        continue
                    x, y = get(labels[it["item"]], it), get(hl[it["item"]], it)
                    a += x
                    b += y
                    if gname == "全部" and x != y:
                        diffs.append((mname, meth, it, x, y))
                out[mname][meth][gname] = agreement(a, b)
    return out, diffs


def report(items, human, judges, key, judge_rows):
    rules = {it["item"]: rule_labels(it) for it in items}
    methods = {"(a) 字串規則": {i: {"points": r["points"], "refused": r["refused"], "unsupported": False}
                               for i, r in rules.items()},
               "(b) 支持率 <100%": {i: {"points": r["points"], "refused": r["refused"],
                                     "unsupported": r["unsupported"]} for i, r in rules.items()}}
    for name, rows in judges.items():
        methods[f"(c) LLM 評審：{name}"] = {r["item"]: (r if not r.get("error") else None) for r in rows}
    for name, rows in judges.items():                 # (d) 字串規則判「答到」就採用，判「沒答到」才交給評審複核
        jl = {r["item"]: r for r in rows if not r.get("error")}
        methods[f"(d) 混合：規則＋{name} 複核"] = {
            i: {"points": [x or (i in jl and jl[i]["points"][n]) for n, x in enumerate(r["points"])],
                "refused": r["refused"], "unsupported": False} for i, r in rules.items()}
    review = sum(not all(r["points"]) for r in rules.values())
    table, diffs = compare(items, human, methods, key)
    srcs = sorted(set(key.values()))
    lines = ["# 生成評估方式校正", "",
             f"人工標註 {len(human)} 則回答（{len({it['qid'] for it in items})} 題 × {len(srcs)} 個模型：{'、'.join(srcs)}），"
             "標註時看不到模型名稱、規則判斷與評審結果。格子內是「和人工一致的件數（比例），Cohen's κ，"
             "多判（自動說是、人工說否）／漏判」。", "",
             "- (a) 字串規則：重點＝同義詞字串比對，拒答＝關鍵字；不判斷「沒依據的內容」。",
             "- (b) 支持率：重點與拒答同 (a)；支持率 <100%（有任一句對不上參考資料）就算「有沒依據的內容」。",
             "- (c) LLM 評審：逐條重點打勾、判斷沒依據的內容與拒答，評分規則和人工相同。",
             f"- (d) 混合：字串規則判「答到」的重點直接採用，判「沒答到」的才用評審複核；拒答沿用規則。"
             f"需要複核的回答：{review}/{len(rules)} 則。", ""]
    for mname in table:
        lines += [f"## {mname}", "", "| 方法 | 全部 | " + " | ".join(srcs) + " |", "|---|---|" + "---|" * len(srcs)]
        for meth, by in table[mname].items():
            if mname == "沒依據的內容" and meth.startswith(("(a)", "(d)")):
                continue
            lines.append(f"| {meth} | {fmt_agree(by['全部'])} | " + " | ".join(fmt_agree(by[s]) for s in srcs) + " |")
        lines.append("")
    lines += ["## 評審的成本與穩定性", "", "| 評審 | 每則秒數（中位數） | 格式錯誤 | 備註 |", "|---|---|---|---|"]
    for name, rows in judges.items():
        secs = sorted(r["sec"] for r in rows)
        med = secs[len(secs) // 2] if secs else 0
        bad = sum(bool(r.get("error")) for r in rows)
        lines.append(f"| {name} | {med:.1f} | {bad}/{len(rows)} | {judge_rows.get(name, '')} |")
    lines += ["", "## 和人工不一致的案例", "", "| 指標 | 方法 | 回答 | 題目 | 自動 | 人工 | 回答內容（前 80 字） |",
              "|---|---|---|---|---|---|---|"]
    for mname, meth, it, x, y in diffs:
        ans = it["answer"].replace("\n", " ").replace("|", "／")[:80]
        lines.append(f"| {mname} | {meth} | {it['item']}（{key.get(it['item'])}） | {it['qid']} | {x} | {y} | {ans} |")
    return "\n".join(lines)


# ------------------------------------------------------------------ 指令
def main(argv):
    what = argv[1] if len(argv) > 1 else ""
    items_path, key_path, labels_path = HUMAN / "items.jsonl", HUMAN / "items_key.json", HUMAN / "labels.jsonl"
    if what == "sample":
        questions = [json.loads(l) for l in open(EVAL / "questions.jsonl", encoding="utf-8") if l.strip()]
        if items_path.exists() and "--force" not in argv:
            raise SystemExit("eval/human/items.jsonl 已經存在；重抽會讓已做的標註對不上。真的要重抽請加 --force。")
        items, key = build_items(questions, SOURCES, section_texts())
        write_jsonl(items_path, items)
        key_path.write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"已抽 {len({i['qid'] for i in items})} 題、{len(items)} 則回答 → {items_path}")
    elif what == "judge":
        name = next((a.split("=", 1)[1] for a in argv if a.startswith("--judge=")), "gemini")
        items = load_jsonl(items_path)
        if name == "gemini":
            from assistant.llm import GeminiClient
            client = GeminiClient()
        else:
            from assistant.llm import OllamaClient
            client = OllamaClient()
        label = client.chat_model
        out = HUMAN / f"judge_{re.sub(r'[^A-Za-z0-9._-]', '_', label)}.jsonl"
        run_judge(client, items, out)
        if hasattr(client, "stats"):
            (out.with_suffix(".stats.json")).write_text(json.dumps(client.stats, ensure_ascii=False), encoding="utf-8")
        print(f"完成 → {out}")
    elif what == "report":
        items = load_jsonl(items_path)
        key = json.loads(key_path.read_text(encoding="utf-8"))
        human = load_jsonl(labels_path)
        if len(human) < len(items):
            print(f"注意：人工只標了 {len(human)}/{len(items)} 則，報告只算已標註的部分。")
        judges, notes = {}, {}
        for p in sorted(HUMAN.glob("judge_*.jsonl")):
            name = p.stem[len("judge_"):]
            judges[name] = load_jsonl(p)
            st = p.with_suffix(".stats.json")
            if st.exists():
                s = json.loads(st.read_text(encoding="utf-8"))
                notes[name] = (f"API 請求 {s.get('requests', 0)} 次、輸入 {s.get('prompt_tokens', 0):,}／"
                               f"輸出 {s.get('completion_tokens', 0):,} token")
            else:
                notes[name] = "地端，無 API 費用"
        md = report(items, human, judges, key, notes) + f"\n\n（{time.strftime('%Y-%m-%d %H:%M')}）\n"
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "summary_calibration.md").write_text(md, encoding="utf-8")
        print(md)
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv)
