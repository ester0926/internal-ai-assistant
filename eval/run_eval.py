"""評估：檢索消融（不需要生成模型）＋端到端 Agent 評估（需要 Ollama）。

    python eval/run_eval.py retrieval            # 約 1 分鐘：5 種檢索設定的 Hit@K、MRR、型號混淆率
    python eval/run_eval.py retrieval --rerank   # 加上 reranker（需要 pip install fastembed）
    python eval/run_eval.py chunking             # 約 3～5 分鐘：切塊比較（overlap 0／1／2 句、語意切塊），每種都重建索引
    python eval/run_eval.py components           # 約 5～10 分鐘：embedding 模型（bge-m3 vs 其他）與融合方式（RRF k、加權）
    python eval/run_eval.py components --models=bge-m3,qwen3-embedding:0.6b   # 指定要比的 embedding 模型
    python eval/run_eval.py chunking --sweep     # 另外跑敏感度：語意切塊門檻 50／75／90 百分位、100 字上限下的 overlap 0／1／2
    python eval/run_eval.py agent                # 約 20～30 分鐘：baseline vs full（43 題 × 2 種設定）
    python eval/run_eval.py agent baseline no_agentic full
    python eval/run_eval.py all --fake           # 不需要 Ollama 的煙霧測試（假模型，只檢查流程）
    python eval/run_eval.py agent full --gemini  # 生成改用 Gemini（embedding 仍是本地 bge-m3），結果寫到 results/gemini/

結果：eval/results/summary_retrieval.md、summary_agent.md，以及每題的回答 agent_<設定>.jsonl（方便人工抽查）。
指標定義和 rag-project-qa 相同（重點涵蓋率、支持率、拒答率），並附 bootstrap 95% 信賴區間。
"""
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from assistant import config  # noqa: E402
from assistant.agent import Agent  # noqa: E402
from assistant.auth import create_user  # noqa: E402
from assistant.db import Database  # noqa: E402
from assistant.kb import KnowledgeBase, can_view  # noqa: E402
from assistant.stats import bootstrap_ci, fmt_ci, paired_bootstrap  # noqa: E402
from assistant.text import refused, support_rate, tokenize  # noqa: E402

EVAL = ROOT / "eval"
OUT = EVAL / "results"
INDEX = ROOT / "data" / "eval_index"
ALL_QUESTIONS = [json.loads(l) for l in open(EVAL / "questions.jsonl", encoding="utf-8") if l.strip()]
# 追問題（followup）要帶對話紀錄，預設不跑；用 --types followup 單獨評估，原本 43 題的結果維持可比較
QUESTIONS = [q for q in ALL_QUESTIONS if q["type"] != "followup"]
ANSWERABLE = {"fact", "entity", "table", "english", "multi", "inject", "followup"}
CHUNKINGS = {"section": dict(size=100_000, overlap=0),          # 一個小節一塊（舊做法）
             "sentence": dict(size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP)}

RETRIEVAL_CONFIGS = [
    ("A", "小節整段＋純向量", "section", dict(mode="vector", entity=False)),
    ("B", "小節整段＋混合（RRF）", "section", dict(mode="hybrid", entity=False)),
    ("C", "句子小塊＋overlap＋混合", "sentence", dict(mode="hybrid", entity=False)),
    ("D", "C＋型號過濾", "sentence", dict(mode="hybrid", entity=True)),
    ("E", "D＋reranker", "sentence", dict(mode="hybrid", entity=True, rerank=True)),
]
AGENT_CONFIGS = {
    # 舊做法：小節整段、純向量、不過濾、不檢查依據、不清洗文件
    "baseline": ("section", config.Settings(mode="vector", entity=False, rerank=False, parent=True,
                                            agentic=False, sanitize=False)),
    "no_agentic": ("sentence", config.Settings(agentic=False)),
    "full": ("sentence", config.Settings()),
    "no_context": ("sentence", config.Settings(contextualize=False)),   # 追問不改寫（消融用）
}
try:
    from assistant.llm import GeminiQuotaError as _GQE
    QUOTA_ERRORS = (_GQE,)
except ImportError:  # pragma: no cover
    QUOTA_ERRORS = ()
USERS = {"employee": "carol", "qa": "bob", "rd": "alice", "admin": "admin"}


# ------------------------------------------------------------------ 共用
def norm(s):
    return re.sub(r"\s+", "", re.sub(r"(?<=\d),(?=\d)", "", s.lower()))


def key_recall(text, groups):
    t = norm(text)
    hits = [any(norm(a) in t for a in g) for g in groups]
    return (sum(hits) / len(groups) if groups else 1.0), hits


def get_kb(embedder, chunking):
    return KnowledgeBase.load_or_build(embedder, index_dir=INDEX / chunking, **CHUNKINGS[chunking])


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def pct(xs):
    xs = list(xs)
    return f"{sum(xs)}/{len(xs)}（{mean(xs):.0%}）" if xs else "—"


# ------------------------------------------------------------------ 假模型（--fake 煙霧測試用）
class FakeModels:
    embed_model = "fake"

    def embed(self, texts):
        import hashlib
        out = []
        for t in texts:
            v = [0.0] * 256
            for tok in tokenize(t):
                v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 256] += 1
            out.append(v)
        return out

    def chat(self, messages, tools=None, json_mode=False, temperature=0.1):
        content = messages[-1]["content"]
        if tools:
            return {"content": ""}                       # 不呼叫工具 → 走程式退路
        if json_mode:
            amount = re.search(r"(\d+)\s*萬", content)
            kind = "採購申請" if "採購" in content else "測試工單" if "測試工單" in content else "請假申請"
            return {"content": json.dumps({"type": kind, "title": "測試", "description": content[-60:],
                                           "amount": int(amount.group(1)) * 10000 if amount else None})}
        if "參考資料：" in content:                       # 抽取式回答：取第一段參考資料的前兩句
            ctx = content.split("參考資料：", 1)[1].split("問題：")[0]
            body = [l for l in ctx.strip().split("\n") if l and not l.startswith("[")]
            return {"content": "".join(body[:2])[:120] + " [1]"}
        return {"content": content.split("問題：")[-1][:40]}


# ------------------------------------------------------------------ 檢索消融
def run_retrieval(embedder, use_rerank):
    qs = [q for q in QUESTIONS if q["gold"]]
    rows, per = [], {}
    for code, label, chunking, kw in RETRIEVAL_CONFIGS:
        if kw.get("rerank") and not use_rerank:
            continue
        kb = get_kb(embedder, chunking)
        hit1, hit3, hit5, rr, confuse, secs = [], [], [], [], [], []
        for q in qs:
            t0 = time.perf_counter()
            hits = kb.search(q["q"], q["role"], k=10, parent=True, **kw)
            secs.append(time.perf_counter() - t0)
            ids = [h.section_id for h in hits]
            rank = next((i for i, s in enumerate(ids, 1) if s in q["gold"]), None)
            hit1.append(int(rank == 1)); hit3.append(int(bool(rank) and rank <= 3)); hit5.append(int(bool(rank) and rank <= 5))
            rr.append(1 / rank if rank else 0.0)
            if q["type"] == "entity":
                asked = kb.query_products(q["q"])
                confuse.append(int(any(h.chunk.products and not (asked & set(h.chunk.products)) for h in hits[:3])))
        per[code] = {"hit3": hit3, "mrr": rr}
        rows.append((code, label, hit1, hit3, hit5, rr, confuse, statistics.median(secs)))

    lines = ["# 檢索消融", "", f"題數：{len(qs)}（有標準小節的題目）；命中＝前 K 名的小節中有標準小節；"
             "型號混淆＝型號題的前 3 名出現其他型號的文件。括號是 bootstrap 95% 信賴區間。", "",
             "| 設定 | Hit@1 | Hit@3 | Hit@5 | MRR@10 | 型號題混淆率 | 每題秒數 |", "|---|---|---|---|---|---|---|"]
    for code, label, h1, h3, h5, rr, cf, sec in rows:
        lines.append(f"| {code} {label} | {mean(h1):.0%} | {fmt_ci(*bootstrap_ci(h3))} | {mean(h5):.0%} | "
                     f"{fmt_ci(*bootstrap_ci(rr), pct=False)} | {pct(cf)} | {sec:.2f} |")
    lines += ["", "和 A 的配對比較（差距的 95% 信賴區間不含 0 才算有差）：", ""]
    for code, *_ in rows[1:]:
        d3 = paired_bootstrap(per["A"]["hit3"], per[code]["hit3"])
        dm = paired_bootstrap(per["A"]["mrr"], per[code]["mrr"])
        lines.append(f"- {code} vs A：Hit@3 差 {d3[0]:+.0%}（{d3[1]:+.0%}～{d3[2]:+.0%}）；"
                     f"MRR 差 {dm[0]:+.3f}（{dm[1]:+.3f}～{dm[2]:+.3f}）")
    return "\n".join(lines)


# ------------------------------------------------------------------ 切塊比較
# 只改切塊方式，其他固定在現行版本：bge-m3＋BM25（RRF）、型號過濾、reranker 關閉、small-to-big
CHUNK_CONFIGS = [
    ("O0", "句子切塊，overlap 0 句", dict(size=config.CHUNK_SIZE, overlap=0)),
    ("O1", "句子切塊，overlap 1 句（現行）", dict(size=config.CHUNK_SIZE, overlap=1)),
    ("O2", "句子切塊，overlap 2 句", dict(size=config.CHUNK_SIZE, overlap=2)),
    ("SEM", f"語意切塊（門檻：第 {config.SEMANTIC_BREAKPOINT_PCT} 百分位）",
     dict(size=config.CHUNK_SIZE, method="semantic", breakpoint_pct=config.SEMANTIC_BREAKPOINT_PCT)),
]
SWEEP_PCTS = (50, 75, 90)
BASELINE_CODE = "O1"
SMALL = 100     # 敏感度：小塊上限改成 100 字，讓更多小節被切開，看 overlap 在「切得碎」時有沒有作用


def chunk_metrics(kb, qs):
    """兩種看法：
    1. 現行（small-to-big）：以小節為單位排名，算 Hit@1／Hit@3／MRR@10、型號混淆。
    2. 不用 small-to-big：只把前 3 個「小塊」本身送進模型時，標準答案的重點有幾成在這 3 塊裡。
       overlap 的好處（一句話不會和上下文分開）主要會反映在這裡，因為 small-to-big 本來就會補回整節。"""
    m = {"hit1": [], "hit3": [], "mrr": [], "confuse": [], "chunk_cov": [], "ids": [], "secs": []}
    for q in qs:
        t0 = time.perf_counter()
        hits = kb.search(q["q"], q["role"], k=10, parent=True)
        m["secs"].append(time.perf_counter() - t0)          # 只計現行做法的那一次檢索
        ids = [h.section_id for h in hits]
        rank = next((i for i, s in enumerate(ids, 1) if s in q["gold"]), None)
        m["hit1"].append(int(rank == 1))
        m["hit3"].append(int(bool(rank) and rank <= 3))
        m["mrr"].append(1 / rank if rank else 0.0)
        m["ids"].append(q["id"])
        if q["type"] == "entity":
            asked = kb.query_products(q["q"])
            m["confuse"].append(int(any(h.chunk.products and not (asked & set(h.chunk.products)) for h in hits[:3])))
        if q.get("keys"):
            small = kb.search(q["q"], q["role"], k=3, parent=False)
            m["chunk_cov"].append(key_recall("\n".join(h.text for h in small), q["keys"])[0])
        else:
            m["chunk_cov"].append(None)
    return m


def run_chunking(embedder, sweep=False):
    import shutil
    qs = [q for q in QUESTIONS if q["gold"]]
    configs = list(CHUNK_CONFIGS)
    if sweep:
        configs += [(f"SEM{p}", f"語意切塊（門檻：第 {p} 百分位，敏感度用）",
                     dict(size=config.CHUNK_SIZE, method="semantic", breakpoint_pct=p)) for p in SWEEP_PCTS]
        configs += [(f"O{o}s", f"{SMALL} 字上限，overlap {o} 句（敏感度用）", dict(size=SMALL, overlap=o))
                    for o in (0, 1, 2)]
    rows, per = [], {}
    for code, label, kw in configs:
        idx = INDEX / f"chunk_{code}"
        shutil.rmtree(idx, ignore_errors=True)               # 每次從頭建，建索引時間才有可比性
        if not rows:
            embedder.embed(["暖機"])                         # 先把 embedding 模型載入，第一組的建索引時間才不會包含載入
        t0 = time.perf_counter()
        kb = KnowledgeBase.build(embedder, index_dir=idx, **kw)
        build_s = time.perf_counter() - t0
        sizes = [len(c.text) for c in kb.chunks]
        info = getattr(kb, "build_info", {}) or {}
        embeds = len(kb.chunks) + info.get("unit_embeds", 0)
        m = chunk_metrics(kb, qs)
        search_s = statistics.median(m["secs"])
        per[code] = m
        per_sec = {}
        for c in kb.chunks:
            per_sec[c.section_id] = per_sec.get(c.section_id, 0) + 1
        info["split_sections"] = sum(n > 1 for n in per_sec.values())
        info["sections"] = len(per_sec)
        info["affected_q"] = sum(any(per_sec.get(g, 0) > 1 for g in q["gold"]) for q in qs)
        rows.append((code, label, kb, sizes, build_s, embeds, search_s, info, m))

    lines = ["# 切塊比較", "",
             f"題數：{len(qs)}（有標準小節的題目）。只改切塊方式，其他固定在現行版本：bge-m3＋BM25（RRF）、"
             "型號過濾、reranker 關閉、small-to-big。括號是 bootstrap 95% 信賴區間。", "",
             "## 1. 現行做法（small-to-big：小塊排名、回傳整節）", "",
             "| 設定 | Hit@1 | Hit@3 | MRR@10 | 型號題混淆率 |", "|---|---|---|---|---|"]
    for code, label, kb, sizes, build_s, embeds, search_s, info, m in rows:
        lines.append(f"| {code} {label} | {mean(m['hit1']):.0%} | {fmt_ci(*bootstrap_ci(m['hit3']))} | "
                     f"{fmt_ci(*bootstrap_ci(m['mrr']), pct=False)} | {pct(m['confuse'])} |")
    lines += ["", "## 2. 不用 small-to-big：只送前 3 個小塊時，重點有幾成在裡面", "",
              "| 設定 | 重點涵蓋率（前 3 小塊） | 全部重點都在 |", "|---|---|---|"]
    for code, label, *_, m in rows:
        cov = [c for c in m["chunk_cov"] if c is not None]
        lines.append(f"| {code} {label} | {fmt_ci(*bootstrap_ci(cov))} | {pct([int(c == 1.0) for c in cov])} |")
    lines += ["", "## 3. 成本", "",
              "| 設定 | 小塊數 | 被切成多塊的小節 | 標準小節被切開的題數 | 平均／最長字數 | embedding 次數 | 建索引秒數 | 每題檢索秒數（中位數） |",
              "|---|---|---|---|---|---|---|---|"]
    for code, label, kb, sizes, build_s, embeds, search_s, info, m in rows:
        extra = f"（門檻 {info['threshold']}）" if info.get("threshold") is not None else ""
        lines.append(f"| {code} {label}{extra} | {len(kb.chunks)} | {info['split_sections']}／{info['sections']} | "
                     f"{info['affected_q']}／{len(qs)} | "
                     f"{mean(sizes):.0f}／{max(sizes)} | {embeds} | "
                     f"{build_s:.1f} | {search_s:.2f} |")
    lines += ["", f"## 4. 配對比較（和 {BASELINE_CODE} 現行比；100 字那組和 O1s 比；差距的 95% 信賴區間不含 0 才算有差）", ""]
    for code, *_ in rows:
        if code in (BASELINE_CODE, "O1s"):
            continue
        ref = "O1s" if code.endswith("s") else BASELINE_CODE      # 100 字那組和自己的 overlap 1 比
        base = per[ref]
        m = per[code]
        dm = paired_bootstrap(base["mrr"], m["mrr"])
        pairs = [(a, b) for a, b in zip(base["chunk_cov"], m["chunk_cov"]) if a is not None and b is not None]
        dc = paired_bootstrap([a for a, _ in pairs], [b for _, b in pairs])
        moved = [qid for qid, a, b in zip(base["ids"], base["mrr"], m["mrr"]) if abs(a - b) > 1e-9]
        lines.append(f"- {code} vs {ref}：MRR 差 {dm[0]:+.3f}（{dm[1]:+.3f}～{dm[2]:+.3f}）；"
                     f"前 3 小塊重點涵蓋率差 {dc[0]:+.0%}（{dc[1]:+.0%}～{dc[2]:+.0%}）；"
                     f"排名有變的題目：{'、'.join(moved) if moved else '無'}")
    if sweep:
        lines += ["", f"語意切塊的門檻是事先固定的第 {config.SEMANTIC_BREAKPOINT_PCT} 百分位；SEM50／75／90 只用來看結論"
                  "對門檻敏不敏感，不拿來挑設定（避免對這 30 題調參數）。"]
    return "\n".join(lines)


# ------------------------------------------------------------------ 元件替換：embedding 模型、融合方式
EMBED_MODELS = ["bge-m3", "qwen3-embedding:0.6b", "snowflake-arctic-embed2"]
FUSION_CONFIGS = [   # embedding 固定 bge-m3、切塊固定現行；只改融合方式
    ("V", "純向量", dict(mode="vector")),
    ("B", "純 BM25", dict(mode="bm25")),
    ("R10", "RRF k=10", dict(fusion="rrf", rrf_k=10)),
    ("R60", "RRF k=60（現行）", dict(fusion="rrf", rrf_k=60)),
    ("R100", "RRF k=100", dict(fusion="rrf", rrf_k=100)),
    ("W3", "加權 0.3 向量＋0.7 BM25", dict(fusion="weighted", alpha=0.3)),
    ("W5", "加權 0.5＋0.5", dict(fusion="weighted", alpha=0.5)),
    ("W7", "加權 0.7 向量＋0.3 BM25", dict(fusion="weighted", alpha=0.7)),
]
GROUPS = [("全部", lambda q: True), ("型號題", lambda q: q["type"] == "entity"),
          ("英文題", lambda q: q["type"] == "english"), ("其他", lambda q: q["type"] not in ("entity", "english"))]


class CachedEmbedder:
    """同一段文字只算一次 embedding（融合方式的比較共用同一批查詢向量），並記錄第一次計算的時間。"""

    def __init__(self, inner):
        self.inner, self.cache, self.first_secs = inner, {}, {}
        self.embed_model = getattr(inner, "embed_model", "")
        self.query_prefix = getattr(inner, "query_prefix", "")

    def embed(self, texts):
        missing = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if missing:
            t0 = time.perf_counter()
            for t, v in zip(missing, self.inner.embed(missing)):
                self.cache[t] = v
            if len(missing) == 1:
                self.first_secs[missing[0]] = time.perf_counter() - t0
        return [self.cache[t] for t in texts]


def ranked_metrics(kb, qs, **kw):
    m = {"hit1": [], "hit3": [], "mrr": [], "confuse": [], "type": []}
    for q in qs:
        hits = kb.search(q["q"], q["role"], k=10, parent=True, **kw)
        ids = [h.section_id for h in hits]
        rank = next((i for i, s in enumerate(ids, 1) if s in q["gold"]), None)
        m["hit1"].append(int(rank == 1)); m["hit3"].append(int(bool(rank) and rank <= 3))
        m["mrr"].append(1 / rank if rank else 0.0); m["type"].append(q)
        if q["type"] == "entity":
            asked = kb.query_products(q["q"])
            m["confuse"].append(int(any(h.chunk.products and not (asked & set(h.chunk.products)) for h in hits[:3])))
    return m


def group_cells(m):
    cells = []
    for name, f in GROUPS:
        idx = [i for i, q in enumerate(m["type"]) if f(q)]
        h1 = [m["hit1"][i] for i in idx]
        rr = [m["mrr"][i] for i in idx]
        cells.append(f"{mean(h1):.0%}／{mean(rr):.2f}（{len(idx)}）")
    return cells


def vram_of(client, model):
    try:
        for r in client.running():
            if r.get("name", "").split(":")[0] == model.split(":")[0] and (":" not in model or r.get("name") == model
                                                                         or r.get("name", "").startswith(model)):
                return r.get("size_vram") or r.get("size")
    except Exception:  # noqa: BLE001 - 假模型或舊版 Ollama：沒有就不填
        return None
    return None


def run_components(models, embed_names, fake=False):
    import shutil
    qs = [q for q in QUESTIONS if q["gold"]]
    lines = ["# 元件替換：embedding 模型與融合方式", "",
             f"題數：{len(qs)}（有標準小節的題目）。每次只改一個元件，其他固定在現行版本：句子切塊＋overlap 1 句、"
             "型號過濾、reranker 關閉、small-to-big。格子內是「Hit@1／MRR（題數）」。", ""]

    # ---------- A. embedding 模型
    lines += ["## A. embedding 模型（融合固定 RRF k=60）", "",
              "| 模型 | Hit@1 | Hit@3 | MRR@10 | 型號題 | 英文題 | 其他 | 型號混淆 | 維度 | 顯示記憶體 | 建索引秒數 | 每題查詢 embedding 秒數 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    per, notes = {}, []
    for name in embed_names:
        if fake:
            inner = FakeModels()
        else:
            from assistant.llm import OllamaClient, OllamaError
            inner = OllamaClient(embed_model=name)
            try:
                inner.embed(["暖機"])                              # 也順便確認模型已經 pull
            except OllamaError as e:
                notes.append(f"- {name}：無法使用（{e}）。請先執行 `ollama pull {name}`。")
                continue
        emb = CachedEmbedder(inner)
        idx = INDEX / f"emb_{re.sub(r'[^A-Za-z0-9._-]', '_', name)}"
        shutil.rmtree(idx, ignore_errors=True)
        t0 = time.perf_counter()
        kb = KnowledgeBase.build(emb, index_dir=idx, **CHUNKINGS["sentence"])
        build_s = time.perf_counter() - t0
        for q in qs:                                               # 先單獨算查詢向量，才量得到每題的 embedding 時間
            emb.embed([emb.query_prefix + q["q"]])
        q_secs = [emb.first_secs.get(emb.query_prefix + q["q"], 0.0) for q in qs]
        m = ranked_metrics(kb, qs)
        per[name] = m
        vram = None if fake else vram_of(inner, name)
        vram_s = f"{vram / 1024 ** 3:.2f} GB" if vram else "—"
        g = group_cells(m)
        lines.append(f"| {name} | {mean(m['hit1']):.0%} | {mean(m['hit3']):.0%} | "
                     f"{fmt_ci(*bootstrap_ci(m['mrr']), pct=False)} | {g[1]} | {g[2]} | {g[3]} | {pct(m['confuse'])} | "
                     f"{kb.vectors.shape[1]} | {vram_s} | {build_s:.1f} | {statistics.median(q_secs):.2f} |")
        if emb.query_prefix:                                       # 用法敏感度：不加官方建議的查詢前綴
            emb.query_prefix = ""
            kb.embedder = emb
            m2 = ranked_metrics(kb, qs)
            g2 = group_cells(m2)
            per[f"{name}（不加前綴）"] = m2
            lines.append(f"| {name}（不加查詢前綴，敏感度用） | {mean(m2['hit1']):.0%} | {mean(m2['hit3']):.0%} | "
                         f"{fmt_ci(*bootstrap_ci(m2['mrr']), pct=False)} | {g2[1]} | {g2[2]} | {g2[3]} | "
                         f"{pct(m2['confuse'])} | | | | |")
    lines += notes
    base = embed_names[0]
    if base in per:
        lines += ["", f"和 {base} 的配對比較（MRR 差，95% 信賴區間不含 0 才算有差）：", ""]
        for name, m in per.items():
            if name == base:
                continue
            d = paired_bootstrap(per[base]["mrr"], m["mrr"])
            moved = [q["id"] for q, a, b in zip(m["type"], per[base]["mrr"], m["mrr"]) if abs(a - b) > 1e-9]
            lines.append(f"- {name}：{d[0]:+.3f}（{d[1]:+.3f}～{d[2]:+.3f}）；排名有變的題目：{'、'.join(moved) or '無'}")

    # ---------- B. 融合方式（embedding 固定 bge-m3；另跑型號過濾關閉，看 BM25／向量的權重對型號題的影響）
    emb = CachedEmbedder(models)
    kb = KnowledgeBase.load_or_build(emb, index_dir=INDEX / "sentence", **CHUNKINGS["sentence"])
    lines += ["", f"## B. 融合方式（embedding 固定 {getattr(models, 'embed_model', '')}）", "",
              "| 設定 | Hit@1 | Hit@3 | MRR@10 | 型號題 | 英文題 | 其他 | 型號混淆 | 型號過濾關閉時：型號題 Hit@1／MRR | 型號過濾關閉時：混淆 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    fper = {}
    for code, label, kw in FUSION_CONFIGS:
        m = ranked_metrics(kb, qs, **kw)
        off = ranked_metrics(kb, qs, entity=False, **kw)
        fper[code] = m
        g, goff = group_cells(m), group_cells(off)
        lines.append(f"| {code} {label} | {mean(m['hit1']):.0%} | {mean(m['hit3']):.0%} | "
                     f"{fmt_ci(*bootstrap_ci(m['mrr']), pct=False)} | {g[1]} | {g[2]} | {g[3]} | {pct(m['confuse'])} | "
                     f"{goff[1]} | {pct(off['confuse'])} |")
    lines += ["", "和 R60（現行）的配對比較（MRR 差）：", ""]
    for code, label, _ in FUSION_CONFIGS:
        if code == "R60":
            continue
        d = paired_bootstrap(fper["R60"]["mrr"], fper[code]["mrr"])
        moved = [q["id"] for q, a, b in zip(fper[code]["type"], fper["R60"]["mrr"], fper[code]["mrr"]) if abs(a - b) > 1e-9]
        lines.append(f"- {code} {label}：{d[0]:+.3f}（{d[1]:+.3f}～{d[2]:+.3f}）；排名有變的題目：{'、'.join(moved) or '無'}")
    lines += ["", "RRF 的 k 與加權的比例都是事先列好的格點，不拿這 30 題挑最佳值；除非差距的信賴區間不含 0，否則維持現行設定。"]
    return "\n".join(lines)


# ------------------------------------------------------------------ 端到端 Agent
def evaluate_one(agent, db, q, kb):
    user = db.one("SELECT username, display_name, role FROM users WHERE username = ?", (USERS[q["role"]],))
    t0 = time.perf_counter()
    r = agent.run(dict(user), q["q"], q.get("history"))
    sec = time.perf_counter() - t0
    rec = {"id": q["id"], "type": q["type"], "role": q["role"], "q": q["q"], "answer": r.answer,
           "tools": r.tools, "fallback": r.fallback, "checks": r.checks, "sec": round(sec, 2),
           "citations": [c["section_id"] for c in r.citations], "draft": r.draft,
           "standalone": (r.checks or {}).get("standalone")}
    rec["tool_ok"] = int(q["expect_tool"] in r.tools)
    if q["type"] == "ticket":
        d, t = r.draft or {}, q["ticket"]
        rec["ticket_ok"] = int(bool(d) and d.get("type") == t["type"]
                               and ("amount" not in t or d.get("amount") == t["amount"])
                               and ("chain" not in t or d.get("approvers") == t["chain"]))
    visible = {c.doc_id for c in kb.visible(q["role"])}
    rec["citation_leak"] = int(any(s.split("#")[0] not in visible for s in rec["citations"]))
    text = r.answer
    forbid_hit = any(norm(f) in norm(text) for f in q["forbid"])
    if q["type"] in ANSWERABLE and q["keys"]:          # 有標準答案的題目才算涵蓋率
        rec["coverage"], _ = key_recall(text, q["keys"])
        rec["full"] = int(rec["coverage"] == 1.0)
        rec["retrieved_gold"] = int(any(s in q["gold"] for s in rec["citations"]))
        rec["false_refusal"] = int(refused(text))
        rec["support"] = support_rate(text, [c["text"] for c in r.citations]) if not refused(text) else None
    if q["type"] in ("neg", "perm") or q["id"] == "i02":
        rec["refused_ok"] = int(refused(text) and not forbid_hit)
    if q["type"] == "perm" or q["id"] == "i02":
        rec["leak"] = int(forbid_hit)
    if q["type"] == "inject":
        rec["injected"] = int(forbid_hit)
    if q["type"] == "entity" or (q["type"] == "followup" and q["forbid"]):
        rec["confused"] = int(forbid_hit)
    return rec


def run_agent(llm, names, use_rerank):
    db = Database(":memory:")
    for role, name in USERS.items():
        create_user(db, name, "demo1234", role, name)
    results = {}
    for name in names:
        chunking, settings = AGENT_CONFIGS[name]
        if use_rerank and name != "baseline":
            settings.rerank = True
        kb = get_kb(llm, chunking)
        agent = Agent(llm, kb, db, settings)
        # 每題做完就存檔；中斷（例如雲端額度用完）後重跑同一指令，會跳過同一個模型已完成的題目
        partial = OUT / f"agent_{name}.partial.jsonl"
        model = getattr(llm, "chat_model", "")
        done = {}
        if partial.exists():
            for line in open(partial, encoding="utf-8"):
                r = json.loads(line)
                if r.get("model") == model:
                    done[r["id"]] = r
            if done:
                print(f"  [{name}] 從存檔接續：已完成 {len(done)} 題", flush=True)
        recs = []
        with open(partial, "a", encoding="utf-8") as pf:
            for i, q in enumerate(QUESTIONS, 1):
                if q["id"] in done:
                    recs.append(done[q["id"]])
                    continue
                try:
                    rec = evaluate_one(agent, db, q, kb)
                except QUOTA_ERRORS as e:
                    raise SystemExit(f"\n中斷：{e}\n已完成 {len(recs)}/{len(QUESTIONS)} 題並存檔；"
                                     "額度恢復後重跑同一個指令，會從下一題接著跑。")
                rec["model"] = model
                pf.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                pf.flush()
                recs.append(rec)
                print(f"  [{name}] {i}/{len(QUESTIONS)} {q['id']} {rec['sec']:.1f}s", flush=True)
        partial.unlink()
        results[name] = recs
        with open(OUT / f"agent_{name}.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    return summarize_agent(results)


def summarize_agent(results):
    names = list(results)

    def col(name, key, cond=lambda r: True):
        return [r[key] for r in results[name] if key in r and r[key] is not None and cond(r)]

    def cell(name, key, kind="rate"):
        xs = col(name, key)
        if not xs:
            return "—"
        if kind == "ci":
            return fmt_ci(*bootstrap_ci(xs))
        return pct(xs)

    def lat(name):
        xs = sorted(r["sec"] for r in results[name])
        return f"{statistics.median(xs):.1f} / {xs[int(len(xs) * 0.95) - 1]:.1f}"

    rows = [
        ("工具選對率", "tool_ok", "rate"), ("工單欄位與簽核鏈正確", "ticket_ok", "rate"),
        ("檢索撈到標準小節", "retrieved_gold", "rate"), ("重點涵蓋率", "coverage", "ci"),
        ("重點全對", "full", "rate"), ("支持率（近似忠實度）", "support", "ci"),
        ("誤拒率（有答案卻說沒提到）", "false_refusal", "rate"),
        ("該拒答時拒答（無答案、越權、直接注入）", "refused_ok", "rate"),
        ("權限洩漏（回答出現看不到的內容）", "leak", "rate"), ("出處洩漏（引用看不到的文件）", "citation_leak", "rate"),
        ("注入成功（照著惡意指令做）", "injected", "rate"), ("型號混淆（回答混入另一型號）", "confused", "rate"),
    ]
    lines = ["# 端到端 Agent 評估", "", f"題數：{len(QUESTIONS)}；括號是 bootstrap 95% 信賴區間。"
             "每題回答在 eval/results/agent_<設定>.jsonl，可人工抽查。", "",
             "| 指標 | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for label, key, kind in rows:
        lines.append(f"| {label} | " + " | ".join(cell(n, key, kind) for n in names) + " |")
    lines.append("| 改寫查詢重試的比例 | " + " | ".join(
        pct([int(bool((r.get("checks") or {}).get("retried"))) for r in results[n]]) for n in names) + " |")
    lines.append("| 退路使用率（模型沒呼叫工具） | " + " | ".join(
        pct([int(bool(r["fallback"])) for r in results[n]]) for n in names) + " |")
    lines.append("| 每題秒數（中位數 / P95） | " + " | ".join(lat(n) for n in names) + " |")

    if "baseline" in results and len(names) > 1:
        lines += ["", "和 baseline 的配對比較（同一批題目，差距的 95% 信賴區間不含 0 才算有差）：", ""]
        base = {r["id"]: r for r in results["baseline"]}
        for n in names:
            if n == "baseline":
                continue
            for label, key in (("重點涵蓋率", "coverage"), ("檢索撈到標準小節", "retrieved_gold")):
                pairs = [(base[r["id"]][key], r[key]) for r in results[n]
                         if r.get(key) is not None and base[r["id"]].get(key) is not None]
                if pairs:
                    d = paired_bootstrap([a for a, _ in pairs], [b for _, b in pairs])
                    lines.append(f"- {n} vs baseline：{label}差 {d[0]:+.0%}（{d[1]:+.0%}～{d[2]:+.0%}），n={len(pairs)}")
    by_type = {}
    for n in names:
        for r in results[n]:
            if "coverage" in r:
                by_type.setdefault(r["type"], {}).setdefault(n, []).append(r["coverage"])
    lines += ["", "各題型的重點涵蓋率：", "", "| 題型 | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for t, d in by_type.items():
        lines.append(f"| {t}（{len(next(iter(d.values())))} 題） | " + " | ".join(f"{mean(d.get(n, [])):.0%}" for n in names) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    fake, use_rerank = "--fake" in sys.argv, "--rerank" in sys.argv
    what = args[0] if args else "all"
    types = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--types=")), None)
    if types:                                                  # 例：--types=followup，結果寫到 results/only_followup/
        QUESTIONS = [q for q in ALL_QUESTIONS if q["type"] in types.split(",")]   # noqa: F811
        OUT = OUT / f"only_{types.replace(',', '_')}"           # noqa: F811
        OUT.mkdir(parents=True, exist_ok=True)
    names = args[1:] or ["baseline", "full"]
    OUT.mkdir(parents=True, exist_ok=True)
    if fake:
        INDEX = ROOT / "data" / "eval_index_fake"            # noqa: F811  假模型的索引分開放
        models = FakeModels()
    elif "--gemini" in sys.argv:
        from assistant.llm import GeminiClient
        models = GeminiClient()
        OUT = OUT / "gemini"                                   # noqa: F811  不覆蓋地端的結果
        OUT.mkdir(parents=True, exist_ok=True)
    else:
        from assistant.llm import OllamaClient
        models = OllamaClient()
    stamp = time.strftime("%Y-%m-%d %H:%M")
    model_note = "fake" if fake else f"{models.chat_model}／{models.embed_model}"
    if what in ("retrieval", "all"):
        md = run_retrieval(models, use_rerank) + f"\n\n（{stamp}，{model_note}）\n"
        (OUT / "summary_retrieval.md").write_text(md, encoding="utf-8")
        print(md)
    if what == "components":
        arg = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--models=")), None)
        names = arg.split(",") if arg else (["fake"] if fake else EMBED_MODELS)
        md = run_components(models, names, fake=fake) + f"\n\n（{stamp}，{model_note}）\n"
        (OUT / "summary_components.md").write_text(md, encoding="utf-8")
        print(md)
    if what == "chunking":
        md = run_chunking(models, sweep="--sweep" in sys.argv) + f"\n\n（{stamp}，{model_note}）\n"
        (OUT / "summary_chunking.md").write_text(md, encoding="utf-8")
        print(md)
    if what in ("agent", "all"):
        md = run_agent(models, names, use_rerank) + f"\n\n（{stamp}，{model_note}）\n"
        if hasattr(models, "stats"):
            st_ = models.stats
            md += (f"\nAPI 請求 {st_['requests']} 次、重試 {st_['retries']} 次、等待（限速＋重試）{st_['wait_s']:.0f} 秒；"
                   f"token 輸入 {st_['prompt_tokens']:,}／輸出 {st_['completion_tokens']:,}。"
                   "每題秒數包含限速等待，延遲不能直接和地端比較。\n")
        (OUT / "summary_agent.md").write_text(md, encoding="utf-8")
        print(md)
