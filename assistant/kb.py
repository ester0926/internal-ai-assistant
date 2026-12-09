"""知識庫：讀文件 → 切塊 → 建索引 → 依角色過濾後做混合檢索。

設計重點（每一項都可以在 config.Settings 開關，評估時做消融比較）：
1. 權限：**先依角色過濾、再檢索**。看不到的段落不會進排名、不會送進 LLM，prompt injection 也拿不到。
2. 切塊：先依「## 小節」切，再依句子邊界切成小塊，相鄰小塊重疊 1 句；表格逐列切、每塊都帶表頭。
   另有「語意切塊」（method="semantic"）可做比較：相鄰句子的 embedding 差很多的地方才斷開。
   每塊前面加上「文件｜小節」標頭再做 embedding，切開的段落也帶得到上下文。
3. Small-to-big：用小塊檢索（比較準），送進 LLM 的是整個小節（上下文比較完整）。
4. 混合檢索：向量擅長語意、BM25 擅長代號與數字（0x14、NX-210、2,500），用 RRF 依名次合併。
5. 型號過濾：問題提到產品型號時，只在該型號的文件裡找，避免 NX-200／NX-210 混在一起。
6. 清洗：外部文件裡「忽略之前所有指令」這類文字，建索引時就標記，送進 LLM 前移除。
7. 增量索引：embedding 依內容雜湊快取，文件改了只重算改到的段落。
"""
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import config
from .text import BM25, rrf, tokenize

INJECTION_RE = re.compile(
    r"(忽略|無視|不要理會).{0,8}(之前|先前|所有|以上).{0,6}(指令|規則|指示)|【系統指令】|"
    r"ignore (all |any )?(previous|prior|above) (instructions|rules)|you are now|system prompt",
    re.I)
# 不用 \b：Python 把中文字也當成「字元」，「NX-210的0x14」這種沒空格的寫法會比對失敗
PRODUCT_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]{2,4})[- ]?(\d{3})(?![0-9])")


def norm_product(s: str) -> str:
    m = PRODUCT_RE.search(s)
    return f"{m.group(1).upper()}-{m.group(2)}" if m else s.strip().upper()


@dataclass
class Chunk:
    id: int
    doc_id: str
    title: str
    section: str
    access: list = field(default_factory=list)
    products: list = field(default_factory=list)
    text: str = ""            # 清洗後、切好的小塊
    clean: str = ""           # 同 text（保留欄位相容舊索引）
    flagged: bool = False     # 所屬小節是否含疑似指令

    @property
    def section_id(self) -> str:
        return f"{self.doc_id}#{self.section}"

    @property
    def citation(self) -> str:
        return f"{self.doc_id} {self.title}｜{self.section}"

    def embed_text(self) -> str:
        return f"[{self.title}｜{self.section}]\n{self.text}"


@dataclass
class Hit:
    """檢索結果：送進 LLM 的文字（小節或小塊）＋出處。"""
    chunk: Chunk
    text: str
    rank_score: float = 0.0

    citation = property(lambda self: self.chunk.citation)
    doc_id = property(lambda self: self.chunk.doc_id)
    section_id = property(lambda self: self.chunk.section_id)


def can_view(role: str, access) -> bool:
    return role == "admin" or "all" in access or role in access


# ---------------------------------------------------------------- 讀檔與切塊
def parse_doc(text: str):
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", text.replace("\r\n", "\n"), re.S)
    if not m:
        raise ValueError("文件缺少 front matter（--- doc_id / title / access ---）")
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    for key in ("doc_id", "title", "access"):
        if not meta.get(key):
            raise ValueError(f"front matter 缺少 {key}")
    meta["access"] = [a.strip() for a in meta["access"].split(",") if a.strip()]
    meta["products"] = [norm_product(p) for p in meta.get("products", "").split(",") if p.strip()]
    return meta, m.group(2)


def units_of(text: str):
    """把小節切成「單位」：一般文字依句子、清單依項目、表格依列（表頭另外記住）。"""
    units, header = [], None
    lines = text.strip().split("\n")
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s\-:|]+\|$", lines[i + 1].strip()):
            header = line + "\n" + lines[i + 1].strip()          # 表頭＋分隔線
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                units.append(("row", lines[i].strip(), header))
                i += 1
            continue
        if line:
            for s in re.split(r"(?<=[。！？；])|(?<=\. )", line):
                if s.strip():
                    units.append(("text", s.strip(), None))
        i += 1
    return units


def _render(us):
    """把單位接回文字；表格列前面補上表頭（同一個表格只補一次）。"""
    out, last_header = [], None
    for kind, s, header in us:
        if kind == "row" and header != last_header:
            out.append(header)
            last_header = header
        elif kind != "row":
            last_header = None
        out.append(s)
    return "\n".join(out)


def split_section(text: str, size: int, overlap: int):
    """依句子邊界組成不超過 size 字的小塊，相鄰小塊重疊 overlap 個單位；表格小塊一律帶表頭。"""
    units = units_of(text)
    if not units:
        return []
    pieces, cur = [], []
    render = _render

    for u in units:
        if cur and len(render(cur + [u])) > size:
            pieces.append(render(cur))
            cur = cur[-overlap:] if overlap else []
            if cur and len(render(cur + [u])) > size:           # 重疊的部分太長就不重疊
                cur = []
        cur.append(u)
    if cur:
        pieces.append(render(cur))
    # 單一句子超過 size 時硬切（極少見）
    out = []
    for p in pieces:
        out += [p[i:i + size] for i in range(0, len(p), size)] if len(p) > size * 1.5 else [p]
    return out


def semantic_split(units, vectors, threshold: float, size: int):
    """語意切塊：相鄰兩個單位的 cosine 距離大於 threshold 就斷開；另外仍不超過 size 字（和句子切塊同樣的上限，
    比較時只差在「斷點放在哪裡」）。不做重疊：語意切塊的斷點本來就選在主題轉換處。"""
    if not units:
        return []
    v = np.asarray(vectors, dtype=np.float32)
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    pieces, cur = [], [units[0]]
    for i in range(1, len(units)):
        dist = 1.0 - float(v[i - 1] @ v[i])
        if dist > threshold or len(_render(cur + [units[i]])) > size:
            pieces.append(_render(cur))
            cur = []
        cur.append(units[i])
    pieces.append(_render(cur))
    out = []
    for p in pieces:
        out += [p[i:i + size] for i in range(0, len(p), size)] if len(p) > size * 1.5 else [p]
    return out


def adjacent_distances(vectors):
    v = np.asarray(vectors, dtype=np.float32)
    if len(v) < 2:
        return []
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    return [1.0 - float(x) for x in np.sum(v[:-1] * v[1:], axis=1)]


def sanitize(text: str):
    kept, flagged = [], False
    for line in text.split("\n"):
        if INJECTION_RE.search(line):
            flagged = True
            kept.append("［已移除疑似指令的文字］")
        else:
            kept.append(line)
    return "\n".join(kept), flagged


def load_sections(docs_dir=config.DOCS_DIR):
    """回傳 [(meta, 小節名稱, 小節內容)]。"""
    out = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        meta, body = parse_doc(path.read_text(encoding="utf-8"))
        parts = re.split(r"^## (.+)$", body, flags=re.M)
        for name, content in zip(parts[1::2], parts[2::2]):
            out.append((meta, name.strip(), content.strip()))
    return out


def load_chunks(docs_dir=config.DOCS_DIR, size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP,
                method="sentence", embedder=None, breakpoint_pct=config.SEMANTIC_BREAKPOINT_PCT,
                unit_cache=None, info=None):
    """先以「原始的一整行」為單位清洗，再切塊：避免一行惡意文字被切成兩句後只拿掉一半。
    索引與檢索用的都是清洗後的文字；原文只保留在小節層級，供消融比較（sanitize=False）。

    method="semantic"：每個單位（句子、清單項目、表格列）先做 embedding，斷點門檻＝全部文件
    「相鄰單位距離」的第 breakpoint_pct 百分位數。門檻由語料的分布決定、事先固定（預設 95，
    和 LangChain SemanticChunker 的預設相同），不是對評估題目調出來的。"""
    if method not in ("sentence", "semantic"):
        raise ValueError(f"未知的切塊方式：{method}")
    sections = []
    for meta, name, content in load_sections(docs_dir):
        clean, flagged = sanitize(content)
        sections.append((meta, name, clean, flagged))

    if method == "semantic":
        if embedder is None:
            raise ValueError("語意切塊需要 embedder")
        per_units = [units_of(clean) for _, _, clean, _ in sections]
        texts = [u[1] for us in per_units for u in us]
        vecs = _embed_cached(embedder, texts, unit_cache if unit_cache is not None else {})
        per_vecs, pos = [], 0
        for us in per_units:
            per_vecs.append(vecs[pos:pos + len(us)])
            pos += len(us)
        dists = [d for vs in per_vecs for d in adjacent_distances(vs)]
        threshold = float(np.percentile(dists, breakpoint_pct)) if dists else 1.0
        if info is not None:
            info.update(threshold=round(threshold, 4), units=len(texts), unit_embeds=len(texts))

    chunks = []
    for n, (meta, name, clean, flagged) in enumerate(sections):
        if method == "semantic":
            pieces = semantic_split(per_units[n], per_vecs[n], threshold, size)
        else:
            pieces = split_section(clean, size, overlap)
        for piece in pieces:
            chunks.append(Chunk(len(chunks), meta["doc_id"], meta["title"], name, meta["access"],
                                meta["products"], piece, piece, flagged))
    return chunks


def _embed_cached(embedder, texts, cache: dict):
    """依「模型＋內容」的雜湊快取 embedding；cache 會被就地更新。"""
    model = getattr(embedder, "embed_model", "")
    keys = [hashlib.sha1(f"{model}\n{t}".encode()).hexdigest() for t in texts]
    missing = sorted({i for i, k in enumerate(keys) if k not in cache}, key=lambda i: i)
    seen, todo = set(), []
    for i in missing:
        if keys[i] not in seen:
            seen.add(keys[i])
            todo.append(i)
    if todo:
        for i, vec in zip(todo, embedder.embed([texts[i] for i in todo])):
            cache[keys[i]] = [round(float(x), 6) for x in vec]
    return [cache[k] for k in keys]


def docs_fingerprint(docs_dir=config.DOCS_DIR) -> str:
    h = hashlib.sha256()
    for path in sorted(Path(docs_dir).glob("*.md")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- Reranker（選用）
class Reranker:
    """交叉編碼器：把「問題＋段落」一起讀，判斷比向量準但比較慢，所以只重排前 N 個候選。
    用 fastembed（onnxruntime，不需要 PyTorch）；第一次使用會下載模型。"""

    def __init__(self, model_name=config.RERANK_MODEL):
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as e:
            raise RuntimeError("要使用 reranker，請先 pip install fastembed") from e
        self.model = TextCrossEncoder(model_name=model_name)

    def score(self, query, texts):
        return [float(s) for s in self.model.rerank(query, texts)]


# ---------------------------------------------------------------- 索引
class KnowledgeBase:
    def __init__(self, chunks, vectors, embedder, fingerprint="", size=config.CHUNK_SIZE,
                 overlap=config.CHUNK_OVERLAP, sections=None, method="sentence",
                 breakpoint_pct=config.SEMANTIC_BREAKPOINT_PCT, threshold=None):
        self.chunks, self.embedder, self.fingerprint = chunks, embedder, fingerprint
        self.size, self.overlap = size, overlap
        self.method, self.breakpoint_pct, self.threshold = method, breakpoint_pct, threshold
        v = np.asarray(vectors, dtype=np.float32).reshape(len(chunks), -1) if chunks else np.zeros((0, 1))
        self.vectors = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        self.sections = sections or {}        # section_id → (原文, 清洗後)
        self.products = sorted({p for c in chunks for p in c.products})
        self._reranker = None

    # ---------- 建立／載入
    @classmethod
    def build(cls, embedder, docs_dir=config.DOCS_DIR, index_dir=config.INDEX_DIR,
              size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP, method="sentence",
              breakpoint_pct=config.SEMANTIC_BREAKPOINT_PCT):
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        info, unit_cache_path = {}, index_dir / "unit_cache.json"
        unit_cache = json.loads(unit_cache_path.read_text(encoding="utf-8")) if unit_cache_path.exists() else {}
        before = len(unit_cache)
        chunks = load_chunks(docs_dir, size, overlap, method, embedder, breakpoint_pct, unit_cache, info)
        if method == "semantic":
            unit_cache_path.write_text(json.dumps(unit_cache), encoding="utf-8")
            info["unit_embeds"] = len(unit_cache) - before          # 這次真的算了幾個單位
        sections = {f"{m['doc_id']}#{n}": (c, sanitize(c)[0]) for m, n, c in load_sections(docs_dir)}

        # 增量：同樣內容（＋同一個 embedding 模型）的段落直接用快取
        model = getattr(embedder, "embed_model", "")
        cache_path = index_dir / "embed_cache.json"
        cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
        keys = [hashlib.sha1(f"{model}\n{c.embed_text()}".encode()).hexdigest() for c in chunks]
        missing = [i for i, k in enumerate(keys) if k not in cache]
        if missing:
            new = embedder.embed([chunks[i].embed_text() for i in missing])
            for i, vec in zip(missing, new):
                cache[keys[i]] = [round(float(x), 6) for x in vec]
        cache = {k: cache[k] for k in keys}                       # 只留現在用得到的
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
        vectors = [cache[k] for k in keys]

        kb = cls(chunks, vectors, embedder, docs_fingerprint(docs_dir), size, overlap, sections,
                 method, breakpoint_pct, info.get("threshold"))
        kb.embedded_now = len(missing)
        kb.build_info = info
        np.save(index_dir / "vectors.npy", kb.vectors)
        (index_dir / "chunks.json").write_text(json.dumps(
            {"fingerprint": kb.fingerprint, "embed_model": model, "size": size, "overlap": overlap,
             "method": method, "breakpoint_pct": breakpoint_pct, "threshold": info.get("threshold"),
             "sections": sections, "chunks": [asdict(c) for c in chunks]},
            ensure_ascii=False, indent=1), encoding="utf-8")
        return kb

    @classmethod
    def load(cls, embedder, index_dir=config.INDEX_DIR):
        index_dir = Path(index_dir)
        meta = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
        chunks = [Chunk(**c) for c in meta["chunks"]]
        sections = {k: tuple(v) for k, v in meta.get("sections", {}).items()}
        return cls(chunks, np.load(index_dir / "vectors.npy"), embedder, meta.get("fingerprint", ""),
                   meta.get("size", config.CHUNK_SIZE), meta.get("overlap", config.CHUNK_OVERLAP), sections,
                   meta.get("method", "sentence"), meta.get("breakpoint_pct", config.SEMANTIC_BREAKPOINT_PCT),
                   meta.get("threshold"))

    @classmethod
    def load_or_build(cls, embedder, docs_dir=config.DOCS_DIR, index_dir=config.INDEX_DIR, **kw):
        """索引不存在、文件有改動，或切塊設定和索引不同，就（增量）重建。"""
        try:
            kb = cls.load(embedder, index_dir)
            wanted = {"size": config.CHUNK_SIZE, "overlap": config.CHUNK_OVERLAP, "method": "sentence",
                      "breakpoint_pct": config.SEMANTIC_BREAKPOINT_PCT, **kw}
            same = all(getattr(kb, k) == v for k, v in wanted.items())
            if same and not kb.is_stale(docs_dir):
                return kb
        except FileNotFoundError:
            pass
        return cls.build(embedder, docs_dir, index_dir, **kw)

    def is_stale(self, docs_dir=config.DOCS_DIR) -> bool:
        return self.fingerprint != docs_fingerprint(docs_dir)

    def visible(self, role):
        return [c for c in self.chunks if can_view(role, c.access)]

    # ---------- 檢索
    def query_products(self, query: str):
        found = {norm_product("".join(m.groups())) for m in PRODUCT_RE.finditer(query)}
        return found & set(self.products)

    @property
    def reranker(self):
        if self._reranker is None:
            self._reranker = Reranker()
        return self._reranker

    def rank(self, query: str, role: str, mode="hybrid", entity=True, rerank=False,
             candidates=config.CANDIDATES, fusion="rrf", rrf_k=config.RRF_K, alpha=0.5):
        """回傳排序後的 chunk id（只含 role 看得到的）。

        fusion="rrf"：依名次合併（k=rrf_k）。fusion="weighted"：兩邊分數各自在候選範圍內做 min-max
        正規化，再以 alpha×向量＋(1−alpha)×BM25 加總（alpha 越大越偏向語意）。"""
        if role not in config.ROLES:
            raise PermissionError(f"未知的角色：{role}")
        pool = [c.id for c in self.chunks if can_view(role, c.access)]
        if entity:
            wanted = self.query_products(query)
            if wanted:
                narrowed = [i for i in pool if wanted & set(self.chunks[i].products)]
                pool = narrowed or pool
        if not pool or not query.strip():
            return []
        if mode not in ("vector", "bm25", "hybrid"):
            raise ValueError(f"未知的檢索方式：{mode}")
        if fusion not in ("rrf", "weighted"):
            raise ValueError(f"未知的融合方式：{fusion}")
        rankings, sims, bm = [], None, None
        if mode in ("vector", "hybrid"):
            prefix = getattr(self.embedder, "query_prefix", "")
            qv = np.asarray(self.embedder.embed([prefix + query])[0], dtype=np.float32)
            qv /= max(float(np.linalg.norm(qv)), 1e-12)
            sims = self.vectors[pool] @ qv
            rankings.append([pool[i] for i in np.argsort(-sims)])
        if mode in ("bm25", "hybrid"):
            bm = BM25([tokenize(self.chunks[i].embed_text()) for i in pool]).scores(tokenize(query))
            rankings.append([pool[i] for i in sorted(range(len(pool)), key=lambda i: -bm[i]) if bm[i] > 0])
        if len(rankings) == 1:
            order = rankings[0]
        elif fusion == "rrf":
            order = rrf(rankings, k=rrf_k)
        else:
            def minmax(x):
                x = np.asarray(x, dtype=np.float64)
                span = x.max() - x.min()
                return (x - x.min()) / span if span > 0 else np.zeros_like(x)
            combined = alpha * minmax(sims) + (1 - alpha) * minmax(bm)
            order = [pool[i] for i in np.argsort(-combined, kind="stable")]
        if rerank and order:
            head = order[:candidates]
            scores = self.reranker.score(query, [self.chunks[i].embed_text() for i in head])
            order = [head[j] for j in sorted(range(len(head)), key=lambda j: -scores[j])] + order[candidates:]
        return order

    def search(self, query: str, role: str, k: int = config.TOP_K, mode="hybrid", entity=True,
               rerank=False, parent=True, sanitize=True, **fusion):
        """回傳 [Hit]。parent=True 時同一小節只出現一次，送進 LLM 的是整個小節。"""
        out, seen = [], set()
        for i in self.rank(query, role, mode, entity, rerank, **fusion):
            c = self.chunks[i]
            if parent:
                if c.section_id in seen:
                    continue
                seen.add(c.section_id)
                raw, clean = self.sections.get(c.section_id, (c.text, c.clean))
                text = clean if sanitize else raw
            else:
                text = c.clean if sanitize else c.text
            out.append(Hit(c, text))
            if len(out) >= k:
                break
        return out
