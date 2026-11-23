"""斷詞、BM25、RRF。沿用 rag-project-qa 的 hybrid.py（已在 40 題評估上驗證過）。"""
import math
import re
from collections import Counter

_CJK = r"[一-鿿]"
_TOKEN_RE = re.compile(rf"{_CJK}+|[a-z0-9_.\-/]+")


def normalize(text: str) -> str:
    text = text.lower().replace("，", ",")
    text = re.sub(r"(\d),(\d{3})", r"\1\2", text)     # 50,000 → 50000
    text = text.replace("-", "")                       # nx-200 → nx200、qa-001 → qa001
    return text


def tokenize(text: str):
    """中文用字元 bigram（不需要斷詞字典）；英文與數字保留整個詞（nx200、0x14、htol）。"""
    toks = []
    for m in _TOKEN_RE.finditer(normalize(text)):
        w = m.group(0)
        if re.match(_CJK, w):
            toks += [w[i:i + 2] for i in range(len(w) - 1)] or [w]
        else:
            w = w.strip(".-/")
            if w:
                toks.append(w)
    return toks


class BM25:
    """Okapi BM25（k1=1.5, b=0.75）。"""

    def __init__(self, corpus_tokens, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(t) for t in corpus_tokens]
        self.len = [len(t) for t in corpus_tokens]
        self.avgdl = sum(self.len) / max(len(self.len), 1)
        n = len(corpus_tokens)
        df = Counter(w for t in corpus_tokens for w in set(t))
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query_tokens):
        out = []
        for tf, dl in zip(self.tf, self.len):
            s = 0.0
            for w in query_tokens:
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out.append(s)
        return out


def rrf(rankings, k=60):
    """Reciprocal Rank Fusion：只看名次合併多個排名，不用調不同分數的尺度。"""
    score = Counter()
    for ranking in rankings:
        for r, idx in enumerate(ranking, 1):
            score[idx] += 1 / (k + r)
    return [idx for idx, _ in score.most_common()]


def bigrams(s: str):
    s = re.sub(r"\s+", "", s.lower())
    return {s[i:i + 2] for i in range(len(s) - 1)}


def overlap(answer: str, passage: str) -> float:
    """回答的字元 bigram 有多少比例出現在段落裡：用來估計回答主要依據哪一段（近似值）。"""
    a = bigrams(re.sub(r"\[\d+\]", "", answer))
    return len(a & bigrams(passage)) / len(a) if a else 0.0


REFUSE = ("沒有提到", "未提到", "沒有相關", "沒有說明", "無法得知", "沒有足夠依據", "看不到相關")


def refused(text: str) -> bool:
    return any(w in text for w in REFUSE)


def support_rate(answer: str, passages) -> float:
    """回答的每一句，和任一段參考資料的字元 bigram 重疊 ≥ 50%，或句中的數字與代號都出現在資料裡，就算「有依據」。
    近似的忠實度：字面重疊的部分和 rag-project-qa 的定義相同。"""
    body = re.sub(r"\[\d+\]", "", answer)
    sents = [s for s in re.split(r"[。！？\n]", body) if len(s.strip()) >= 6]
    if not sents:
        return 1.0
    ctx = [bigrams(p) for p in passages]
    if not ctx:
        return 0.0
    flat = _numbers_text(" ".join(passages))
    ok = 0
    for s in sents:
        b = bigrams(s)
        if b and max(len(b & c) / len(b) for c in ctx) >= 0.5:
            ok += 1
            continue
        # 字面重疊不夠時，再看句子裡的數字與代號是不是都出現在資料裡：
        # 處理「滿一年 7 天」對「滿 1 年給 7 天」、中文回答對英文表格「3.9」這類改寫（第一輪評估發現的誤判）
        nums = NUM_RE.findall(PRODUCT_CODE.sub(" ", _numbers_text(s)))   # 型號是主詞，不是要核對的數據
        if nums and all(n in flat for n in nums):
            ok += 1
    return ok / len(sents)


NUM_RE = re.compile(r"0x[0-9a-f]+|\d+(?:\.\d+)?")
PRODUCT_CODE = re.compile(r"(?<![a-z0-9])[a-z]{2,4}-?\d{3}(?![0-9])")   # 不用 \b：中文字也算「字元」


def _numbers_text(s: str) -> str:
    return re.sub(r"(?<=\d),(?=\d)", "", s.lower())
