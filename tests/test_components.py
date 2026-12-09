"""元件替換：融合方式（RRF k、加權）與 embedding 模型的查詢前綴。"""
import pytest

from assistant import config
from assistant.llm import OllamaClient
from conftest import FakeEmbedder


def test_weighted_fusion_extremes_match_single_retrievers(kb):
    q, role = "NX-210 的 0x14 暫存器", "rd"
    vec = kb.rank(q, role, mode="vector")
    bm = kb.rank(q, role, mode="bm25")
    assert kb.rank(q, role, fusion="weighted", alpha=1.0)[:3] == vec[:3]     # 全部權重給向量 ＝ 純向量
    w0 = kb.rank(q, role, fusion="weighted", alpha=0.0)
    assert w0[:len(bm)][:3] == bm[:3]                                         # 全部權重給 BM25 ＝ 純 BM25


def test_rrf_k_and_fusion_are_passed_through_search(kb):
    a = [h.section_id for h in kb.search("國內出差住宿上限", "employee", k=5, fusion="rrf", rrf_k=10)]
    b = [h.section_id for h in kb.search("國內出差住宿上限", "employee", k=5, fusion="weighted", alpha=0.5)]
    assert a and b and a[0].startswith("POL-003") and b[0].startswith("POL-003")
    with pytest.raises(ValueError):
        kb.rank("出差", "employee", fusion="max")


def test_fusion_still_respects_role_and_product_filters(kb):
    for kw in (dict(fusion="weighted", alpha=0.3), dict(fusion="rrf", rrf_k=100)):
        docs = {h.doc_id for h in kb.search("NX-200 暫存器", "employee", k=10, **kw)}
        assert not docs & {"RD-001", "RD-002", "RD-003", "RD-004"}          # 權限過濾不受融合方式影響
        rd = {h.doc_id for h in kb.search("NX-210 的 0x14", "rd", k=10, **kw)}
        assert not rd & {"RD-001", "RD-002"}                                 # 型號過濾也還在


class PrefixEmbedder(FakeEmbedder):
    query_prefix = "query: "

    def __init__(self):
        self.seen = []

    def embed(self, texts):
        self.seen += list(texts)
        return super().embed(texts)


def test_query_prefix_is_added_to_queries_only(kb):
    emb, original = PrefixEmbedder(), kb.embedder
    kb.embedder = emb
    try:
        kb.rank("特休幾天", "employee")
    finally:
        kb.embedder = original                     # kb 是共用的 fixture，測完要還原
    assert emb.seen == ["query: 特休幾天"]


def test_query_prefix_follows_model_card():
    assert OllamaClient(embed_model="bge-m3").query_prefix == ""
    assert OllamaClient(embed_model="snowflake-arctic-embed2").query_prefix == "query: "
    assert OllamaClient(embed_model="qwen3-embedding:0.6b").query_prefix.startswith("Instruct:")
    assert config.RRF_K == 60
