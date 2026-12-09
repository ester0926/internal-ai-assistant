"""切塊比較用的程式：overlap 2 句、語意切塊、切塊設定改變時索引要重建。"""
import pytest

from assistant import config
from assistant.kb import (KnowledgeBase, adjacent_distances, load_chunks, semantic_split, split_section,
                          units_of)
from conftest import FakeEmbedder

TEXT = "第一句說明很長的內容。第二句說明很長的內容。第三句說明很長的內容。第四句說明很長的內容。第五句說明很長的內容。"


def test_overlap_two_sentences():
    pieces = split_section(TEXT, size=40, overlap=2)
    assert len(pieces) >= 2
    for a, b in zip(pieces, pieces[1:]):
        assert a.split("\n")[-2:] == b.split("\n")[:2]          # 相鄰兩塊共用兩句


def test_semantic_split_breaks_where_topic_changes():
    units = units_of("貓喜歡睡覺。貓也喜歡曬太陽。報帳要附發票。報帳期限三十天。")
    vecs = [[1, 0], [0.95, 0.05], [0, 1], [0.05, 0.95]]           # 前兩句一個主題，後兩句另一個
    pieces = semantic_split(units, vecs, threshold=0.5, size=200)
    assert pieces == ["貓喜歡睡覺。\n貓也喜歡曬太陽。", "報帳要附發票。\n報帳期限三十天。"]


def test_semantic_split_still_respects_size_limit():
    units = units_of(TEXT)
    vecs = [[1, 0]] * len(units)                                   # 語意都一樣：只靠字數上限斷開
    pieces = semantic_split(units, vecs, threshold=0.5, size=30)
    assert len(pieces) >= 2 and all(len(p) <= 30 for p in pieces)


def test_semantic_split_keeps_table_header():
    units = units_of("| 產品 | 結果 |\n|---|---|\n| A | 通過 |\n| B | 失效 |")
    pieces = semantic_split(units, [[1, 0], [0, 1]], threshold=0.5, size=200)
    assert len(pieces) == 2 and all(p.startswith("| 產品 | 結果 |") for p in pieces)


def test_adjacent_distances():
    d = adjacent_distances([[1, 0], [1, 0], [0, 1]])
    assert d[0] == pytest.approx(0.0, abs=1e-6) and d[1] == pytest.approx(1.0, abs=1e-6)


def test_semantic_threshold_comes_from_corpus_percentile():
    info, cache = {}, {}
    chunks = load_chunks(method="semantic", embedder=FakeEmbedder(), breakpoint_pct=50, unit_cache=cache, info=info)
    assert 0 <= info["threshold"] <= 2 and info["units"] == len(cache)
    low = load_chunks(method="semantic", embedder=FakeEmbedder(), breakpoint_pct=50, unit_cache=cache)
    high = load_chunks(method="semantic", embedder=FakeEmbedder(), breakpoint_pct=95, unit_cache=cache)
    assert len(low) >= len(high)                                    # 門檻越低，斷點越多
    assert {c.doc_id for c in chunks} == {c.doc_id for c in load_chunks()}   # 每份文件都還在


def test_semantic_needs_embedder_and_method_is_checked():
    with pytest.raises(ValueError):
        load_chunks(method="semantic")
    with pytest.raises(ValueError):
        load_chunks(method="paragraph")


def test_index_is_rebuilt_when_chunking_settings_change(tmp_path):
    emb = FakeEmbedder()
    kb1 = KnowledgeBase.load_or_build(emb, index_dir=tmp_path / "idx", overlap=0)
    assert kb1.overlap == 0
    kb2 = KnowledgeBase.load_or_build(emb, index_dir=tmp_path / "idx", overlap=2)
    assert kb2.overlap == 2                                         # 設定不同：不能沿用舊索引
    kb3 = KnowledgeBase.load_or_build(emb, index_dir=tmp_path / "idx", method="semantic")
    assert kb3.method == "semantic" and kb3.threshold is not None
    kb4 = KnowledgeBase.load(emb, index_dir=tmp_path / "idx")
    assert (kb4.method, kb4.threshold) == ("semantic", kb3.threshold)
    assert not hasattr(KnowledgeBase.load_or_build(emb, index_dir=tmp_path / "idx", method="semantic"),
                       "embedded_now")                              # 設定相同：直接載入，不重建


def test_semantic_index_searches_and_reuses_unit_cache(tmp_path):
    emb = FakeEmbedder()
    kb = KnowledgeBase.build(emb, index_dir=tmp_path / "idx", method="semantic")
    assert kb.build_info["unit_embeds"] > 0
    again = KnowledgeBase.build(emb, index_dir=tmp_path / "idx", method="semantic")
    assert again.build_info["unit_embeds"] == 0 and again.embedded_now == 0
    hit = kb.search("國內出差住宿每晚上限", "employee", k=1)[0]
    assert hit.doc_id == "POL-003"
    assert config.SEMANTIC_BREAKPOINT_PCT == 95
