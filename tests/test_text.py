from assistant.text import refused, support_rate, tokenize


def test_support_rate_counts_sentences_found_in_context():
    ctx = ["到職滿 6 個月給 3 天；滿 1 年給 7 天；滿 2 年給 10 天。"]
    assert support_rate("滿 1 年給 7 天 [1]。滿 2 年給 10 天。", ctx) == 1.0
    assert support_rate("滿 1 年給 7 天。公司每年另外發放三萬元旅遊補助金。", ctx) == 0.5
    assert support_rate("短", ctx) == 1.0                         # 沒有可判斷的句子
    assert support_rate("滿 1 年給 7 天。", []) == 0.0


def test_refused_detects_common_phrases():
    assert refused("資料中沒有提到。") and refused("資料中沒有足夠依據回答這個問題")
    assert not refused("滿 1 年給 7 天。")


def test_tokenize_keeps_codes_and_numbers():
    toks = tokenize("NX-210 的 0x14 暫存器，金額 50,000 元")
    assert {"nx210", "0x14", "50000"} <= set(toks) and "暫存" in toks
