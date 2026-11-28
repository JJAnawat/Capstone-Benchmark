"""IFEval-TH: Thai segmentation per the dataset card, checkers, floor, forbidden-words switch."""

import pytest

from bench.ifeval import instructions_util as iu
from bench.tasks import ifeval_th


def test_thai_word_and_sentence_counts():
    assert iu.count_words("ฉันรักภาษาไทย") == 3
    assert iu.count_words("I love Thai food") == 4
    assert iu.count_words("...") == 0  # langdetect raises -> card returns 0
    assert iu.count_sentences("วันนี้อากาศดีมาก ฉันจะไปเที่ยวทะเล") == 2


def item(ids, kwargs, prompt="p"):
    return dict(key=1, prompt=prompt, instruction_id_list=ids, kwargs=kwargs)


@pytest.fixture
def U():
    return ifeval_th._scorer("word_boundary")


def test_number_words_uses_thai_tokens(U):
    it = item(["length_constraints:number_words"], [{"relation": "less than", "num_words": 5}])
    assert ifeval_th.score_one(U, it, "ฉันรักภาษาไทย")["prompt_strict"] is True
    assert ifeval_th.score_one(U, it, "ฉันรักภาษาไทยมากที่สุดในโลกนี้เลยจริงๆ")["prompt_strict"] is False


def test_empty_fails_and_unclosed_fails(U):
    it = item(["punctuation:no_comma", "length_constraints:number_words"],
              [{}, {"relation": "less than", "num_words": 50}])
    assert ifeval_th.score_one(U, it, "")["inst_strict"] == [False, False]
    assert ifeval_th.score_one(U, it, ".")["inst_strict"] == [True, True]
    assert ifeval_th.score_one(U, it, "ok", unclosed=True)["inst_strict"] == [False, False]


def test_forbidden_words_modes():
    it = item(["keywords:forbidden_words"], [{"forbidden_words": ["ปัญหา"]}])
    text = "เรื่องนี้ไม่มีปัญหาเลย"
    assert ifeval_th.score_one(ifeval_th._scorer("word_boundary"), it, text)["prompt_strict"] is True
    assert ifeval_th.score_one(ifeval_th._scorer("substring"), it, text)["prompt_strict"] is False
    en = item(["keywords:forbidden_words"], [{"forbidden_words": ["swift"]}])
    assert ifeval_th.score_one(ifeval_th._scorer("substring"), en, "swiftly done")["prompt_strict"] is True
    ifeval_th._scorer("word_boundary")


@pytest.mark.parametrize("forbidden,text,passes", [
    (["ชื่อ"], "ฉันเชื่อว่าเขาดี", True),            # เชื่อ is not ชื่อ (substring would fail it)
    (["ชื่อ"], "ฉันเชื่อว่าชื่อของเขาดี", False),
    (["ว่าง"], "ระหว่างทางกลับบ้าน", True),          # ระหว่าง is not ว่าง
    (["เปลี่ยนชื่อ"], "เขาเปลี่ยนชื่อแล้ว", False),   # multi-token forbidden word
    (["ทำงานร่วมกัน"], "เราทำงานคนเดียว", True),
    (["swift"], "Taylor Swift sang", False),           # non-Thai words keep lm-eval's regex
])
def test_forbidden_words_pythainlp(forbidden, text, passes):
    it = item(["keywords:forbidden_words"], [{"forbidden_words": forbidden}])
    try:
        assert ifeval_th.score_one(ifeval_th._scorer("pythainlp_word"), it, text)["prompt_strict"] is passes
    finally:
        ifeval_th._scorer("word_boundary")


def test_summarize_rates(U):
    rows = []
    for out in ["ฉันรักภาษาไทย", "a, b"]:
        r = item(["punctuation:no_comma"], [{}])
        r.update(ifeval_th.score_one(U, r, out))
        f = ifeval_th.score_one(U, r, ".")
        r.update(floor_prompt_strict=f["prompt_strict"], floor_inst_strict=f["inst_strict"])
        rows.append(r)
    s = ifeval_th.summarize(rows)
    assert s["prompt_level_strict"] == 0.5 and s["floor_prompt_level_strict"] == 1.0
    assert s["per_instruction_strict"]["punctuation:no_comma"] == {"n": 2, "acc": 0.5}
