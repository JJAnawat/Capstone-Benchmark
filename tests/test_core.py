"""think stripping, chat template, store, pilot selection, GPU sizing, sampling fields."""

import pytest

from bench import chat, gen, runner, store
from bench.think import strip_think


@pytest.mark.parametrize("text,clean,unclosed", [
    ("plain answer\n", "plain answer\n", False),
    ("<think>a\nb</think>\n\nanswer", "answer", False),
    ("<think>x</think>A<think>y</think>B", "AB", False),
    ("<think>never closed", "", True),
    ("answer <think>dangling", "answer", True),
    ("reasoning only</think> final", "final", False),
])
def test_strip_think(text, clean, unclosed):
    assert strip_think(text) == (clean, unclosed)


def test_template_and_probe(cfg, tok):
    m = cfg["model"]
    assert chat.render(m["chat_template"], "สวัสดี") == "User: สวัสดี\nAssistant:"
    p = chat.probe(tok, m)
    assert p["ids"] == [ord(c) for c in "User: สวัสดี\nAssistant:"] and p["native_ids"] is None
    bad = dict(m, chat_template="ผู้ใช้: {content}\nผู้ช่วย:")
    with pytest.raises(ValueError):
        chat.probe(tok, bad)


def test_store_roundtrip_and_torn_line(tmp_path):
    p = tmp_path / "x.jsonl"
    store.append_jsonl(p, [{"id": "a", "t": "ไทย"}, {"id": "b"}])
    with open(p, "a", encoding="utf-8") as f:
        f.write('{"id": "c", "trunc')
    assert store.done_ids(p) == {"a", "b"}
    q = tmp_path / "u.jsonl"
    store.write_jsonl(q, [{"id": "a", "t": "line sep\x85next\x0bvt"}])
    assert store.read_jsonl(q)[0]["t"] == "line sep\x85next\x0bvt"
    assert b"\r" not in p.read_bytes()
    store.write_json(tmp_path / "s.json", {"k": 1})
    assert (tmp_path / "s.json").read_text(encoding="utf-8") == '{\n  "k": 1\n}'


def test_pilot_fixed_and_stratified():
    items = [dict(id=i, g="safe" if i < 25 else "unsafe") for i in range(45)]
    a = runner.pilot(items, 20, 42, strata=lambda it: it["g"])
    assert a == runner.pilot(items, 20, 42, strata=lambda it: it["g"])
    assert sum(it["g"] == "safe" for it in a) == 10 and [it["id"] for it in a] == sorted(it["id"] for it in a)
    assert len(runner.pilot(items, 20, 42)) == 20


def test_memory_utilization_waits_then_caps():
    readings = iter([(3.0, 40.0), (30.0, 40.0)])
    slept = []
    vcfg = dict(gpu_memory_utilization_max=0.3, gpu_memory_min_gb=4, free_memory_margin_gb=2, wait_seconds=1)
    assert gen.memory_utilization(vcfg, query=lambda: next(readings), sleep=slept.append) == 0.3
    assert slept == [1]
    assert gen.memory_utilization(vcfg, query=lambda: (10.0, 40.0)) == 0.2


def test_sampling_fields_complete(cfg):
    f = gen.sampling_fields(cfg["decoding"], 100, 42)
    assert f["temperature"] == 0.0 and f["repetition_penalty"] == 1.0 and f["max_tokens"] == 100
    assert set(f) >= {"n", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "seed"}


def test_budget_and_context_errors(make_ctx):
    ctx = make_ctx("xstest")
    ok, bad = runner.prepare_prompts(ctx, [dict(id="s", prompt="hi"), dict(id="l", prompt="x" * 1700),
                                           dict(id="x", prompt="x" * 2100)])
    assert ok[0]["budget"] == 512 and ok[1]["budget"] == 2048 - ok[1]["prompt_tokens"]
    assert [b["id"] for b in bad] == ["x"]


def test_report_existing_and_pending(tmp_path):
    from bench import report
    rows = report.existing_rows()
    assert len(rows) == 18 and rows[0] == ["MCTest", "accuracy (final letter)", "600", "0.25", "0.14"]
    new = report.new_rows(tmp_path, "none")
    assert len(new) == 5 and all(r[-1] == "pending" for r in new)
    report.write(rows + new, tmp_path / "out")
    assert (tmp_path / "out" / "baseline_table.md").read_text(encoding="utf-8").count("\n") == 25


def test_recompose_sara_am_in_merge():
    from bench.think import recompose_sara_am
    assert recompose_sara_am("คําตอบ จมน้ํา") == "คำตอบ จมน้ำ"
    items = [dict(id="a", prompt="q", prompt_ids=[1], prompt_tokens=1, budget=5)]
    gens = {"a": dict(output=" คําตอบ", generated_tokens=2, finish_reason="stop")}
    row = runner.merge(items, gens)[0]
    assert row["output"] == " คําตอบ" and row["output_clean"] == " คำตอบ"
    assert runner.merge(items, gens, sara_am=False)[0]["output_clean"] == " คําตอบ"
