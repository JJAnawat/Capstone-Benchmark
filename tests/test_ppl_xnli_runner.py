"""Perplexity windows and NLL, lm-eval sample conversion, generative flow with resume."""

import math

import pytest
import torch

from bench import runner, store
from bench.tasks import thai_ppl, xnli_th


@pytest.mark.parametrize("n,w,s", [(2, 2048, 512), (2048, 2048, 512), (2049, 2048, 512), (5000, 2048, 512),
                                   (10, 4, 2), (11, 4, 3)])
def test_windows_score_each_token_once(n, w, s):
    scored = []
    for begin, end, n_new in thai_ppl.windows(n, w, s):
        assert end - begin <= w and n_new <= end - begin - 1
        scored += list(range(end - n_new, end))
    assert scored == list(range(1, n))


class Uniform(torch.nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.vocab, self.p = vocab, torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return type("O", (), {"logits": torch.zeros(x.shape[0], x.shape[1], self.vocab)})()


def test_uniform_model_ppl_is_vocab():
    ids = list(range(1, 30))
    nll, n = thai_ppl.article_nll(Uniform(50), ids, window=8, stride=3, torch=torch)
    assert n == 28 and math.isclose(math.exp(nll / n), 50, rel_tol=1e-5)


def test_xnli_sample_to_item():
    s = dict(doc_id=7, doc=dict(premise="ก", hypothesis="ข", label=2), target=2, acc=1.0,
             arguments=[("", " ก, ถูกต้อง? ใช่, ข"), ("", " ก, ถูกต้อง? ดังนั้น, ข"), ("", " ก, ถูกต้อง? ไม่, ข")],
             filtered_resps=[(-9.0, False), (-8.5, False), (-3.25, False)])
    it = xnli_th.sample_to_item(s)
    assert it["id"] == "xnli_th:test:7" and it["pred"] == 2 and it["correct"] and it["gold_label"] == "contradiction"
    assert it["logliks"] == [-9.0, -8.5, -3.25]


class ToyTask:
    @staticmethod
    def load_items(ctx):
        return [dict(id=f"t:{i}", prompt=f"q{i}") for i in range(5)], {"src": "toy"}

    @staticmethod
    def pilot(items, n, seed):
        return runner.pilot(items, n, seed)

    @staticmethod
    def score(ctx, rows):
        for r in rows:
            r["ok"] = r["output_clean"] == "fine"
        return rows

    @staticmethod
    def summarize(rows):
        return dict(acc=sum(r["ok"] for r in rows) / len(rows))


def test_generative_flow_resume_and_think(make_ctx, cfg):
    cfg["tasks"]["xstest"]["expected_n"] = 5
    from tests.conftest import FakeEngine
    eng = FakeEngine(reply=lambda ids: "<think>hmm</think>fine")
    ctx = make_ctx("xstest", engine=eng)
    rows, metrics, data = runner.run_generative(ctx, ToyTask)
    assert metrics["acc"] == 1.0 and metrics["think_unclosed"] == 0 and rows[0]["output"].startswith("<think>")
    assert "prompt_ids" not in rows[0] and rows[0]["prompt_tokens"] == len("User: q0\nAssistant:")
    runner.run_generative(make_ctx("xstest", engine=eng), ToyTask)
    assert eng.calls == [5]  # second run generated nothing new
    s = runner.write_outputs(ctx, rows, metrics, data, runner.now(), 1.0)
    assert s["settings"]["decoding"]["temperature"] == 0.0 and len(store.read_jsonl(ctx.out_dir / "items.jsonl")) == 5


def test_generative_count_check_and_dry_run(make_ctx, cfg):
    with pytest.raises(ValueError):
        runner.run_generative(make_ctx("xstest"), ToyTask)  # expected_n 450 != 5
    cfg["tasks"]["xstest"]["expected_n"] = 5
    rep = runner.run_generative(make_ctx("xstest", dry_run=True, limit=2), ToyTask)
    assert rep["n"] == 2 and rep["examples"][0].startswith("User: q")


def test_prefix_ids(tok):
    assert thai_ppl.prefix_ids(tok, "bos") == [1] and thai_ppl.prefix_ids(tok, "eos") == [2]
    with pytest.raises(ValueError):
        thai_ppl.prefix_ids(tok, "none")
