"""Shared fixtures: the real config, a character-level fake tokenizer, a fake vLLM engine."""

import copy

import pytest

from bench import config


class FakeTokenizer:
    bos_token_id, eos_token_id, chat_template = 1, 2, None

    def encode(self, text, add_special_tokens=True):
        return ([1] if add_special_tokens else []) + [ord(c) for c in text]

    def __len__(self):
        return 70000


class FakeEngine:
    gpu_memory_utilization = 0.1

    def __init__(self, reply=lambda ids: "ok"):
        self.reply, self.calls = reply, []

    def generate(self, prompt_ids, budgets):
        self.calls.append(len(prompt_ids))
        return [dict(text=self.reply(ids), token_ids=[5, 6], finish_reason="stop") for ids in prompt_ids]


@pytest.fixture
def cfg():
    return copy.deepcopy(config.load())


@pytest.fixture
def tok():
    return FakeTokenizer()


@pytest.fixture
def make_ctx(cfg, tok, tmp_path):
    from bench import runner

    def make(task, engine=None, limit=None, dry_run=False):
        shared = {"engine": engine} if engine else {}
        return runner.Context(cfg=cfg, task=task, checkpoint="fake", revision=None,
                              ckpt=dict(kind="hub", id="fake", revision="0" * 40, slug="fake@0"),
                              out_dir=tmp_path / task, limit=limit, dry_run=dry_run, tokenizer=tok,
                              probe={}, shared=shared)
    return make
