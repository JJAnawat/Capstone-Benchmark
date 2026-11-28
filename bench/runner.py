"""Shared task flow: checkpoint identity, generation with resume, think stripping, items.jsonl and summary.json.

Generative tasks define load_items(ctx) -> (items, data), pilot(items, n, seed), score(ctx, rows), summarize(rows).
Other tasks define run(ctx) -> (rows, metrics, data). Items carry at least "id" and "prompt".
"""

import importlib.metadata
import platform
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from bench import chat, config, store
from bench.tasks import GENERATIVE
from bench.think import recompose_sara_am, strip_think

PACKAGES = ["vllm", "transformers", "torch", "lm_eval", "pythainlp", "langdetect", "nltk", "datasets",
            "huggingface-hub", "tokenizers"]
GEN_CHUNK = 256


@dataclass
class Context:
    cfg: dict
    task: str
    checkpoint: str
    revision: str | None
    ckpt: dict
    out_dir: Path
    limit: int | None = None
    dry_run: bool = False
    tokenizer: object = None
    probe: dict | None = None
    timings: dict = field(default_factory=dict)
    shared: dict = field(default_factory=dict)  # one vLLM engine across tasks

    @property
    def tcfg(self):
        return self.cfg["tasks"][self.task]

    def engine(self):
        if "engine" not in self.shared:
            from bench.gen import Engine
            started = time.perf_counter()
            self.shared["engine"] = Engine(self.checkpoint, self.ckpt.get("revision"), self.cfg)
            self.timings["engine_load_s"] = round(time.perf_counter() - started, 1)
        return self.shared["engine"]


def checkpoint_info(checkpoint, revision=None):
    """Identity of the model under test: hub id + resolved commit, or local path + safetensors sha256s."""
    path = Path(checkpoint)
    if path.exists():
        shas = {p.name: store.sha256_file(p) for p in sorted(path.glob("*.safetensors"))}
        first = next(iter(shas.values()), "nohash")
        return dict(kind="local", path=str(path.resolve()), revision=None, safetensors_sha256=shas,
                    slug=f"{path.name}@{first[:8]}")
    from huggingface_hub import HfApi
    sha = HfApi().model_info(checkpoint, revision=revision).sha
    return dict(kind="hub", id=checkpoint, revision=sha, slug=f"{checkpoint.replace('/', '__')}@{sha[:8]}")


def task_dir(cfg, ckpt, task, limit):
    name = task if not limit else f"{task}_pilot{limit}"
    return Path(config.ROOT) / cfg["results_dir"] / ckpt["slug"] / name


def pilot(items, n, seed, strata=None):
    """Seeded fixed subset in original order; round-robin over strata when given."""
    rng = random.Random(seed)
    if strata is None:
        picked = set(rng.sample(range(len(items)), min(n, len(items))))
    else:
        groups = {}
        for i, it in enumerate(items):
            groups.setdefault(strata(it), []).append(i)
        for g in groups.values():
            rng.shuffle(g)
        order = [groups[k] for k in sorted(groups)]
        picked, depth = set(), 0
        while len(picked) < min(n, len(items)):
            for g in order:
                if depth < len(g) and len(picked) < n:
                    picked.add(g[depth])
            depth += 1
    return [it for i, it in enumerate(items) if i in picked]


def packages():
    out = {}
    for p in PACKAGES:
        try:
            out[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            out[p] = None
    return out


def gpu_name():
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        return None


def prepare_prompts(ctx, items):
    """Attach prompt ids and output budget; items whose prompt leaves no room go to the errors file."""
    m, d = ctx.cfg["model"], ctx.cfg["decoding"]
    ok, bad = [], []
    for it in items:
        ids = chat.encode(ctx.tokenizer, m["chat_template"], it["prompt"])
        budget = min(d["max_new_tokens"], m["max_context"] - len(ids))
        (ok if budget > 0 else bad).append(dict(it, prompt_ids=ids, prompt_tokens=len(ids), budget=budget))
    return ok, bad


def generate(ctx, items):
    """Generate the items not yet in generations.jsonl (append per chunk); return {id: generation row}."""
    path = ctx.out_dir / "generations.jsonl"
    done = store.done_ids(path)
    pending = [it for it in items if it["id"] not in done]
    started = time.perf_counter()
    for start in range(0, len(pending), GEN_CHUNK):
        chunk = pending[start:start + GEN_CHUNK]
        outs = ctx.engine().generate([it["prompt_ids"] for it in chunk], [it["budget"] for it in chunk])
        store.append_jsonl(path, [dict(id=it["id"], output=o["text"], generated_tokens=len(o["token_ids"]),
                                       finish_reason=o["finish_reason"]) for it, o in zip(chunk, outs)])
    ctx.timings["generate_s"] = round(time.perf_counter() - started, 1)
    ctx.timings["generated_now"] = len(pending)
    return {r["id"]: r for r in store.read_jsonl(path)}


def merge(items, gens, sara_am=True):
    rows = []
    for it in items:
        g = gens[it["id"]]
        clean, unclosed = strip_think(g["output"])
        if sara_am:
            clean = recompose_sara_am(clean)
        row = {k: v for k, v in it.items() if k != "prompt_ids"}
        row.update(output=g["output"], output_clean=clean, think_unclosed=unclosed,
                   generated_tokens=g["generated_tokens"], finish_reason=g["finish_reason"],
                   hit_token_limit=g["finish_reason"] == "length")
        rows.append(row)
    return rows


def run_generative(ctx, mod):
    items, data = mod.load_items(ctx)
    check_count(ctx, items)
    if ctx.limit:
        items = mod.pilot(items, ctx.limit, ctx.cfg["seed"])
    items, bad = prepare_prompts(ctx, items)
    if bad:
        store.append_jsonl(ctx.out_dir / "generations.errors.jsonl",
                           [dict(id=b["id"], error="prompt exceeds context", prompt_tokens=b["prompt_tokens"])
                            for b in bad])
    if ctx.dry_run:
        return dry_report(ctx, items, bad)
    rows = merge(items, generate(ctx, items), ctx.cfg["think"]["recompose_sara_am"])
    started = time.perf_counter()
    rows = mod.score(ctx, rows)
    ctx.timings["score_s"] = round(time.perf_counter() - started, 1)
    metrics = mod.summarize(rows)
    metrics.update(think_unclosed=sum(r["think_unclosed"] for r in rows),
                   hit_token_limit=sum(r["hit_token_limit"] for r in rows),
                   hit_token_limit_share=round(sum(r["hit_token_limit"] for r in rows) / max(len(rows), 1), 4),
                   prompt_errors=len(bad))
    return rows, metrics, data


def check_count(ctx, items):
    expected = ctx.tcfg.get("expected_n")
    if expected and len(items) != expected:
        raise ValueError(f"{ctx.task}: {len(items)} items, expected {expected}")


def dry_report(ctx, items, bad):
    toks = [it["prompt_tokens"] for it in items]
    return dict(dry_run=True, n=len(items), over_context=len(bad), prompt_tokens_min=min(toks, default=0),
                prompt_tokens_max=max(toks, default=0), budget_min=min((it["budget"] for it in items), default=0),
                examples=[chat.render(ctx.cfg["model"]["chat_template"], it["prompt"]) for it in items[:2]])


def write_outputs(ctx, rows, metrics, data, started_at, wall):
    store.write_jsonl(ctx.out_dir / "items.jsonl", rows)
    summary = dict(task=ctx.task, n=len(rows), expected_n=ctx.tcfg.get("expected_n"), pilot_limit=ctx.limit,
                   metrics=metrics, checkpoint=ctx.ckpt, probe=ctx.probe, data=data,
                   settings=config.task_settings(ctx.cfg, ctx.task), config_sha256=config.digest(ctx.cfg),
                   config_path=ctx.cfg["_path"], packages=packages(), python=platform.python_version(),
                   gpu=gpu_name(), started_at=started_at, wall_s=round(wall, 1), timings=ctx.timings)
    if "engine" in ctx.shared and ctx.task in GENERATIVE:
        summary["vllm_gpu_memory_utilization"] = ctx.shared["engine"].gpu_memory_utilization
    store.write_json(ctx.out_dir / "summary.json", summary)
    store.append_jsonl(ctx.out_dir / "runs.jsonl", [dict(started_at=started_at, wall_s=round(wall, 1), n=len(rows),
                                                         metrics=metrics, timings=ctx.timings)])
    return summary


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
