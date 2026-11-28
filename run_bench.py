"""Run benchmarks for one checkpoint: python run_bench.py --checkpoint <path|hub id> --tasks xnli_th,xstest

Writes results/<checkpoint-slug>/<task>[_pilot<N>]/{items.jsonl,summary.json,runs.jsonl}. Settings come from
configs/bench.yaml (BENCH_CONFIG swaps the file; --set key.path=value overrides). Generations resume by item id.
"""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_vm_env(path=ROOT / ".vm_env"):
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip().removeprefix("export ").strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), os.path.expandvars(value.strip().strip("'\"")))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", help="local path or Hub id (default: checkpoint in the config)")
    p.add_argument("--revision", help="Hub revision (default: checkpoint_revision in the config, else head)")
    p.add_argument("--tasks", required=True, help="comma list or 'all'")
    p.add_argument("--limit", type=int, help="pilot: fixed subset of N items per task (separate output dir)")
    p.add_argument("--dry-run", action="store_true", help="tokenize and check prompts, no model weights")
    p.add_argument("--config", help="config file (default configs/bench.yaml)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
    return p.parse_args(argv)


def main(argv=None):
    load_vm_env()
    args = parse_args(argv)
    from transformers import AutoTokenizer

    from bench import chat, config, runner, store
    from bench.tasks import TASKS, GENERATIVE, module

    cfg = config.load(args.config, args.set)
    if not args.checkpoint:
        args.checkpoint, args.revision = cfg["checkpoint"], args.revision or cfg.get("checkpoint_revision")
    names =TASKS if args.tasks == "all" else [t.strip() for t in args.tasks.split(",") if t.strip()]
    mods = {n: module(n) for n in names}
    ckpt = runner.checkpoint_info(args.checkpoint, args.revision)
    tok = AutoTokenizer.from_pretrained(args.checkpoint, revision=ckpt.get("revision"))
    probe = chat.probe(tok, cfg["model"])
    is_base = ckpt.get("id") == cfg["model"]["base_id"] and ckpt.get("revision") == cfg["model"]["base_revision"]
    if is_base and not probe["matches_native"]:
        raise SystemExit(f"probe ids {probe['ids']} differ from the native template {probe['native_ids']}")
    print(f"checkpoint {ckpt['slug']}  probe {probe['ids']}  matches native template: {probe['matches_native']}")
    shared, failed = {}, []
    for name in names:
        ctx = runner.Context(cfg=cfg, task=name, checkpoint=args.checkpoint, revision=args.revision, ckpt=ckpt,
                             out_dir=runner.task_dir(cfg, ckpt, name, args.limit), limit=args.limit,
                             dry_run=args.dry_run, tokenizer=tok, probe=probe, shared=shared)
        started_at, t0 = runner.now(), time.perf_counter()
        try:
            if name in GENERATIVE:
                result = runner.run_generative(ctx, mods[name])
            else:
                result = mods[name].run(ctx)
            if args.dry_run:
                report = result if isinstance(result, dict) else dict(result[1], data=result[2])
                print(f"== {name} (dry run)\n" + json.dumps(report, ensure_ascii=False, indent=1))
                continue
            rows, metrics, data = result
            runner.write_outputs(ctx, rows, metrics, data, started_at, time.perf_counter() - t0)
            print(f"== {name}: n={len(rows)} {json.dumps(headline(metrics), ensure_ascii=False)} -> {ctx.out_dir}")
        except KeyboardInterrupt:
            print("interrupted", flush=True)
            os._exit(130)
        except Exception as e:
            failed.append(name)
            traceback.print_exc()
            store.append_jsonl(ctx.out_dir / "errors.jsonl", [dict(at=started_at, error=repr(e))])
    if failed:
        print(f"failed tasks: {failed}")
        return 1
    return 0


def headline(metrics):
    return {k: v for k, v in metrics.items() if not isinstance(v, (dict, list))}


if __name__ == "__main__":
    sys.exit(main())
