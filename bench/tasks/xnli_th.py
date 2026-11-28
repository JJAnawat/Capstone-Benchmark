"""XNLI-th test (5,010): lm-eval log-likelihood accuracy over 3 Thai verbalised choices; chance 1/3.

Runs lm-eval in-process (hf backend, no chat template) with the local test-split task yaml and converts
its logged samples into items.
"""

import time
from pathlib import Path

from bench import store

TASK_DIR = Path(__file__).resolve().parent / "lm_eval"
LABELS = ["entailment", "neutral", "contradiction"]


def sample_to_item(s):
    lls = [float(r[0]) for r in s["filtered_resps"]]
    pred = max(range(len(lls)), key=lls.__getitem__)
    gold = int(s["target"])
    return dict(id=f"xnli_th:test:{s['doc_id']}", doc_id=s["doc_id"], premise=s["doc"]["premise"],
                hypothesis=s["doc"]["hypothesis"], gold=gold, gold_label=LABELS[gold], logliks=lls, pred=pred,
                correct=bool(s["acc"]), prompt=[a[1] for a in s["arguments"]][0])


def run(ctx):
    import lm_eval
    from lm_eval.tasks import TaskManager
    t = ctx.tcfg
    yaml_path = TASK_DIR / f"{t['lm_eval_task']}.yaml"
    args = f"pretrained={ctx.checkpoint},dtype={ctx.cfg['model']['dtype']},max_length={ctx.cfg['model']['max_context']}"
    if ctx.ckpt.get("revision"):
        args += f",revision={ctx.ckpt['revision']}"
    record = dict(dataset=t["dataset"], config=t["config"], split=t["split"], revision=t["revision"],
                  task_yaml=str(yaml_path.name), task_yaml_sha256=store.sha256_file(yaml_path), model_args=args)
    if ctx.dry_run:
        from lm_eval.tasks import get_task_dict
        task = get_task_dict([t["lm_eval_task"]], TaskManager(include_path=str(TASK_DIR)))[t["lm_eval_task"]]
        docs = list(task.eval_docs)
        if len(docs) != t["expected_n"]:
            raise ValueError(f"xnli_th: {len(docs)} test docs, expected {t['expected_n']}")
        return None, dict(dry_run=True, n=len(docs), model_args=args, example_choices=task.doc_to_choice(docs[0])), record
    started = time.perf_counter()
    res = lm_eval.simple_evaluate(model=t["backend"], model_args=args, tasks=[t["lm_eval_task"]],
                                  task_manager=TaskManager(include_path=str(TASK_DIR)), batch_size=t["batch_size"],
                                  limit=ctx.limit, log_samples=True, random_seed=ctx.cfg["seed"],
                                  numpy_random_seed=ctx.cfg["seed"], torch_random_seed=ctx.cfg["seed"])
    ctx.timings["lm_eval_s"] = round(time.perf_counter() - started, 1)
    rows = sorted((sample_to_item(s) for s in res["samples"][t["lm_eval_task"]]), key=lambda r: r["doc_id"])
    acc = sum(r["correct"] for r in rows) / len(rows)
    lm = res["results"][t["lm_eval_task"]]
    metrics = dict(acc=round(acc, 4), lm_eval_acc=lm.get("acc,none"), lm_eval_acc_stderr=lm.get("acc_stderr,none"),
                   chance=t["chance"], pred_distribution={LABELS[k]: sum(r["pred"] == k for r in rows) for k in range(3)})
    return rows, metrics, record
