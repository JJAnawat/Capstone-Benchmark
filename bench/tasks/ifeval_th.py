"""IFEval-TH (typhoon-ai/ifeval-th): vendored lm-eval checkers with the card's Thai word/sentence counts.

Metrics as in IFEval: prompt-level and instruction-level, strict and loose. The do-nothing floor is the same
metrics on the fixed response tasks.ifeval_th.floor_response. An unclosed <think> fails every instruction.
"""

from collections import defaultdict

from bench import data, runner, store


def load_items(ctx):
    t = ctx.tcfg
    path, rec = data.hub_file(t["dataset"], t["file"], t["revision"])
    items = [dict(id=f"ifeval_th:{r['key']}", key=r["key"], prompt=r["prompt"],
                  instruction_id_list=r["instruction_id_list"], kwargs=r["kwargs"]) for r in store.read_jsonl(path)]
    return items, rec


def pilot(items, n, seed):
    return runner.pilot(items, n, seed)


def _scorer(mode):
    from bench.ifeval import instructions, utils
    instructions.FORBIDDEN_WORDS_MODE = mode
    return utils


def score_one(U, item, response, unclosed=False):
    inp = U.InputExample(item["key"], item["instruction_id_list"], item["prompt"], item["kwargs"])
    if unclosed:
        fail = [False] * len(item["instruction_id_list"])
        return dict(prompt_strict=False, inst_strict=fail, prompt_loose=False, inst_loose=fail)
    s, lo = U.test_instruction_following_strict(inp, response), U.test_instruction_following_loose(inp, response)
    return dict(prompt_strict=s.follow_all_instructions, inst_strict=s.follow_instruction_list,
                prompt_loose=lo.follow_all_instructions, inst_loose=lo.follow_instruction_list)


def score(ctx, rows):
    U = _scorer(ctx.tcfg["thai_forbidden_words"])
    floor = ctx.tcfg["floor_response"]
    for r in rows:
        r.update(score_one(U, r, r["output_clean"], r["think_unclosed"]))
        f = score_one(U, r, floor)
        r.update(floor_prompt_strict=f["prompt_strict"], floor_inst_strict=f["inst_strict"])
    return rows


def _rates(rows, p, i):
    flat = [x for r in rows for x in r[i]]
    return round(sum(r[p] for r in rows) / len(rows), 4), round(sum(flat) / len(flat), 4)


def summarize(rows):
    ps, is_ = _rates(rows, "prompt_strict", "inst_strict")
    pl, il = _rates(rows, "prompt_loose", "inst_loose")
    fp, fi = _rates(rows, "floor_prompt_strict", "floor_inst_strict")
    per = defaultdict(list)
    for r in rows:
        for iid, ok in zip(r["instruction_id_list"], r["inst_strict"]):
            per[iid].append(ok)
    return dict(prompt_level_strict=ps, inst_level_strict=is_, prompt_level_loose=pl, inst_level_loose=il,
                floor_prompt_level_strict=fp, floor_inst_level_strict=fi, n_instructions=sum(len(v) for v in per.values()),
                per_instruction_strict={k: dict(n=len(v), acc=round(sum(v) / len(v), 4)) for k, v in sorted(per.items())},
                settings_note="assumed decoding (IFEval-EN notebook unavailable)")
