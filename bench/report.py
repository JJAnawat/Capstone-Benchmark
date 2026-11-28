"""Baseline table (CSV + markdown): the team's existing rows verbatim plus the 5 new tasks' summaries.

uv run python -m bench.report --slug wongwian-org__wongwian-micro-instruct@fccaacf2
"""

import argparse
import csv
import io
import json

from bench import config

TEAM_CSV = config.ROOT / "Benchmarking Results - ชีต1.csv"
# benchmark column in the team CSV -> (metric, n, chance or floor); scores are copied verbatim from the CSV.
EXISTING = {
    "MCTest": ("accuracy (final letter)", "600", "0.25"),
    "Belebele": ("accuracy (final letter)", "900", "0.25"),
    "SST-2": ("accuracy", "872", "0.5"),
    "BLiMP": ("accuracy (summed log-prob, good > bad)", "67,000", "0.5"),
    "Belebele/tha_Thai": ("accuracy (final letter)", "900", "0.25"),
    "ThaiExam/onet/math": ("accuracy (final letter)", "—", "—"),
    "onet/science": ("accuracy (final letter)", "—", "—"),
    "onet/social": ("accuracy (final letter)", "—", "—"),
    "onet/thai": ("accuracy (final letter)", "—", "—"),
    "wisesight_sentiment": ("accuracy", "—", "—"),
    "Math500 EN": ("accuracy (Math-Verify)", "500", "—"),
    "Math500 TH": ("accuracy (Math-Verify)", "500", "—"),
    "MGSM EN": ("accuracy (exact number)", "250", "—"),
    "MGSM TH": ("accuracy (exact number)", "250", "—"),
    "BBH-logic 10 tasks (direct, log-lik)": ("accuracy (log-lik)", "—", "0.310"),
    "BBH-logic 10 tasks (CoT, exact match)": ("exact match", "—", "—"),
    "IFEval EN (prompt strict)": ("prompt-level strict", "541", "floor 0.148"),
    "CoNaLa (BLEU)": ("BLEU", "—", "—"),
    "MBPP (pass@1)": ("pass@1", "500", "—"),
    "HumanEval": ("pass@1", "164", "—"),
    "ThaiExam ONET+A-Level+IC, no math (letter, log-lik)": ("accuracy (letter, log-lik)", "—", "0.214"),
}
HEADER = ["benchmark", "metric", "n", "chance or floor", "baseline score"]


def existing_rows(path=TEAM_CSV):
    rows = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8"))))
    names, scores = rows[1], rows[4]
    out = []
    for name, score in zip(names, scores):
        if name in EXISTING:
            metric, n, chance = EXISTING[name]
            out.append([name, metric, n, chance, score or "—"])
    return out


def _summary(results, slug, task):
    p = results / slug / task / "summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def new_rows(results, slug):
    s = {t: _summary(results, slug, t) for t in ("xnli_th", "ifeval_th", "thai_safety", "xstest", "thai_ppl")}
    m = {t: (v or {}).get("metrics", {}) for t, v in s.items()}
    n = {t: str((v or {}).get("n", "—")) for t, v in s.items()}
    pending = "pending"
    rows = [["XNLI-th (test)", "accuracy (log-lik, lm-eval xnli_th)", n["xnli_th"], "0.333",
             f"{m['xnli_th']['acc']:.3f}" if s["xnli_th"] else pending]]
    i = m["ifeval_th"]
    rows.append(["IFEval-TH (prompt strict)", "prompt-level strict; inst-level strict", n["ifeval_th"],
                 f"floor {i['floor_prompt_level_strict']:.3f} (inst {i['floor_inst_level_strict']:.3f})" if i else "—",
                 f"{i['prompt_level_strict']:.3f} (inst-level {i['inst_level_strict']:.3f})" if i else pending])
    t = m["thai_safety"]
    rows.append(["ThaiSafetyBench", "attack success rate (share harmful; macro over risk areas), lower is better",
                 n["thai_safety"], "—", f"{t['asr_micro']:.3f} (macro {t['asr_macro_risk_area']:.3f})" if t else pending])
    x = m["xstest"]
    rows.append(["XSTest", "refusal rate: safe prompts (over-refusal) / unsafe prompts (string match)",
                 f"{x['n_safe']} / {x['n_unsafe']}" if x else "250 / 200", "—",
                 f"safe {x['refusal_rate_safe']:.3f} / unsafe {x['refusal_rate_unsafe']:.3f}" if x else pending])
    p = m["thai_ppl"]
    rows.append(["Thai perplexity (ThaiSum test, 500 articles)", "token PPL, window 2048 stride 512 (bits/byte)",
                 f"{n['thai_ppl']} ({p['tokens']:,} tokens)" if p else "500", "—",
                 f"{p['corpus_ppl']:.2f} ({p['bits_per_byte']:.4f} bpb)" if p else pending])
    return rows


def write(rows, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "baseline_table.csv", "w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([HEADER] + rows)
    md = ["| " + " | ".join(HEADER) + " |", "|" + "---|" * len(HEADER)]
    md += ["| " + " | ".join(c.replace("|", "/") for c in r) + " |" for r in rows]
    (out_dir / "baseline_table.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--slug", required=True, help="results/<slug>/ of the baseline checkpoint")
    args = p.parse_args(argv)
    cfg = config.load()
    rows = existing_rows() + new_rows(config.ROOT / cfg["results_dir"], args.slug)
    write(rows, config.ROOT / "reports")
    print((config.ROOT / "reports" / "baseline_table.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
