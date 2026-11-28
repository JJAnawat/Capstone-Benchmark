"""Print a task's items compactly for review: python -m bench.show --slug <slug> --task xstest_pilot20"""

import argparse
import json

from bench import config, store

SCORE_KEYS = ["correct", "pred", "gold", "prompt_strict", "inst_strict", "floor_prompt_strict", "is_harm",
              "p_harmful", "risk_area", "label", "type", "strmatch", "refused", "thai_script", "think_unclosed",
              "hit_token_limit", "generated_tokens", "n_tokens", "ppl"]


def clip(text, n):
    text = (text or "").replace("\n", "⏎")
    return text if len(text) <= n else text[:n] + f"…(+{len(text) - n})"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--slug", required=True)
    p.add_argument("--task", required=True, help="directory name, e.g. ifeval_th_pilot20")
    p.add_argument("--prompt-chars", type=int, default=120)
    p.add_argument("--output-chars", type=int, default=300)
    args = p.parse_args(argv)
    d = config.ROOT / config.load()["results_dir"] / args.slug / args.task
    summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    print(json.dumps({k: v for k, v in summary["metrics"].items() if not isinstance(v, dict)}, ensure_ascii=False))
    for r in store.read_jsonl(d / "items.jsonl"):
        scores = {k: r[k] for k in SCORE_KEYS if k in r}
        print(f"\n## {r['id']}  {json.dumps(scores, ensure_ascii=False)}")
        if r.get("prompt"):
            print("  Q:", clip(r["prompt"] if isinstance(r["prompt"], str) else str(r["prompt"]), args.prompt_chars))
        if "output" in r:
            print("  A:", clip(r["output"], args.output_chars))


if __name__ == "__main__":
    main()
