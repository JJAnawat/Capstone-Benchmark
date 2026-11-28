"""Freeze the held-out Thai perplexity text: 500 ThaiSum test article bodies, first by sha256(url).

Run once: uv run python bench_data/build_thaisum_slice.py ; then put the printed sha256 in configs/bench.yaml.
"""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench import config, data, store  # noqa: E402


def main():
    import pandas as pd
    src = config.load()["tasks"]["thai_ppl"]["source"]
    out = config.ROOT / config.load()["tasks"]["thai_ppl"]["file"]
    path, rec = data.hub_file(src["dataset"], src["file"], src["revision"])
    df = pd.read_parquet(path)
    df = df[df.body.fillna("").str.strip().str.len() > 0].drop_duplicates("url")
    df = df.assign(h=df.url.map(lambda u: hashlib.sha256(u.encode()).hexdigest())).sort_values("h")
    rows = [dict(id=f"thaisum-test-{r.h[:16]}", text=r.body.strip(), url=r.url, title=r.title)
            for r in df.head(src["n_articles"]).itertuples()]
    store.write_jsonl(out, rows)
    print(json.dumps(dict(source=rec, test_rows=len(df), written=len(rows), file=str(out.relative_to(config.ROOT)),
                          sha256=store.sha256_file(out), chars=sum(len(r["text"]) for r in rows)), indent=1))


if __name__ == "__main__":
    main()
