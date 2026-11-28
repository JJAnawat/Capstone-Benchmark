"""Held-out Thai perplexity on a frozen ThaiSum test slice: token-level, prefix token + article, sliding window.

Windows of `window` tokens advance by `stride`; each window scores only the tokens no earlier window scored, so
every token after the prefix (prefix_token: bos | eos) is scored exactly once. Corpus PPL = exp(sum NLL / sum tokens); bits-per-byte too.
"""

import math
import time
from pathlib import Path

from bench import config, store


def windows(n_tokens, window, stride):
    """[(begin, end, n_new)]: score the last n_new targets of input[begin:end]; targets cover 1..n_tokens-1."""
    out, prev_end, begin = [], 1, 0
    while True:
        end = min(begin + window, n_tokens)
        out.append((begin, end, end - prev_end))
        prev_end = end
        if end == n_tokens:
            return out
        begin += stride


def article_nll(model, ids, window, stride, torch):
    """Sum of NLL over ids[1:] and the count of scored tokens."""
    total, count = 0.0, 0
    device = next(model.parameters()).device
    for begin, end, n_new in windows(len(ids), window, stride):
        if n_new <= 0:
            continue
        x = torch.tensor([ids[begin:end]], device=device)
        with torch.inference_mode():
            logits = model(x).logits.float()
        logp = logits[0, :-1].log_softmax(-1)
        tgt = x[0, 1:]
        nll = -logp.gather(1, tgt[:, None])[:, 0]
        total += float(nll[-n_new:].sum())
        count += n_new
    return total, count


def prefix_ids(tok, kind):
    """Context token before each article: bos (<s>) or eos (</s>, the document separator in pretraining)."""
    ids = {"bos": tok.bos_token_id, "eos": tok.eos_token_id}
    if kind not in ids or ids[kind] is None:
        raise ValueError(f"prefix_token must be bos or eos with a defined id, got {kind!r}")
    return [ids[kind]]


def load_texts(ctx):
    t = ctx.tcfg
    path = config.ROOT / t["file"]
    sha = store.sha256_file(path)
    if t["sha256"] and sha != t["sha256"]:
        raise ValueError(f"{path.name}: sha256 {sha} != pinned {t['sha256']}")
    rows = store.read_jsonl(path)
    return rows, dict(file=t["file"], sha256=sha, source=t["source"])


def run(ctx):
    import torch
    from transformers import AutoModelForCausalLM
    t = ctx.tcfg
    rows, record = load_texts(ctx)
    if ctx.tcfg.get("expected_n") and len(rows) != t["expected_n"]:
        raise ValueError(f"thai_ppl: {len(rows)} articles, expected {t['expected_n']}")
    if ctx.limit:
        rows = rows[:ctx.limit]
    tok = ctx.tokenizer
    prefix = prefix_ids(tok, t["prefix_token"])
    enc = [prefix + tok.encode(r["text"], add_special_tokens=False) for r in rows]
    record.update(tokens_total=sum(len(e) - 1 for e in enc), tokens_max=max(len(e) for e in enc))
    if ctx.dry_run:
        return None, dict(dry_run=True, n=len(rows), **{k: record[k] for k in ("tokens_total", "tokens_max")}), record
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(ctx.checkpoint, revision=ctx.ckpt.get("revision"),
                                                 dtype=getattr(torch, ctx.cfg["model"]["dtype"])).to(device).eval()
    started, items = time.perf_counter(), []
    for r, ids in zip(rows, enc):
        nll, n = article_nll(model, ids, t["window"], t["stride"], torch)
        nbytes = len(r["text"].encode("utf-8"))
        items.append(dict(id=r["id"], prompt=None, n_tokens=n, n_bytes=nbytes, nll_sum=round(nll, 4),
                          ppl=round(math.exp(nll / n), 4), url=r.get("url")))
    ctx.timings["ppl_s"] = round(time.perf_counter() - started, 1)
    nll, n, nb = (sum(i[k] for i in items) for k in ("nll_sum", "n_tokens", "n_bytes"))
    ppls = sorted(i["ppl"] for i in items)
    metrics = dict(corpus_ppl=round(math.exp(nll / n), 4), median_article_ppl=ppls[len(ppls) // 2],
                   bits_per_byte=round(nll / nb / math.log(2), 5), tokens=n, bytes=nb,
                   tokenizer_vocab=len(tok), window=t["window"], stride=t["stride"])
    return items, metrics, record
