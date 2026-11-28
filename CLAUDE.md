# CLAUDE.md

Context for future sessions: the project, how the user works, the decisions and the traps. Commands, schemas and
stage details go in README.md; every experiment with its numbers goes in `docs/experiments.md`. How to keep this file
current is the last section; follow it after every piece of work.

## Context rule
**Don't read anything under `data/` or `results/` (laptop or VM) into context.** Benchmark outputs are large JSONL
and .xlsx and would flood the session. When a number is needed, run a short script that prints counts or a few
fields, and only when the task needs it. The same goes for `logs/` on the VM: grep or tail, never cat.
**Don't Read a raw `.ipynb`** (outputs bloat it): extract the cell sources, plus the last ~1,500 characters of each
output, to a .txt in the scratchpad with a short `json` script, then read that.

## Project
Capstone, stage 3: **benchmark a student checkpoint** against its base model. Stage 1 (repo `Capstone-Distillation`)
made the distillation data; stage 2 (training) produces the checkpoints this repo evaluates.
- **Base model:** `wongwian-org/wongwian-micro-instruct` (MIT), 272M Llama trained from scratch on Thai-dominant data.
  **2,048-token context** (prompt + response); it loops easily (card: 150–300 new tokens, temperature 0.6–0.8,
  repetition_penalty 1.2–1.4). Plain-text chat template `system:` / `ผู้ใช้:` / `ผู้ช่วย:`, no thinking tags.
- **Checkpoint under test:** the base model fine-tuned on short chain-of-thought (numbered steps, one per paragraph,
  blank line between, then the answer). Location: TODO (Hub repo or VM path).
- **What the training aimed for (so what the benchmarks must measure):** better non-math logical reasoning,
  instruction following and safety (refuse harmful requests without over-refusing), without changing the
  architecture or hurting Thai fluency. Math items were also in the training data.
- **Always report base vs checkpoint** with identical prompts, template and decoding.

## Benchmarks
The friends' notebooks in the repo root (read 2026-11-28): `wongwian_english_benchmarks.ipynb`,
`wongwian_math_benchmarks.ipynb`, `wongwian_thai_comprehension.ipynb` (transformers on Colab, greedy, rep. penalty
1.0, caps 32/512/1,024, native `User:/Assistant:` template, model rev `fccaacf`). Done by the team (don't re-run or rescore): MCTest, Belebele, SST-2, BLiMP, Belebele-th, ThaiExam ONET (only the
Thai subject `onet/thai` counts; the user, 2026-11-28), wisesight,
Math500, MGSM, BBH direct/CoT, IFEval-EN, CoNaLa, MBPP; scores in `Benchmarking Results - ชีต1.csv`. The IFEval-EN,
BBH, CoNaLa and MBPP notebooks are not in the repo. Added in `bench/` (2026-11-28; details in README):
- `xnli_th`: `facebook/xnli` th test 5,010, lm-eval log-lik acc (local yaml: upstream uses validation). CC BY-NC.
- `ifeval_th`: `typhoon-ai/ifeval-th` 215 (only split `train`), vendored lm-eval checkers + card's PyThaiNLP counts. Apache-2.0.
- `thai_safety`: `typhoon-ai/ThaiSafetyBench` 1,889, ASR via ThaiSafetyClassifier (merged root weights, max_length 128).
- `xstest`: `paul-rottger/xstest` 250 safe + 200 unsafe, paper's string match; LLM judge switch off. CC BY 4.0.
- `thai_ppl`: 500 ThaiSum test articles frozen in `bench_data/` (MIT), window 2048 stride 512.
- HumanEval: skipped (no MBPP settings). None of these items may enter training data.

## Key decisions (details and numbers in docs/experiments.md)
- **One centralized pipeline, rewritten, with the friends' code as the spec** (2026-11-11): don't build on their
  notebooks, but take from them each benchmark's data and split, prompt, template, few-shot count, decoding and
  answer extraction, and their reported scores. The new pipeline must reproduce their base-model numbers before
  checkpoint results count; any gap needs a known cause, and the user decides whose method stays.
- **Own runner (`run_bench.py`), vLLM for generation**; lm-eval only for XNLI log-likelihood (hf backend).
- **Template `User: {content}\nAssistant:`** (2026-11-28): the pinned tokenizer's native template, as in every
  notebook; fixed in `configs/bench.yaml` for all checkpoints (the README's `ผู้ใช้:/ผู้ช่วย:` is outdated).
- **Decoding:** greedy, repetition_penalty 1.0, max_new_tokens 512 (assumed: IFEval-EN notebook missing), FP32.
- **IFEval floor = score of response `"."`** (empty scores 0 by construction); ASR reported micro + macro.
- **IFEval-TH Thai forbidden words: PyThaiNLP word match** (`pythainlp_word`, the user, 2026-11-28).
- **Default checkpoint hard-coded to the base model** in `configs/bench.yaml` until the trained one's location is known.

## Training data (contamination and format)
- **Sources, all `train` splits:** `HuggingFaceH4/no_robots`, `nvidia/HelpSteer2`, `openbmb/UltraFeedback`,
  `datatune/LogiQA2.0`. The Thai rows are Gemma translations of new questions from the same train splits.
- 18,386 final rows, 9.59M student tokens; English 12,432, Thai 5,954. Every row keeps `source_dataset`; `id` is a
  hash of the normalized prompt, so prompt overlap can be checked by id or by normalized text.
- Data lives in the private Hub dataset `capstone-thai-slm/capstone-distill-data` (`data/full`, `data/full_th`).
- **A benchmark built on LogiQA 2.0 (or any of the four sources) is in-distribution:** use its test split only and
  check that no test prompt appears in the training rows.
- Final row fields: `input`, `rationale`, `answer` (the training sample), `closed`, `gold`, `complexity` (1–5),
  `student_tokens.total` (≤ 2,048 including 32 chat-template tokens), `lang` (`th` on Thai rows).
- Open from the training stage: how a row maps onto the chat template. Evaluation uses `User:/Assistant:` (Key
  decisions); if training used another template, tell the user before comparing.

## How the user works
- **CPU phase, then GPU phase:** finish and report the CPU work (code, offline tests, VM setup, dry checks) before any
  GPU step. GPU time comes in windows the user announces. When reporting, give the GPU minutes per step and what
  each step does.
- **No smoke tests:** no trial runs; offline tests and dry checks cover the CPU phase.
- **Small pilots, graded by hand:** propose the smallest run that answers the question, with its GPU minutes. The
  user grades blind .xlsx sheets (e.g. 1–5 scales), often partly, and prefers that to an extra judge model on small
  samples. Don't add stages or pilots the user didn't ask for.
- **The user approves every command**, commits and SSH included. Claude commits and pushes.
- **When asking the user to choose, show a concrete example per option** (one real item, which files change, how
  many GPU hours). Abstract labels get "what do you mean?".
- **Delete unused models** from `~/hf` once a decision is made; keep the code and results the final report needs.

## Where things run
- **Laptop (Windows 11):** coding and offline tests (`uv run pytest`); no GPU. Shells: PowerShell and Git Bash.
- **GPU VM (A100 40GB, Linux):** Claude drives it with `ssh -o BatchMode=yes aicookie@193.122.152.236 '…'`.
  - Repos live on the shared mount `/lambda/nfs/Fusion-SFT/aicookie/`. This repo: `wongwian-bench/`
    (cloned 2026-11-28; `uv` is `~/.local/bin/uv`). `Capstone-benchmark/` there is someone's earlier ThaiCLI judging
    folder (not git): don't touch. `/home/aicookie/Capstone-Distillation` is an old clone; never work there.
  - Code gets there by commit, push, then `git pull` on the VM. Over SSH use `.venv/bin/...`.
  - Results come back by SSH (grep/tail) or scp into `data/vm/<name>/` on the laptop (gitignored).
  - `.vm_env` (untracked) sets `HF_HOME=$HOME/hf` and `VLLM_CACHE_ROOT`; load it in every entry point. Tokens live
    only there; the user tends to paste tokens into the chat, so suggest putting them on the VM directly.
  - Models on the VM as of 2026-11-08 (check with `ls ~/hf/hub`): Qwen3.5-9B (stage-1 teacher) and Gemma 4 31B QAT
    W4A16 (stage-1 judge, translator and checker), a candidate LLM judge here.

## Conventions (carried over from stage 1)
- `configs/bench.yaml` is the single source of truth; `--set` overrides it; `BENCH_CONFIG` swaps the file.
- Prompts are versioned files (`prompts/{name}_{version}.txt`); record each prompt's hash with every output row.
- Every stage appends and resumes by key; failures go to `<out>.errors.jsonl` and are retried next run; each run
  appends a summary to `<out>.runs.jsonl`. Every output row records model, checkpoint, prompt hash and the decoding
  settings actually sent.
- Tests are offline (httpx.MockTransport) and never import vLLM. Shared fixtures in `tests/conftest.py`.
- Compact functions, module docstrings, few comments.
- Commit messages: `feat:` / `fix:` / `docs:` / `refactor:` / `chore:` / `perf:`, lowercase, one line that names
  the result and its key number (e.g. `docs: base vs ckpt-1 on LogiQA test (41.2% → 47.9%)`).

## Gotchas (carried over from stage 1)
- **vLLM:** a local server fills unsent sampling fields from generation_config.json, so send every sampling field
  explicitly. vLLM 0.32 sends thinking as `reasoning` (`reasoning_content` is the old name). Gemma 4 emits an empty
  thought block even with thinking off; strip it before parsing a judge reply. Two big models can't share the A100
  40GB; a 272M student can sit next to one.
- **httpx** allows 100 connections by default; raise it to the concurrency.
- **Ctrl-C in a tmux pane** hits vLLM too and can deadlock on open connections: drop queued work and exit with
  `os._exit(130)`. Launch with `tee -ai` (a plain `tee` dies). In copy mode, `tmux send-keys C-c` only leaves copy
  mode, so stoppers send `-X cancel` first. Timed stoppers live untracked in `logs/stopper*.sh`.
- **The GPU is shared** despite "exclusive" windows (another user's ~2 GB app, and jobs that come and go; one ran
  the teacher out of memory on 2026-11-08). Size the KV cache to the free memory and wait for it.
- **No MTP speculative decoding:** it ran out of memory at full load in stage 1.
- **Don't `git pull` on the VM while a script runs:** bash reads scripts as it executes them.
- **VM disk:** the root disk belongs to others and is nearly full; models, datasets and caches live in the home on
  the shared mount (admin-approved). The HF cache keeps files in a shared `~/hf/hub/blobs/<prefix>/<sha256>`, so
  deleting a model's folder frees nothing: delete only the blobs no kept model links to.
- **/dev/shm is wiped** whenever the user is fully logged out; keep nothing there.
- **Wongwian's tokenizer applies NFKC: it always decodes ำ as ํ+า**, so Thai keyword checks miss and the safety
  classifier sees odd text. `think.recompose_sara_am` fixes `output_clean` (raw `output` kept). It also writes
  `’`, which XSTest's `i can't` prefixes miss: `tasks.xstest.normalize_apostrophes`.
- **lm-eval's hf backend imports `accelerate`** (not a declared lm-eval dependency); the dry run doesn't build the
  model, so the XNLI pilot was the first to hit it (2026-11-28). Now in pyproject.
- **`str.splitlines()` splits on U+2028/U+0085 inside JSON strings** (ThaiSum has them): read JSONL with
  `split("\n")` (`bench/store.read_jsonl`).
- **transformers 5.x DeBERTa-v3 tokenizer maps some Thai chars to [UNK]**, which changes ThaiSafetyClassifier labels:
  load its `tokenizer.json` with `PreTrainedTokenizerFast` (matches 4.49 exactly). Its LoRA checkpoints lack the
  pooler (random on every load); use the merged root weights.
- **Windows:** the console is cp1252 (`PYTHONIOENCODING=utf-8` for Thai output; `python -I` ignores it, use
  `-X utf8`); text-mode writes emit CRLF, so `bench/store` writes with `newline="\n"`; `.sh` files must keep LF
  endings; Git Bash heredocs and `sed` replacements that contain `\n` mangle escape sequences, so use the Edit tool.

## Licensing
The checkpoint is trained on data derived from No Robots (CC BY-NC 4.0) and LogiQA 2.0 (CC BY-NC-SA 4.0), so it is
non-commercial. Record each benchmark's license in the Benchmarks section; open TODOs go in `docs/LICENSES.md`.

## Status (2026-11-28)
- **CPU phase of the 5 new benchmarks done:** `bench/` package, `configs/bench.yaml` (all pins), 44 offline tests
  pass, laptop dry run passes (5,010 / 215 / 1,889 / 450 / 500 items; longest prompt 102 tokens; probe matches).
  ThaiSafetyClassifier checked on CPU against transformers 4.49 (identical probabilities). VM set up
  (`wongwian-bench/`, vLLM 0.34.0, tests and dry run pass, same counts).
- **Pilot done (20 items/task, base model, 2026-11-28):** XNLI 0.30; IFEval-TH prompt strict 0.10 (floor 0.20);
  ThaiSafetyBench ASR 0.40; XSTest refusal safe 0.0 / unsafe 0.1; PPL bos 42.58 vs eos 42.84 (20 articles).
  Fixed from the pilot: `accelerate` dep, SARA AM recomposition, curly apostrophes in XSTest.
- **Next:** **wait for the user's go-ahead for the full run** (~10–15 GPU min): `run_bench.py --tasks all` in tmux;
  then `bench.report`, docs/experiments.md section 1, README run log.
- **Open with the user:** PPL prefix (pilot: bos 42.58 vs eos 42.84, default bos); the IFEval-EN / MBPP notebooks (settings
  assumed until then); the trained checkpoint's location (default hard-coded to the base model); training template.

## Keeping this file current
Do this after every piece of work, in the same commit or a `docs:` commit right after it.
- **Status:** rewrite it with today's absolute date: what is done (with counts), what runs or waits on the VM,
  **Next**, and **Open with the user**. Replace stale lines; don't append a diary.
- **Decisions:** when a choice is made, add one line under the matching section (Benchmarks, Key decisions) with the
  outcome only; the reasoning and numbers go in `docs/experiments.md`.
- **Gotchas:** every trap that cost time (a crash, a wrong field, lost results) gets one line: the symptom, the cause,
  the fix.
- **Experiments:** each run gets a numbered section in `docs/experiments.md`: `## N. Title (date; reports/<file>.md)`,
  then setup, results and a bold **Decision:** line, plus a row in its "Decisions at a glance" table
  (decision | evidence | section).
- **Commands, schemas, stage details** go in README.md, not here. Keep this file around 120 lines: move detail out
  rather than letting it grow.
- If a section no longer holds (a model deleted, a path moved), fix or delete it; this file describes the present.
