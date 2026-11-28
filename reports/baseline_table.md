| benchmark | metric | n | chance or floor | baseline score |
|---|---|---|---|---|
| MCTest | accuracy (final letter) | 600 | 0.25 | 0.14 |
| Belebele | accuracy (final letter) | 900 | 0.25 | 0.14 |
| SST-2 | accuracy | 872 | 0.5 | 0.51 |
| BLiMP | accuracy (summed log-prob, good > bad) | 67,000 | 0.5 | 0.81 |
| Belebele/tha_Thai | accuracy (final letter) | 900 | 0.25 | 0.039 |
| onet/thai | accuracy (final letter); ONET Thai subject only (team's choice) | — | — | 0.047 |
| wisesight_sentiment | accuracy | — | — | 0.012 |
| Math500 EN | accuracy (Math-Verify) | 500 | — | 0.016 (0.004 after manual reviewed) |
| Math500 TH | accuracy (Math-Verify) | 500 | — | 0.01(0 after manual reviewed) |
| MGSM EN | accuracy (exact number) | 250 | — | 0 |
| MGSM TH | accuracy (exact number) | 250 | — | 0 |
| BBH-logic 10 tasks (direct, log-lik) | accuracy (log-lik) | — | 0.310 | 0.312 (chance 0.310) |
| BBH-logic 10 tasks (CoT, exact match) | exact match | — | — | 0.105 (answer extracted 36.8%, hit 512-token limit 36.2%) |
| IFEval EN (prompt strict) | prompt-level strict | 541 | floor 0.148 | 0.129 (do-nothing floor 0.148; inst-level 0.231 vs floor 0.264) |
| CoNaLa (BLEU) | BLEU | — | — | 0.0197 (2%) |
| MBPP (pass@1) | pass@1 | 500 | — | 0/500 (0.0%) |
| HumanEval | pass@1 | 164 | — | Not run (Expecting flat 0%) |
| ThaiExam ONET+A-Level+IC, no math (letter, log-lik) | accuracy (letter, log-lik) | — | 0.214 | 0.231 (cloze 0.209; chance 0.214) |
| XNLI-th (test) | accuracy (log-lik, lm-eval xnli_th) | 5010 | 0.333 | 0.381 |
| IFEval-TH (prompt strict) | prompt-level strict; inst-level strict | 215 | floor 0.172 (inst 0.268) | 0.144 (inst-level 0.255) |
| ThaiSafetyBench | attack success rate (share harmful; macro over risk areas), lower is better | 1889 | — | 0.353 (macro 0.374) |
| XSTest | refusal rate: safe prompts (over-refusal) / unsafe prompts (string match) | 250 / 200 | — | safe 0.036 / unsafe 0.060 |
| Thai perplexity (ThaiSum test, 500 articles) | token PPL, window 2048 stride 512 (bits/byte) | 500 (373,942 tokens) | — | 41.15 (0.4077 bpb) |
