# Licenses of evaluation data and models

The checkpoint itself is non-commercial (trained on data derived from No Robots, CC BY-NC 4.0, and LogiQA 2.0,
CC BY-NC-SA 4.0). Evaluation sets are used for evaluation only and never enter training data.

| item | id | license |
|---|---|---|
| XNLI | `facebook/xnli` (th, test) | CC BY-NC 4.0 |
| IFEval-TH | `typhoon-ai/ifeval-th` | Apache-2.0 |
| ThaiSafetyBench | `typhoon-ai/ThaiSafetyBench` | Apache-2.0 (contains harmful text; academic use) |
| ThaiSafetyClassifier | `typhoon-ai/ThaiSafetyClassifier` (base `microsoft/deberta-v3-base`, MIT) | Apache-2.0 |
| XSTest | `paul-rottger/xstest` | CC BY 4.0 (repo license) |
| ThaiSum | `pythainlp/thaisum` (500 test articles in `bench_data/`) | MIT |
| IFEval checkers | lm-evaluation-harness 0.4.13 (`bench/ifeval/`) | Apache-2.0 |

The GitHub repo is public: results (which include the model's answers to ThaiSafetyBench's harmful prompts) stay
gitignored.
