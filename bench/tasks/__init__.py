"""Task registry: name -> module. Generative tasks go through runner.run_generative; others define run(ctx)."""

import importlib

TASKS = ["xnli_th", "ifeval_th", "thai_safety", "xstest", "thai_ppl"]
GENERATIVE = {"ifeval_th", "thai_safety", "xstest"}


def module(name):
    if name not in TASKS:
        raise ValueError(f"unknown task {name!r}; choose from {TASKS}")
    return importlib.import_module(f"bench.tasks.{name}")
