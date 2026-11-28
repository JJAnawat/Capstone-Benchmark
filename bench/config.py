"""Load configs/bench.yaml (path overridable with BENCH_CONFIG), apply dotted CLI overrides, hash the result."""

import copy
import hashlib
import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / "configs" / "bench.yaml"


def load(path=None, overrides=()):
    path = Path(path or os.environ.get("BENCH_CONFIG") or DEFAULT_PATH)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    for item in overrides:
        key, _, value = item.partition("=")
        set_dotted(cfg, key, yaml.safe_load(value))
    cfg["_path"] = str(path)
    return cfg


def set_dotted(cfg, key, value):
    node = cfg
    *parents, last = key.split(".")
    for p in parents:
        node = node.setdefault(p, {})
    node[last] = value


def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def task_settings(cfg, task):
    """The settings block recorded in every summary: shared sections plus this task's section."""
    keep = {k: copy.deepcopy(cfg[k]) for k in ("protocol", "seed", "model", "decoding", "think", "vllm")}
    keep["task"] = copy.deepcopy(cfg["tasks"][task])
    return keep
