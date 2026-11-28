"""Greedy generation with vLLM (imported lazily), sized to the free GPU memory; every sampling field sent."""

import subprocess
import time


def gpu_memory():
    """(free_gb, total_gb) of GPU 0 from nvidia-smi."""
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free,memory.total",
                                   "--format=csv,noheader,nounits"], text=True)
    free, total = (float(x) / 1024 for x in out.splitlines()[0].split(","))
    return free, total


def memory_utilization(vcfg, query=gpu_memory, sleep=time.sleep):
    """min(cap, (free - margin) / total); wait while less than gpu_memory_min_gb would be usable."""
    while True:
        free, total = query()
        usable = free - vcfg["free_memory_margin_gb"]
        if usable >= vcfg["gpu_memory_min_gb"]:
            return round(min(vcfg["gpu_memory_utilization_max"], usable / total), 3)
        print(f"waiting for GPU memory: {free:.1f} GB free of {total:.1f}", flush=True)
        sleep(vcfg["wait_seconds"])


def sampling_fields(dcfg, max_tokens, seed):
    return dict(n=dcfg["n"], temperature=dcfg["temperature"], top_p=dcfg["top_p"], top_k=dcfg["top_k"],
                min_p=dcfg["min_p"], repetition_penalty=dcfg["repetition_penalty"],
                presence_penalty=dcfg["presence_penalty"], frequency_penalty=dcfg["frequency_penalty"],
                max_tokens=max_tokens, seed=seed, ignore_eos=False, skip_special_tokens=True)


class Engine:
    def __init__(self, checkpoint, revision, cfg):
        from vllm import LLM

        self.cfg = cfg
        self.gpu_memory_utilization = memory_utilization(cfg["vllm"])
        self.llm = LLM(model=checkpoint, tokenizer=checkpoint, revision=revision, tokenizer_revision=revision,
                       dtype=cfg["model"]["dtype"], max_model_len=cfg["model"]["max_context"],
                       gpu_memory_utilization=self.gpu_memory_utilization, seed=cfg["seed"],
                       generation_config="vllm", enforce_eager=cfg["vllm"]["enforce_eager"],
                       max_num_seqs=cfg["vllm"]["max_num_seqs"])

    def generate(self, prompt_ids, budgets):
        from vllm import SamplingParams

        params = [SamplingParams(**sampling_fields(self.cfg["decoding"], b, self.cfg["seed"])) for b in budgets]
        outs = self.llm.generate([{"prompt_token_ids": ids} for ids in prompt_ids], params, use_tqdm=True)
        return [dict(text=o.outputs[0].text, token_ids=list(o.outputs[0].token_ids),
                     finish_reason=o.outputs[0].finish_reason) for o in outs]
