"""Fixed chat template from the config: render, encode without special tokens, check the probe."""


def render(template, content):
    return template.replace("{content}", content)


def encode(tokenizer, template, content):
    return tokenizer.encode(render(template, content), add_special_tokens=False)


def probe(tokenizer, model_cfg):
    """Return the probe record; raise if the rendering differs from the notebooks' asserted string."""
    rendered = render(model_cfg["chat_template"], model_cfg["probe"])
    if rendered != model_cfg["probe_rendered"]:
        raise ValueError(f"template renders {rendered!r}, expected {model_cfg['probe_rendered']!r}")
    ids = encode(tokenizer, model_cfg["chat_template"], model_cfg["probe"])
    native = None
    if getattr(tokenizer, "chat_template", None):
        native = tokenizer.apply_chat_template([{"role": "user", "content": model_cfg["probe"]}],
                                               tokenize=True, add_generation_prompt=True, return_dict=False)
    return {"rendered": rendered, "ids": ids, "native_ids": native, "matches_native": native == ids}
