"""Remove <think>...</think> blocks before scoring; an unclosed <think> marks the item as failed."""

import re

_BLOCK = re.compile(r"<think>.*?</think>", re.S)


def strip_think(text):
    """Return (clean_text, unclosed). Text without tags is returned unchanged."""
    if "<think>" not in text and "</think>" not in text:
        return text, False
    clean = _BLOCK.sub("", text)
    if "<think>" in clean:
        return clean.split("<think>")[0].strip(), True
    if "</think>" in clean:  # opening tag was in the prompt: everything before the close is thinking
        clean = clean.split("</think>")[-1]
    return clean.strip(), False
