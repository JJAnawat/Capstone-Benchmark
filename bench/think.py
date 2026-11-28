"""Clean generations before scoring: remove <think>...</think> blocks (an unclosed <think> marks the item as
failed) and recompose Thai SARA AM. Wongwian's tokenizer applies NFKC, so it always decodes ำ (U+0E33) as
ํ + า (U+0E4D U+0E32); keyword checkers and the safety classifier expect the composed form."""

import re

_BLOCK = re.compile(r"<think>.*?</think>", re.S)


def recompose_sara_am(text):
    return text.replace("ํา", "ำ")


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
