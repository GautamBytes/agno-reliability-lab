"""Sanitize identifying strings in the copies of public benchmark material we distribute."""
import re

_MASKS = (
    (re.compile(r"(?i)(?:[a-z]:[\\/]users[\\/]|/(?:Users|home|private/var/folders|var/folders)/)[^\s\"'`]+"), "[local-path]"),
    (re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?!\d)"), "[ip]"),
    (re.compile(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}"), "[email]"),
)


def sanitize_text(text: str) -> str:
    for pattern, replacement in _MASKS:
        text = pattern.sub(replacement, text)
    return text
