"""Parsing and exact scoring of tool calls, with the Python standard library only.

A call is represented as ``{"function": name, "args": {key: value}}``.

Scores of a predicted list of calls against the expected list
    tool_name_exact   the two lists have the same function names (as multisets)
    tool_call_exact   the two lists have the same calls: name and all argument keys and values
    arg_f1            F1 over the argument slots (function, key, value)

Values are compared after :func:`normalize_value`: no case, numbers as numbers, no ordinal
endings (``15th`` = ``15``), no leading article, plural words as singular words, and no
characters other than letters and digits (``P-5-2`` = ``P52``).
"""

from __future__ import annotations

import json
import re
from collections import Counter

_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)
_ORDINAL = re.compile(r"\b(\d+)(st|nd|rd|th)\b")
_NUMBER = re.compile(r"^-?\d+(\.\d+)?$")
_ARTICLES = ("the ", "a ", "an ")


def _json_objects(text: str) -> list:
    """All top-level JSON values in ``text`` (objects or lists), in order."""
    decoder = json.JSONDecoder()
    out, at = [], 0
    while at < len(text):
        match = re.search(r"[\[{]", text[at:])
        if not match:
            break
        at += match.start()
        try:
            value, end = decoder.raw_decode(text[at:])
        except json.JSONDecodeError:
            at += 1
            continue
        out.append(value)
        at += end
    return out


def parse_calls(output: str) -> list[dict]:
    """Tool calls in the text output of a model.

    Reads ``<tool_call>{"name": ..., "arguments": {...}}</tool_call>`` blocks, bare JSON
    objects, and JSON lists with the keys ``name`` or ``function`` and ``arguments`` or
    ``args``. Text that is not a call is ignored.
    """
    blocks = _TOOL_CALL.findall(output)
    values = []
    for block in blocks if blocks else [output]:
        values += _json_objects(block)
    calls = []
    for value in values:
        for item in value if isinstance(value, list) else [value]:
            if not isinstance(item, dict):
                continue
            name = item.get("name", item.get("function"))
            if isinstance(name, dict):  # {"function": {"name": ..., "arguments": ...}}
                item, name = name, name.get("name")
            args = item.get("arguments", item.get("args", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if isinstance(name, str) and isinstance(args, dict):
                calls.append({"function": name, "args": args})
    return calls


def normalize_value(value) -> str:
    """Canonical text of an argument value for the comparison."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(int(value)) if float(value).is_integer() else repr(float(value))
    if value is None:
        return ""
    stripped = str(value).strip()
    text = stripped.lower().replace(",", "") if _NUMBER.match(stripped.replace(",", "")) else stripped.lower()
    if _NUMBER.match(text):
        number = float(text)
        return str(int(number)) if number.is_integer() else repr(number)
    text = _ORDINAL.sub(r"\1", text)
    for article in _ARTICLES:
        if text.startswith(article):
            text = text[len(article):]
            break
    parts = [word for word in re.split(r"[^a-z0-9]+", text) if word]
    parts = [word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word for word in parts]
    return "".join(parts)


def normalize_call(call: dict) -> tuple[str, tuple]:
    args = {key: normalize_value(value) for key, value in call.get("args", {}).items()}
    return call["function"], tuple(sorted((key, value) for key, value in args.items() if value != ""))


def score_calls(expected: list[dict], predicted: list[dict]) -> dict:
    """Scores of ``predicted`` against ``expected`` (see the module text)."""
    exp = [normalize_call(call) for call in expected]
    got = [normalize_call(call) for call in predicted]
    exp_slots = Counter((name, key, value) for name, args in exp for key, value in args)
    got_slots = Counter((name, key, value) for name, args in got for key, value in args)
    hit = sum((exp_slots & got_slots).values())
    precision = hit / sum(got_slots.values()) if got_slots else 0.0
    recall = hit / sum(exp_slots.values()) if exp_slots else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tool_name_exact": Counter(name for name, _ in exp) == Counter(name for name, _ in got),
        "tool_call_exact": Counter(exp) == Counter(got),
        "arg_f1": f1, "arg_precision": precision, "arg_recall": recall,
        "slots_expected": sum(exp_slots.values()), "slots_predicted": sum(got_slots.values()), "slots_hit": hit,
        "calls_expected": len(exp), "calls_predicted": len(got),
    }
