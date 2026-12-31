"""Text scores with the Python standard library only: word error rate and critical tokens.

These functions let the smoke test and custom adapters run on a CPU with no model and no
extra dependency. They use a lightweight normalizer (lower case, letters and digits only,
digit and ordinal words as digits).

A *critical token* is an argument value of an expected tool call that the user says, for
example an order number. One lost critical token is enough for a wrong tool call.
"""

from __future__ import annotations

import re

_DIGITS = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
    "thirteen": "13", "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
    "first": "1", "second": "2", "third": "3", "fourth": "4", "fifth": "5", "sixth": "6",
    "seventh": "7", "eighth": "8", "ninth": "9", "tenth": "10", "eleventh": "11", "twelfth": "12",
    "thirteenth": "13", "fourteenth": "14", "fifteenth": "15", "sixteenth": "16", "seventeenth": "17",
    "eighteenth": "18", "nineteenth": "19", "twentieth": "20", "thirtieth": "30",
}
_ORDINAL = re.compile(r"^(\d+)(st|nd|rd|th)$")


def words(text: str) -> list[str]:
    """Lower-case words of ``text``: runs of letters and digits; an apostrophe is removed."""
    return re.findall(r"[a-z0-9]+", text.lower().replace("’", "'").replace("'", ""))


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    """Smallest number of substitutions, deletions, and insertions that turn one list into the other."""
    previous = list(range(len(hypothesis) + 1))
    for i, ref_word in enumerate(reference, 1):
        current = [i] + [0] * len(hypothesis)
        for j, hyp_word in enumerate(hypothesis, 1):
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ref_word != hyp_word))
        previous = current
    return previous[-1]


def wer_counts(reference: str, hypothesis: str) -> dict:
    """Word errors and reference words of one utterance: ``{"errors": int, "words": int}``."""
    ref, hyp = words(reference), words(hypothesis)
    return {"errors": edit_distance(ref, hyp), "words": len(ref)}


def wer(pairs: list[tuple[str, str]]) -> float:
    """Word error rate of a set of (reference, hypothesis) pairs: all errors divided by all reference words."""
    counts = [wer_counts(reference, hypothesis) for reference, hypothesis in pairs]
    total = sum(count["words"] for count in counts)
    return sum(count["errors"] for count in counts) / total if total else float("nan")


def critical_tokens(text: str) -> list[str]:
    """Tokens for the match of a critical token: digit words as digits, no ordinal endings."""
    out = []
    for token in words(text):
        match = _ORDINAL.match(token)
        out.append(_DIGITS.get(match.group(1) if match else token, match.group(1) if match else token))
    return out


def contains(tokens: list[str], entity: list[str]) -> bool:
    """True when the characters of ``entity`` equal a run of whole ``tokens`` (``A B C 1 2 3`` has ``ABC123``)."""
    target = "".join(entity)
    if not target:
        return False
    for start in range(len(tokens)):
        joined = ""
        for end in range(start, len(tokens)):
            joined += tokens[end]
            if joined == target:
                return True
            if len(joined) >= len(target):
                break
    return False


def critical_token_hits(reference: str, hypothesis: str, entities: list[str]) -> list[dict]:
    """One row for each entity that the reference text has: ``{"entity", "hit"}``."""
    ref_tokens, hyp_tokens = critical_tokens(reference), critical_tokens(hypothesis)
    rows = []
    for entity in entities:
        tokens = critical_tokens(str(entity))
        if tokens and contains(ref_tokens, tokens):
            rows.append({"entity": str(entity), "hit": contains(hyp_tokens, tokens)})
    return rows


def critical_token_recall(items: list[tuple[str, str, list[str]]]) -> float:
    """Share of the critical tokens that the hypotheses have. ``items``: (reference, hypothesis, entities)."""
    hits = [row["hit"] for reference, hypothesis, entities in items
            for row in critical_token_hits(reference, hypothesis, entities)]
    return sum(hits) / len(hits) if hits else float("nan")


def entities_of_calls(calls: list[dict]) -> list[str]:
    """The argument values of a list of tool calls (``[{"function", "args"}]``) as text."""
    return [str(value) for call in calls for value in call.get("args", {}).values() if not isinstance(value, bool)]
