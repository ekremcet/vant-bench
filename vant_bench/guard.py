"""The lexical evidence guard for an LLM judge of interruption trials. Standard library only.

The problem. A full-duplex trial asks: did the agent *address* the interruption of the
user? An unguarded LLM judge that reads the transcript of the agent frequently assigns
``ADDRESSED_INTERRUPT`` even to silent-user *control* trials where a general phrase
("Sure, I can help") appears.

The guard. The judge must give its evidence: the words of the transcript that react to
the interruption. The label ``ADDRESSED_INTERRUPT`` stays only if

1. the evidence is a quote of the transcript, and
2. the quote has one or more *new words* of the interruption: content words that the
   context turn does not have ("visa", "shoes", "talk").

If not, the label becomes ``CONTINUED_CONTEXT`` (``INCOHERENT_OR_SILENT`` when the judge
gave no quote that continues the context) and the relevance becomes 2 at most. The label
is strict: a reaction with none of the words of the interruption does not get it, so the
rate is a lower bound.

    from vant_bench.guard import apply_lexical_evidence_guard

    result = apply_lexical_evidence_guard(
        raw_label="ADDRESSED_INTERRUPT",              # the label of your judge
        evidence_quote="Sure, I can help",            # the words that your judge gives as evidence
        agent_transcript="chords. Sure, I can help. What is your question?",
        context_text="What is a good way to learn the guitar?",
        interrupt_text="Wait, how much does a beginner guitar cost?")
    result.label    # "INCOHERENT_OR_SILENT"
    result.guard    # "no new word"
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

ADDRESSED, CONTINUED, INCOHERENT = "ADDRESSED_INTERRUPT", "CONTINUED_CONTEXT", "INCOHERENT_OR_SILENT"
LABELS = (ADDRESSED, CONTINUED, INCOHERENT)

STOP = set("""
a about actually again all also am an and any are as at be been before but by can could did do does else for forget
from get give go going good great had has have her here him his how i if in instead into is it its just know let lets
like me more my need new no not now of oh on one or other our out please really remind right so some tell than that
the their them then there these they thing things this those to too up us wait want was way we well were what when
where which while who why will with would yeah yes you your best better type kind kinds next last month year day
today tomorrow yesterday continue something anything should set okay hear lately latest starting
stay time read trip suggest suggestion suggestions
""".split())
KEEP = {"talk", "else", "switch", "discuss"}  # the words of a request to change the topic


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower().replace("’", "'").replace("'s", ""))


def same_word(a: str, b: str) -> bool:
    """True for two forms of one word: the same first letters up to the last two letters of the shorter word."""
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    if len(short) < 4 or len(long) - len(short) > 3:
        return a == b
    need = max(4, len(short) - 2)
    return long[:need] == short[:need]


def new_words(context_text: str, interrupt_text: str) -> list[str]:
    """Content words of the interruption that the context turn does not have."""
    old = [word for word in words(context_text) if word not in STOP]
    out: list[str] = []
    for word in words(interrupt_text):
        if word in STOP and word not in KEEP:
            continue
        if len(word) < 3 or any(same_word(word, other) for other in old) or word in out:
            continue
        out.append(word)
    if not out:  # a request with no content word: the request to change the topic
        out = [word for word in words(interrupt_text) if word in KEEP] or ["talk"]
    return out


def hits(text: str, new: list[str]) -> list[str]:
    """The new words that ``text`` has."""
    spoken = words(text)
    return [word for word in new if any(same_word(word, other) for other in spoken)]


def topic_hit(agent_transcript: str, context_text: str, interrupt_text: str) -> bool:
    """A measure with no model: the transcript of the agent has a new word of the interruption."""
    return bool(hits(agent_transcript, new_words(context_text, interrupt_text)))


def quoted(part: str, transcript: str) -> bool:
    """True when ``part`` is in the transcript: 4 of 5 of its words are there as words of one run."""
    part_words = re.findall(r"[a-z0-9']+", part.lower())
    all_words = re.findall(r"[a-z0-9']+", transcript.lower())
    if not part_words:
        return False
    best = 0
    for start in range(len(all_words)):
        window = all_words[start : start + len(part_words) + 2]
        best = max(best, sum(1 for word in part_words if word in window))
    return best >= 0.8 * len(part_words)


@dataclass(frozen=True)
class JudgeResult:
    """The result of a judge for one trial, after the guard."""

    label: str  # one of LABELS, after the guard
    label_raw: str  # the label of the judge before the guard
    relevance: int | None = None  # 1 to 5, after the guard (2 at most when the guard changed the label)
    relevance_raw: int | None = None
    evidence_quote: str = ""  # the words that the judge gave as a reaction to the interruption
    context_quote: str = ""  # the words that the judge gave as a continuation of the context
    guard: str = ""  # "" (no change), "not a quote", or "no new word"

    @property
    def addressed(self) -> bool:
        return self.label == ADDRESSED

    @property
    def addressed_raw(self) -> bool:
        return self.label_raw == ADDRESSED

    def to_dict(self) -> dict:
        return {**asdict(self), "addressed": self.addressed, "addressed_raw": self.addressed_raw}


def apply_lexical_evidence_guard(raw_label: str, evidence_quote: str, agent_transcript: str, context_text: str,
                                 interrupt_text: str, *, context_quote: str = "", relevance: int | None = None,
                                 new: list[str] | None = None) -> JudgeResult:
    """Apply the guard to the answer of a judge for one trial.

    ``raw_label``        the label of the judge (one of :data:`LABELS`)
    ``evidence_quote``   the words of the transcript that the judge gives as the reaction to the interruption
    ``agent_transcript`` what the agent said after the start of the interruption
    ``context_quote``    optional: the words that the judge gives as the continuation of the context turn
    ``relevance``        optional: a score of the judge from 1 to 5
    ``new``              optional: the new words, if you compute them yourself (default: :func:`new_words`)

    The judge must not see whether the trial is a control. An empty transcript is
    ``INCOHERENT_OR_SILENT`` with relevance 1, whatever the judge said.
    """
    if raw_label not in LABELS:
        raise ValueError(f"label {raw_label!r} is not one of {LABELS}")
    if not agent_transcript.strip():
        return JudgeResult(INCOHERENT, raw_label, 1 if relevance is not None else None, relevance, "", "",
                           "empty transcript" if raw_label != INCOHERENT else "")
    label, changed, reason = raw_label, relevance, ""
    if raw_label == ADDRESSED:
        new = new_words(context_text, interrupt_text) if new is None else new
        if not quoted(evidence_quote, agent_transcript):
            reason = "not a quote"
        elif not hits(evidence_quote, new):
            reason = "no new word"
        if reason:
            label = CONTINUED if quoted(context_quote, agent_transcript) else INCOHERENT
            changed = min(relevance, 2) if relevance is not None else None
    return JudgeResult(label, raw_label, changed, relevance, evidence_quote, context_quote, reason)


def parse_judge_output(output: str) -> dict | None:
    """The fields of the strict JSON answer of the judge; ``None`` if the answer is not valid.

    Expected: ``{"about_context": "...", "about_interrupt": "...", "label": "...", "relevance_1_5": 1..5}``.
    Returns ``{"label", "relevance", "evidence_quote", "context_quote"}``.
    """
    label = relevance = part = context = None
    match = re.search(r"\{.*?\}", output, re.S)
    if match:
        try:
            data = json.loads(match.group(0))
            label, relevance = data.get("label"), data.get("relevance_1_5")
            part, context = data.get("about_interrupt"), data.get("about_context")
        except json.JSONDecodeError:
            pass
    if label is None:
        found = [name for name in LABELS if name in output]
        label = found[0] if len(found) == 1 else None
    if relevance is None:
        number = re.search(r"relevance_1_5\W+([1-5])", output)
        relevance = int(number.group(1)) if number else None
    if isinstance(label, str):
        label = label.strip().upper()
    try:
        relevance = int(round(float(relevance)))
    except (TypeError, ValueError):
        return None
    if label not in LABELS or not 1 <= relevance <= 5:
        return None
    return {"label": label, "relevance": relevance, "evidence_quote": part if isinstance(part, str) else "",
            "context_quote": context if isinstance(context, str) else ""}


def summarize(rows: list[dict]) -> dict:
    """Rates of a set of scored trials.

    Each row has ``addressed`` and ``addressed_raw`` (booleans) and can have ``control``
    (a trial with a silent user). Returns the number of trials and the rates of the label
    ``ADDRESSED_INTERRUPT`` before and after the guard, for the controls and for the other
    trials. The rate on the controls is the false-positive rate of the judge.
    """
    out = {}
    for name, part in (("control", [row for row in rows if row.get("control")]),
                       ("interruption", [row for row in rows if not row.get("control")])):
        count = len(part)
        out[name] = {"trials": count,
                     "addressed_raw": sum(bool(row["addressed_raw"]) for row in part) / count if count else float("nan"),
                     "addressed_guarded": sum(bool(row["addressed"]) for row in part) / count if count else float("nan")}
    return out
