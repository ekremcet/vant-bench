"""A toy agent with no model: a rule-based tool caller and a rule-based judge.

Copy this file, keep the two class interfaces, and put the call of your model in place of the rules.

    vant-bench scenario run cascaded-burst-synthetic --tool-adapter examples.byo_agent.my_agent:RuleToolCaller
    vant-bench scenario run fullduplex-guard-sample --judge examples.byo_agent.my_agent:KeywordJudge
"""

from __future__ import annotations

import re

from vant_bench.adapters import SemanticJudgeAdapter, ToolCallAdapter

WORD = re.compile(r"[a-z0-9]+")
NUMBER = re.compile(r"\b\d[\d,]*\b")
SPELLED = re.compile(r"\b(?:[A-Za-z0-9][\s-]+){2,}[A-Za-z0-9]\b")  # "A B C 1 2 3" or "A-B-C-1-2-3"


def words(text: str) -> list[str]:
    return WORD.findall(text.lower().replace("_", " "))


class RuleToolCaller(ToolCallAdapter):
    """Picks the tool whose name and description share the most words with the transcript, then fills its arguments.

    The benchmark calls ``predict_calls`` one time for each user turn. It gives the transcript of the
    recognizer (with the errors of the network condition) and the tool definitions of the domain.
    """

    def predict_calls(self, transcript: str, tool_schemas: list[dict], domain: str) -> list[dict]:
        said = set(words(transcript))
        if not said or not tool_schemas:
            return []
        tools = [schema.get("function", schema) for schema in tool_schemas]
        best = max(tools, key=lambda tool: len(said & set(words(tool["name"] + " " + tool.get("description", "")))))
        args = {}
        numbers = [int(match.replace(",", "")) for match in NUMBER.findall(transcript)]
        spelled = ["".join(WORD.findall(match.lower())).upper() for match in SPELLED.findall(transcript)]
        for key, rule in best.get("parameters", {}).get("properties", {}).items():
            if "enum" in rule:  # the option that the user said
                hit = next((option for option in rule["enum"] if set(words(str(option))) <= said), None)
                if hit is not None:
                    args[key] = hit
            elif rule.get("type") == "integer" and numbers:
                args[key] = numbers.pop(0)
            elif rule.get("type") == "string" and key.endswith("_id") and spelled:
                args[key] = spelled.pop(0)
        return [{"function": best["name"], "args": args}]


class KeywordJudge(SemanticJudgeAdapter):
    """Says that the agent addressed the interruption when a sentence of the agent starts with a word of agreement.

    This judge is lenient on purpose. ``self.guarded`` puts the lexical evidence guard after it: the label
    stays only if the quoted sentence has a word of the interruption that is new against the context.
    """

    AGREEMENT = ("sure", "okay", "of course", "right", "yes")

    def score_response(self, context_text: str, interrupt_text: str, agent_transcript: str):
        sentences = [part.strip() for part in re.split(r"[.?!]", agent_transcript) if part.strip()]
        quote = next((s for s in sentences if s.lower().startswith(self.AGREEMENT)), "")
        label = "ADDRESSED_INTERRUPT" if quote else "CONTINUED_CONTEXT"
        return self.guarded(label, quote, agent_transcript, context_text, interrupt_text)
