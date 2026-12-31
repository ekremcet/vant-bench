"""``vant-bench score-multiturn``: a dialogue of several user turns under loss, with mock adapters.

A turn of the script does not repeat the values of the turns before it. The agent keeps what it
understood. So a word that is lost in turn 1 gives a wrong call in turn 1 and in each later turn that
needs the value. The command counts these carried errors.

The recognizer is ``MockASRAdapter`` and the tool-call model is ``MockToolCallAdapter``. They are not
models. The scores show how a loss moves through the turns of a session. They are not results.

For each loss level, ``--sessions`` sessions run with seeded loss masks:

    turn_exact[k]     share of the sessions in which the call of turn k is exact
    session_exact     share of the sessions in which each call is exact
    carried_errors    wrong calls of a turn whose own words gave the right values: the error comes from a turn before it
    own_errors        wrong calls of a turn with a wrong or missing value of its own
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from .adapters import mock
from .paths import repo_root

FRAMES_PER_WORD = 15  # 300 ms of 20 ms frames for each word, as in score-cascaded


def run_session(script: dict, masks: list[list[bool]]) -> list[dict]:
    """One session: the predicted call and the scores of each turn."""
    asr = mock.MockASRAdapter()
    memory: dict[str, str] = {}
    truth: dict[str, str] = {}
    out = []
    for turn, mask in zip(script["turns"], masks, strict=True):
        hypothesis = asr.transcribe(mask, metadata={"reference": turn["text"]})
        tool = mock.MockToolCallAdapter([{"text": turn["text"], "calls": [{"function": turn["function"], "args": turn["own"]}]}])
        calls = tool.predict_calls(hypothesis, [], script.get("domain", ""))
        own = dict(calls[0]["args"]) if calls else {}
        truth.update(turn["own"])
        expected = {**{key: truth[key] for key in turn["carried"]}, **turn["own"]}
        memory.update(own)
        predicted = {**{key: memory[key] for key in turn["carried"] if key in memory}, **own}
        own_ok = bool(calls) and own == turn["own"]
        exact = bool(calls) and predicted == expected
        out.append({"exact": exact, "own_ok": own_ok, "name_ok": bool(calls), "carried_error": own_ok and not exact,
                    "lost_frames": sum(mask), "frames": len(mask)})
    return out


def score(script: dict, loss: float, burst_ms: float, sessions: int, seed: int) -> dict:
    from .cli import burst_mask

    turns = len(script["turns"])
    exact = [0] * turns
    carried = own = full = names = lost = frames = 0
    for session in range(sessions):
        rng = random.Random(f"{seed}|{loss}|{session}")
        masks = [burst_mask(FRAMES_PER_WORD * len(turn["text"].split()), loss, burst_ms / 20.0, rng)
                 for turn in script["turns"]]
        rows = run_session(script, masks)
        for index, row in enumerate(rows):
            exact[index] += row["exact"]
            carried += row["carried_error"]
            own += (not row["own_ok"])
            names += row["name_ok"]
            lost += row["lost_frames"]
            frames += row["frames"]
        full += all(row["exact"] for row in rows)
    return {"loss": loss, "sessions": sessions, "turns": turns, "lost_frames": round(lost / frames, 4),
            "turn_exact": [round(count / sessions, 4) for count in exact], "session_exact": round(full / sessions, 4),
            "own_errors": own, "carried_errors": carried, "tool_names": names}


def cmd(args: argparse.Namespace) -> int:
    path = Path(args.script)
    if not path.is_file() and repo_root() is not None:
        path = repo_root() / args.script
    script = json.loads(path.read_text())
    rows = [score(script, loss, args.burst_ms, args.sessions, args.seed) for loss in args.loss]
    if args.json:
        json.dump(rows, sys.stdout, indent=1)
        print()
        return 0
    print(f"script: {script['name']} ({len(script['turns'])} turns); sessions for each loss level: {args.sessions}")
    print("note: mock adapters are in use. The scores show how a loss moves through the turns; they are not results.")
    head = "  ".join(f"turn {k + 1}" for k in range(len(script["turns"])))
    print(f"{'loss':>6}  {'lost frames':>11}  {head}  {'session':>8}  {'own errors':>10}  {'carried errors':>14}")
    for row in rows:
        per_turn = "  ".join(f"{100 * value:5.1f}%" for value in row["turn_exact"])
        print(f"{100 * row['loss']:5.0f}%  {100 * row['lost_frames']:10.1f}%  {per_turn}  {100 * row['session_exact']:7.1f}%  "
              f"{row['own_errors']:>10}  {row['carried_errors']:>14}")
    return 0


def add_parser(commands) -> None:
    parser = commands.add_parser("score-multiturn", help="a dialogue of several turns under loss, with mock adapters")
    parser.add_argument("--script", default="examples/multiturn/table_booking.json", help="the dialogue script (JSON)")
    parser.add_argument("--loss", type=float, nargs="+", default=[0.0, 0.1, 0.3], help="mean loss of the frames")
    parser.add_argument("--burst-ms", type=float, default=240.0, help="mean length of a loss burst")
    parser.add_argument("--sessions", type=int, default=40, help="sessions for each loss level")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true", help="print one JSON document")
    parser.set_defaults(handler=cmd)
