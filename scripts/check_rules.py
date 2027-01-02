"""Runs the question rules over the hand-labelled positions with a real Stockfish.

    python -m scripts.check_rules          compare the rules with the labels
    python -m scripts.check_rules --save   also save the engine's lines for the tests

The test suite never starts Stockfish, so it replays what --save wrote. Run this
again after changing a rule, the depth or the Stockfish version.
"""

import argparse
import asyncio
import json
from pathlib import Path

from app.services import probes, questions
from app.services.stockfish import stockfish_engine

TESTS = Path(__file__).resolve().parent.parent / "tests"
CASES = TESTS / "question_cases.json"
LINES = TESTS / "question_lines.json"
DEPTH = 18
KEEP_PLIES = 20


def line_key(fen: str, count: int, only_move: str | None) -> str:
    return f"{fen}|{count}|{only_move or ''}"


def outcome(question: dict) -> str:
    if "skip" in question:
        return f"skip:{question['skip']}"
    return "hurts" if question["hurts"] else "quiet"


async def main(save: bool) -> int:
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    recorded: dict[str, list[dict]] = {}
    ask_engine = stockfish_engine.analyse_lines

    async def record(fen, depth=None, count=1, only_move=None):
        lines = await ask_engine(fen, depth, count, only_move)
        recorded[line_key(fen, count, only_move)] = [
            {**line, "pv": line["pv"][:KEEP_PLIES]} for line in lines
        ]
        return lines

    stockfish_engine.analyse_lines = record
    try:
        threats = await asyncio.gather(
            *(probes.find_threats(case["fen"], DEPTH) for case in cases["threats"])
        )
        built = await asyncio.gather(
            *(
                questions.question_for_move(
                    case["fen"], case["move"], case["move_number"], DEPTH
                )
                for case in cases["replies"]
            )
        )
        # Squares the rule's own list leaves out, so each needs a look of its own.
        taps = {}
        for case, found in zip(cases["threats"], threats):
            for square in case.get("taps", {}):
                taps[case["name"], square] = await probes.grade_threat_tap(
                    case["fen"], square, found, DEPTH
                )
        answers = {}
        for case, question in zip(cases["replies"], built):
            for move in case.get("answers", {}):
                graded = await questions.grade_answer(question, move, DEPTH)
                answers[case["name"], move] = graded["result"]
    finally:
        stockfish_engine.analyse_lines = ask_engine
        await stockfish_engine.close()

    wrong = 0

    def report(name: str, expected, got) -> None:
        nonlocal wrong
        wrong += expected != got
        print("ok  " if expected == got else "DIFF", name, "|", got, "" if expected == got else f"(expected {expected})")

    for case, found in zip(cases["threats"], threats):
        report(case["name"], case["threat"], bool(found))
        for square, expected in case.get("taps", {}).items():
            report(f"  tap {square}", expected, taps[case["name"], square])
    for case, question in zip(cases["replies"], built):
        report(case["name"], case["expect"], outcome(question))
        for move, expected in case.get("answers", {}).items():
            report(f"  answer {move}", expected, answers[case["name"], move])

    if save:
        LINES.write_text(
            json.dumps(recorded, indent=0, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
        print(f"saved {len(recorded)} engine answers")
    return 1 if wrong else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--save", action="store_true", help="save the engine's lines for the tests")
    raise SystemExit(asyncio.run(main(parser.parse_args().save)))
