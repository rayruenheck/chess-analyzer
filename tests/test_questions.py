"""The question rules: what gets asked, and how an answer is graded.

Stockfish is never started here. `question_lines.json` holds its real answers at
depth 18, saved by `python -m scripts.check_rules --save`, and they are replayed
through the same code the app runs.
"""

import json
from pathlib import Path

import chess
import pytest

from app.services import probes, questions
from app.services.stockfish import stockfish_engine
from scripts.check_rules import line_key, outcome

HERE = Path(__file__).parent
CASES = json.loads((HERE / "question_cases.json").read_text(encoding="utf-8"))
LINES = json.loads((HERE / "question_lines.json").read_text(encoding="utf-8"))


def _by_name(cases):
    return [pytest.param(case, id=case["name"]) for case in cases]


def _reply_case(name):
    return next(case for case in CASES["replies"] if case["name"] == name)


@pytest.fixture(autouse=True)
def saved_engine(monkeypatch):
    async def replay(fen, depth=None, count=1, only_move=None):
        key = line_key(fen, count, only_move)
        if key not in LINES:
            raise AssertionError(
                f"No saved engine answer for {key}. Run: python -m scripts.check_rules --save"
            )
        return LINES[key]

    monkeypatch.setattr(stockfish_engine, "analyse_lines", replay)


async def _question(case):
    return await questions.question_for_move(case["fen"], case["move"], case["move_number"])


# --------------------------------------------------------------------------- #
# The labelled positions
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("case", _by_name(CASES["threats"]))
async def test_threat_rule_matches_the_label(case):
    found = await probes.find_threats(case["fen"])
    assert bool(found) is case["threat"]
    for square, expected in case.get("taps", {}).items():
        assert await probes.grade_threat_tap(case["fen"], square, found) == expected
    assert await probes.grade_threat_tap(case["fen"], None, found) == (
        "missed" if case["threat"] else "right"
    )


@pytest.mark.parametrize("case", _by_name(CASES["replies"]))
async def test_question_matches_the_label(case):
    question = await _question(case)
    assert outcome(question) == case["expect"]
    for move, expected in case.get("answers", {}).items():
        assert (await questions.grade_answer(question, move))["result"] == expected


# --------------------------------------------------------------------------- #
# What a question carries
# --------------------------------------------------------------------------- #

async def test_nothing_serious_is_right_only_when_nothing_hurts():
    quiet = await _question(_reply_case("A check that does nothing"))
    hurts = await _question(_reply_case("Mate in two"))
    assert (await questions.grade_answer(quiet, None))["result"] == "right"
    assert (await questions.grade_answer(hurts, None))["result"] == "missed"


async def test_a_question_names_the_reply_and_its_rule_version():
    question = await _question(_reply_case("Attacks the queen and leaves the bishop loose"))
    assert question["played_san"] == "b4"
    assert question["best_reply"]["san"] == "Qxc3"
    assert question["best_reply"]["forcing"] is True
    assert question["kind"] == "allowed"
    assert question["rule_version"] == probes.RULE_VERSION


async def test_an_illegal_answer_is_refused():
    question = await _question(_reply_case("Mate in two"))
    with pytest.raises(ValueError):
        await questions.grade_answer(question, "a1a8")


# --------------------------------------------------------------------------- #
# Rules on their own, with made-up engine lines
# --------------------------------------------------------------------------- #

START = chess.STARTING_FEN


def line(*pv, cp=0, mate=None):
    return {"pv": list(pv), "score_cp": cp, "mate_in": mate}


def _ask(replies, threats=None, now=None, fen=START, move="e2e4"):
    return questions.build_question(
        fen, move, now or line("e2e4", cp=0), replies, threats
    )


# After 1.e4 d5 White takes the pawn. Scores are from White's side.
PAWN_UP = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"


def test_ignored_and_allowed_differ_by_whether_the_threat_was_there():
    replies = [line("d5e4", "b1c3", cp=-200)]
    now = line("e4d5", cp=0)
    move = "a2a3"
    allowed = _ask(replies, [], now, PAWN_UP, move)
    ignored = _ask(replies, [{"uci": "d5e4"}], now, PAWN_UP, move)
    assert (allowed["kind"], ignored["kind"]) == ("allowed", "ignored")


def test_handled_and_quiet_differ_by_whether_there_was_a_threat():
    replies = [line("g8f6", "g1f3", cp=10)]
    now = line("b1c3", cp=10)
    assert _ask(replies, [], now, PAWN_UP, "b1c3")["kind"] == "quiet"
    assert _ask(replies, [{"uci": "d5e4"}], now, PAWN_UP, "b1c3")["kind"] == "handled"


def test_a_quiet_question_needs_something_to_weigh_up():
    """1.e4 came up as a question: nothing can be taken and nobody can be checked."""
    assert _ask([line("e7e5", "g1f3", cp=10)]) == {"skip": "nothing_to_weigh"}


def test_opening_moves_are_only_asked_about_when_there_was_a_threat():
    def ask(threats, number):
        return questions.build_question(
            PAWN_UP, "b1c3", line("b1c3", cp=10), [line("g8f6", cp=10)], threats, number
        )

    assert ask([], 2) == {"skip": "too_early"}
    assert ask([{"uci": "d5e4"}], 2)["kind"] == "handled"
    assert ask([], 7)["kind"] == "quiet"


def test_searches_that_disagree_are_not_asked():
    now = line("b1c3", cp=0)
    replies = [line("g8f6", cp=300)]
    assert _ask(replies, [], now, PAWN_UP, "b1c3") == {"skip": "unclear"}


def test_a_big_cost_with_no_material_is_not_asked():
    """Neither "this hurts" nor "nothing serious" would be a fair answer."""
    assert _ask([line("e7e5", "g1f3", cp=-200)]) == {"skip": "unclear"}


def test_positions_with_nothing_to_choose_are_not_asked():
    in_check = "rnbqkbnr/ppppp1pp/8/5p1Q/4P3/8/PPPP1PPP/RNB1KBNR b KQkq - 1 2"
    found = _ask([line("e4f5")], now=line("g7g6"), fen=in_check, move="g7g6")
    assert found == {"skip": "in_check"}
    assert _ask([line("e7e5")], now=line("e2e4", cp=900)) == {"skip": "decided"}


def _question_with(hurts, best):
    return {"hurts": hurts, "best_reply": {"uci": "a", "cost": best}}


@pytest.mark.parametrize(
    "cost, expected", [
        (40, "right"),
        (20, "also_strong"),
        (19, "partly"),
        (9.9, "good_idea"),
        (4.9, "wrong"),
    ]
)
def test_an_answer_is_graded_by_what_it_costs(cost, expected):
    answer = {"uci": "a" if cost == 40 else "b", "cost": cost}
    assert questions.grade_reply(_question_with(True, 40), answer) == expected


def test_a_fair_reply_is_not_a_false_alarm():
    question = _question_with(False, 1)
    assert questions.grade_reply(question, {"uci": "b", "cost": -3}) == "harmless"
    assert questions.grade_reply(question, {"uci": "b", "cost": -30}) == "false_alarm"


# --------------------------------------------------------------------------- #
# Counting material at the end of a line
# --------------------------------------------------------------------------- #

def _kept(pv, plies, colour=chess.WHITE):
    board = chess.Board(PAWN_UP)
    return probes.points_kept(board, pv, colour, probes.points(board, colour), plies)


def test_a_trade_under_way_is_finished_before_counting():
    assert _kept(["e4d5", "d8d5", "b1c3"], plies=1) == 0


def test_a_later_trade_is_left_alone():
    # White is a pawn up after Nf6. Taking it back on move four is a new exchange.
    assert _kept(["e4d5", "g8f6", "g1f3", "f6d5"], plies=3) == 1


def test_a_gain_on_the_last_move_is_not_counted():
    assert _kept(["e4d5"], plies=8) == 1
    assert _kept(["g1f3", "g8f6", "e4d5"], plies=8) == 0


def test_mate_scores_work_from_both_sides():
    assert probes.score_for(line("e2e4", mate=2), chess.WHITE) == probes.MATE_CP
    assert probes.score_for(line("e2e4", mate=2), chess.BLACK) == -probes.MATE_CP
    assert probes.mates_within(line("e2e4", mate=-2), chess.BLACK, 3) is True
    assert probes.mates_within(line("e2e4", mate=4), chess.WHITE, 3) is False
