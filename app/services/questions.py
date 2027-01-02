"""Questions built from a player's own moves, asked before anything is explained.

The question is "You played b4. What does your opponent play now?". The player
answers with a move, or with "nothing serious". About half the questions should have
nothing serious in them, or players learn that there is always a trick.

Stockfish decides every answer and no model is involved, so all of this works
without an Anthropic key. `build_question` and `grade_reply` are pure: they take
engine lines and return facts, so they can be tested without an engine.

The numbers below are starting guesses, tried on 70 questions from one player.
"""

import asyncio

import chess

from app.services.classify import (
    INACCURACY_WIN_PCT,
    MISTAKE_WIN_PCT,
    phase,
    win_probability,
)
from app.services.probes import (
    POINTS,
    RULE_VERSION,
    find_threats,
    mates_within,
    points,
    points_kept,
)
from app.services.stockfish import stockfish_engine

# Outside this range the game is already decided and the answer changes little.
MIN_CHANCE, MAX_CHANCE = 20.0, 80.0
# Up to this move a position with no threat in it is just the opening.
QUIET_FROM_MOVE = 7
REPLY_PLIES = 9
REPLY_MATE_IN = 6


def chance(line: dict, colour: bool) -> float:
    """`colour`'s win chance in percent, from an engine line."""
    white = 100 * win_probability(line["score_cp"], line["mate_in"])
    return white if colour == chess.WHITE else 100 - white


def judge_reply(fen_before: str, fen_after: str, now: dict, line: dict) -> dict:
    """What one reply does to the player who just moved.

    `cost` is win chance lost compared with before their move, so it covers threats
    they ignored as well as ones they walked into.
    """
    before = chess.Board(fen_before)
    after = chess.Board(fen_after)
    me, them = before.turn, after.turn
    move = chess.Move.from_uci(line["pv"][0])
    cost = chance(now, me) - chance(line, me)
    kept = points_kept(after, line["pv"], them, points(before, them), REPLY_PLIES)
    mate = mates_within(line, them, REPLY_MATE_IN)
    return {
        "uci": move.uci(),
        "san": after.san(move),
        "cost": round(cost, 1),
        "points": kept,
        "mate": mate,
        "forcing": after.is_capture(move) or after.gives_check(move),
        "line": line["pv"][:REPLY_PLIES],
        "hurts": cost >= MISTAKE_WIN_PCT and (mate or kept >= 1),
    }


def _is_even_trade(before: chess.Board, played: chess.Move, after: chess.Board, reply: str) -> bool:
    """The player took a piece and the best reply takes back one worth the same."""
    taken = before.piece_type_at(played.to_square)
    answer = chess.Move.from_uci(reply)
    return (
        taken is not None
        and answer.to_square == played.to_square
        and POINTS[taken] == POINTS[after.piece_type_at(played.to_square)]
    )


def _has_forcing_move(board: chess.Board) -> bool:
    """Whether there is a capture or check to consider. Without one it is no question."""
    return any(board.is_capture(move) or board.gives_check(move) for move in board.legal_moves)


def _unfit(fen_before: str, move_uci: str, now: dict) -> str | None:
    """Reasons to skip a move that can be seen before looking at any reply."""
    before = chess.Board(fen_before)
    if before.is_check():
        return "in_check"
    if before.legal_moves.count() < 3:
        return "forced"
    if not MIN_CHANCE <= chance(now, before.turn) <= MAX_CHANCE:
        return "decided"
    before.push_uci(move_uci)
    return "game_over" if before.is_game_over() else None


def build_question(
    fen_before: str,
    move_uci: str,
    now: dict,
    replies: list[dict],
    threats: list[dict] | None = None,
    move_number: int | None = None,
) -> dict:
    """A question about one move, or `{"skip": reason}` when it would be a poor one.

    `now` is the engine's line before the move and `replies` its top lines after it.
    `threats` is what was already threatened before the move.

    `kind` separates mistakes that need different advice: "ignored" was threatened
    already, "allowed" was created by the move itself. Where nothing hurts, "handled"
    dealt with a real threat and "quiet" had none to deal with.
    """
    if reason := _unfit(fen_before, move_uci, now):
        return {"skip": reason}
    if not replies:
        return {"skip": "game_over"}
    before = chess.Board(fen_before)
    played = chess.Move.from_uci(move_uci)
    after = before.copy(stack=False)
    after.push(played)
    if _is_even_trade(before, played, after, replies[0]["pv"][0]):
        return {"skip": "even_trade"}

    judged = [judge_reply(fen_before, after.fen(), now, line) for line in replies]
    best = judged[0]
    threats = threats or []
    if best["hurts"]:
        known = {threat["uci"] for threat in threats}
        kind = "ignored" if best["uci"] in known else "allowed"
    elif any(reply["hurts"] for reply in judged) or abs(best["cost"]) >= INACCURACY_WIN_PCT:
        # A best reply that helps the player means the two searches disagree.
        return {"skip": "unclear"}
    elif best["points"] >= 1:
        # Level on the score sheet, but the player does lose something. Calling that
        # "nothing serious" would be wrong to anyone looking at the board.
        return {"skip": "loses_material"}
    elif not _has_forcing_move(after):
        return {"skip": "nothing_to_weigh"}
    elif not threats and move_number is not None and move_number < QUIET_FROM_MOVE:
        return {"skip": "too_early"}
    else:
        kind = "handled" if threats else "quiet"

    return {
        "rule_version": RULE_VERSION,
        "type": "reply",
        "kind": kind,
        "hurts": best["hurts"],
        "fen_before": fen_before,
        "fen": after.fen(),
        "played_uci": move_uci,
        "played_san": before.san(played),
        "phase": phase(before, move_number),
        "best_reply": best,
        "line_san": after.variation_san(
            [chess.Move.from_uci(uci) for uci in replies[0]["pv"][:6]]
        ),
        "better_san": before.san(chess.Move.from_uci(now["pv"][0])),
        "better_uci": now["pv"][0],
        "threats": threats,
        "before": now,
        "replies": judged,
    }


def grade_reply(question: dict, answer: dict | None) -> str:
    """Grades an answer. `answer` is a judged reply, or None for "nothing serious".

    Where a reply hurts: "right", "also_strong" (nearly as strong as the best one),
    "partly" (hurts, but far less), "good_idea" (some damage, not enough to count as
    hurting), "wrong" or "missed".
    Where nothing does: "right", "harmless" (a fair move that does no damage) or
    "false_alarm" (a move that helps the player instead).
    """
    best = question["best_reply"]
    if not question["hurts"]:
        if answer is None:
            return "right"
        close = best["cost"] - answer["cost"] < INACCURACY_WIN_PCT
        return "harmless" if answer["uci"] == best["uci"] or close else "false_alarm"

    if answer is None:
        return "missed"
    if answer["uci"] == best["uci"]:
        return "right"
    # Only the cost counts here. Asking for material at the end of the line as well
    # turned down good answers, because the line behind a second choice is less exact.
    if answer["cost"] < MISTAKE_WIN_PCT:
        return "good_idea" if answer["cost"] >= INACCURACY_WIN_PCT else "wrong"
    return "also_strong" if answer["cost"] >= best["cost"] / 2 else "partly"


async def question_for_move(
    fen_before: str,
    move_uci: str,
    move_number: int | None = None,
    depth: int | None = None,
    now: dict | None = None,
    reply: dict | None = None,
) -> dict:
    """Runs the engine on one move from a game and builds its question.

    `now` and `reply` are the engine's lines before and after the move, when the game's
    analysis has them. They show most poor questions up without running the engine, which
    is what takes the time.
    """
    after = chess.Board(fen_before)
    after.push_uci(move_uci)
    if after.is_game_over():
        return {"skip": "game_over"}
    if now is None:
        now = (await stockfish_engine.analyse_lines(fen_before, depth))[0]
    if reason := _unfit(fen_before, move_uci, now):
        return {"skip": reason}
    if reply is not None:
        first_look = build_question(fen_before, move_uci, now, [reply])
        if "skip" in first_look:
            return first_look
    replies, threats = await asyncio.gather(
        stockfish_engine.analyse_lines(after.fen(), depth, count=3),
        find_threats(fen_before, depth, now),
    )
    return build_question(fen_before, move_uci, now, replies, threats, move_number)


async def grade_answer(question: dict, answer_uci: str | None, depth: int | None = None) -> dict:
    """Grades the move the player actually gave, asking the engine about it if needed.

    Raises ValueError when the move is not legal in the question's position.
    """
    if answer_uci is None:
        return {"result": grade_reply(question, None), "reply": None}
    board = chess.Board(question["fen"])
    if chess.Move.from_uci(answer_uci) not in board.legal_moves:
        raise ValueError("That move is not legal here.")
    reply = next((r for r in question["replies"] if r["uci"] == answer_uci), None)
    if reply is None:
        lines = await stockfish_engine.analyse_lines(
            question["fen"], depth, only_move=answer_uci
        )
        reply = judge_reply(
            question["fen_before"], question["fen"], question["before"], lines[0]
        )
    return {"result": grade_reply(question, reply), "reply": reply}
