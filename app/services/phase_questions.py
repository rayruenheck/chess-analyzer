"""One extra kind of question each for the opening and the endgame.

"What does your opponent play now?" works in every phase, but each end of the game
also asks for something of its own. An opening is a choice you will meet again, so the
question is what you play there. An endgame has a true result, so the question is what
that result is, and then how to keep it.

Like questions.py, nothing here involves a model: Stockfish and the tablebase decide.
"""

import chess

from app.clients.lichess_tablebase import in_range
from app.services.classify import INACCURACY_WIN_PCT, MISTAKE_WIN_PCT
from app.services.fen import normalize_fen
from app.services.probes import RULE_VERSION, points, points_kept
from app.services.questions import MAX_CHANCE, MIN_CHANCE, chance
from app.services.stockfish import stockfish_engine
from app.services.tablebase import name_ending

OPENING_FROM_MOVE, OPENING_TO_MOVE = 3, 12
OUTCOME_PLIES = 10

# A move the engine dislikes still earns "risky" when this many players at the same
# level have tried it and it scores at least even for them. A gambit is the usual case.
GAMBIT_MIN_GAMES = 500
GAMBIT_MIN_SCORE = 50.0

# More than this many points apart and the result is no question.
ENDGAME_MAX_GAP = 3
_RESULTS = {"win", "draw", "loss"}
# What a move leaves the opponent with, as a result for the player who made it.
_AFTER = {
    "loss": "win",
    "win": "loss",
    "draw": "draw",
    # The fifty-move rule makes these draws.
    "cursed-win": "draw",
    "blessed-loss": "draw",
}


def grade_cost(cost: float) -> str:
    """"good", "playable" or "bad", from win chance lost against the best move."""
    if cost < INACCURACY_WIN_PCT:
        return "good"
    return "playable" if cost < MISTAKE_WIN_PCT else "bad"


async def try_move(fen: str, uci: str, now: dict, depth: int | None = None) -> dict:
    """What a move leads to, compared with the engine's line `now` from the same position.

    Raises ValueError when the move is not legal.
    """
    board = chess.Board(fen)
    move = chess.Move.from_uci(uci)
    if move not in board.legal_moves:
        raise ValueError("That move is not legal here.")
    best = uci == now["pv"][0]
    after = board.copy(stack=False)
    after.push(move)
    if after.is_checkmate():
        line, cost = {"pv": [uci]}, 0.0
    elif best:
        line, cost = now, 0.0
    else:
        line = (await stockfish_engine.analyse_lines(fen, depth, only_move=uci))[0]
        cost = max(0.0, chance(now, board.turn) - chance(line, board.turn))
    reply = line["pv"][1] if len(line["pv"]) > 1 else None
    kept = points_kept(board, line["pv"], board.turn, points(board, board.turn), OUTCOME_PLIES)
    return {
        "uci": uci,
        "san": board.san(move),
        "best": best,
        "cost": round(cost, 1),
        "result": grade_cost(cost),
        "reply_uci": reply,
        "reply_san": after.san(chess.Move.from_uci(reply)) if reply else None,
        "points_lost": max(0, -kept),
    }


def popular_moves(stats: dict | None, colour: bool) -> list[dict]:
    """What players at a level do in a position, and how it scores for the one to move."""
    rows = []
    for option in (stats or {}).get("moves") or []:
        games = option.get("white", 0) + option.get("draws", 0) + option.get("black", 0)
        if not games:
            continue
        wins = option.get("white" if colour == chess.WHITE else "black", 0)
        score = 100 * (wins + option.get("draws", 0) / 2) / games
        rows.append({"san": option["san"], "games": games, "score": round(score, 1)})
    total = sum(row["games"] for row in rows)
    for row in rows:
        row["share"] = round(100 * row["games"] / total)
    return rows


def build_opening(
    fen: str, move_uci: str, now: dict, move_number: int, stats: dict | None = None
) -> dict:
    """"It's your move. What do you play?", or `{"skip": reason}`."""
    board = chess.Board(fen)
    if board.is_check():
        return {"skip": "in_check"}
    if board.legal_moves.count() < 3:
        return {"skip": "forced"}
    if not MIN_CHANCE <= chance(now, board.turn) <= MAX_CHANCE:
        return {"skip": "decided"}
    return {
        "rule_version": RULE_VERSION,
        "type": "opening",
        "kind": "choice",
        "phase": "opening",
        "fen": board.fen(),
        "move_number": move_number,
        "played_uci": move_uci,
        "played_san": board.san(chess.Move.from_uci(move_uci)),
        "better_uci": now["pv"][0],
        "better_san": board.san(chess.Move.from_uci(now["pv"][0])),
        "before": now,
        "popular": popular_moves(stats, board.turn),
    }


def grade_opening(question: dict, tried: dict) -> str:
    """"right", "playable", "risky" (works for people, not for the engine) or "wrong"."""
    if tried["result"] == "good":
        return "right"
    crowd = next((m for m in question["popular"] if m["san"] == tried["san"]), None)
    if crowd and crowd["games"] >= GAMBIT_MIN_GAMES and crowd["score"] >= GAMBIT_MIN_SCORE:
        return "risky"
    return "playable" if tried["result"] == "playable" else "wrong"


def worth_asking_endgame(fen: str) -> bool:
    """Whether the tablebase can answer and the answer is not obvious from the count."""
    if not in_range(fen):
        return False
    board = chess.Board(fen)
    return (
        not board.is_check()
        and board.legal_moves.count() >= 3
        and abs(points(board, board.turn)) <= ENDGAME_MAX_GAP
        # Bare kings, or a lone knight, need no thought.
        and bool(board.pawns)
    )


def build_endgame(fen: str, table: dict | None, move_uci: str | None = None) -> dict:
    """"Win, draw or loss?" from a tablebase answer, or `{"skip": reason}`."""
    if not worth_asking_endgame(fen):
        return {"skip": "not_a_question"}
    if not table or table.get("category") not in _RESULTS:
        return {"skip": "no_result"}
    board = chess.Board(fen)
    outcome = table["category"]
    after = {
        move["uci"]: _AFTER[move["category"]]
        for move in table.get("moves") or []
        if move.get("category") in _AFTER
    }
    keeps = [uci for uci, result in after.items() if result == outcome]
    return {
        "rule_version": RULE_VERSION,
        "type": "endgame",
        "kind": outcome,
        "phase": "endgame",
        "fen": board.fen(),
        "ending": name_ending(normalize_fen(board.fen())),
        "played_uci": move_uci,
        "played_san": board.san(chess.Move.from_uci(move_uci)) if move_uci else None,
        # Every legal move and its result. Listed best first by the tablebase.
        "after": after,
        # Worth asking for only when some moves throw the result away.
        "has_choice": outcome != "loss" and 0 < len(keeps) < len(after),
    }
