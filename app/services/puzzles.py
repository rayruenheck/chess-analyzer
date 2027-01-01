"""Sets of real Lichess puzzles on the weakness a report found.

Lichess's puzzles come from real games and are checked to have one right answer, which
positions written by a model would not be. The model never picks a position: its
advice is only read for the theme it names.
"""

import re
from collections import Counter

import chess

from app.clients.lichess import lichess_client

# Lichess's theme, what to call it, and how coaching text refers to it.
THEMES = {
    "rookEndgame": ("Rook endgames", r"\brook(?: and pawn)? end(?:game|ing)s?\b"),
    "pawnEndgame": ("Pawn endgames", r"\bpawn end(?:game|ing)s?\b|\bking and pawn\b"),
    "queenEndgame": ("Queen endgames", r"\bqueen end(?:game|ing)s?\b"),
    "bishopEndgame": ("Bishop endgames", r"\bbishop end(?:game|ing)s?\b"),
    "knightEndgame": ("Knight endgames", r"\bknight end(?:game|ing)s?\b"),
    "fork": ("Forks", r"\bfork(?:s|ed|ing)?\b"),
    "pin": ("Pins", r"\bpin(?:s|ned|ning)?\b"),
    "skewer": ("Skewers", r"\bskewer(?:s|ed|ing)?\b"),
    "discoveredAttack": ("Discovered attacks", r"\bdiscovered (?:attack|check)s?\b"),
    "doubleCheck": ("Double checks", r"\bdouble checks?\b"),
    "backRankMate": ("Back-rank mates", r"\bback[- ]rank\b"),
    "hangingPiece": ("Hanging pieces", r"\bhanging\b|\bundefended\b|\bloose pieces?\b"),
    "promotion": ("Promotion", r"\bpromot(?:e|es|ing|ion)\b"),
}
GENERAL_ENDGAME = ("endgame", "Endgames", r"\bend(?:game|ing)s?\b")
NAMES = {theme: name for theme, (name, _) in THEMES.items()} | {"endgame": "Endgames"}

_ENDINGS = {
    "rook endgame": "rookEndgame",
    "rook and pawn versus rook (Lucena and Philidor)": "rookEndgame",
    "king and pawn endgame": "pawnEndgame",
    "king and pawn versus king": "pawnEndgame",
    "queen endgame": "queenEndgame",
    "bishop endgame": "bishopEndgame",
    "opposite-coloured bishops": "bishopEndgame",
    "knight endgame": "knightEndgame",
}

# Enough to skip a few without asking Lichess again.
BATCH = 15

# How far above the player's game rating to aim, so that the puzzles stretch them.
STRETCH = 200


def _named_in(text: str) -> str | None:
    """The first theme the text mentions, by name or in a lichess.org/training link."""
    found = []
    for theme, (_, words) in THEMES.items():
        match = re.search(rf"training/{theme}\b|(?i:{words})", text)
        if match:
            found.append((match.start(), theme))
    if found:
        return min(found)[1]
    theme, _, words = GENERAL_ENDGAME
    return theme if re.search(words, text, re.IGNORECASE) else None


def choose(feedback: dict, rates: dict | None, endgame_flips: list[dict]) -> dict | None:
    """The theme to practise: what the coach prescribed, else what the numbers show."""
    first = (feedback.get("weaknesses") or [{}])[0]
    theme = _named_in(" ".join(feedback.get("drills") or [])) or _named_in(
        " ".join(first.get(k) or "" for k in ("title", "detail", "try_this"))
    )
    if theme is None:
        tactics = ((rates or {}).get("punished_by") or {}).get("themes") or {}
        weak = [(row["enrichment"], t) for t, row in tactics.items() if row.get("drill")]
        theme = max(weak)[1] if weak else None
    if theme is None:
        endings = Counter(_ENDINGS[f["ending"]] for f in endgame_flips if f["ending"] in _ENDINGS)
        theme = endings.most_common(1)[0][0] if endings else None
    return {"theme": theme, "name": NAMES[theme]} if theme else None


def _difficulty(rating: int | None) -> str:
    """Lichess only takes a relative difficulty. Without a login "normal" is about 1350,
    "easiest" about 900 and "hardest" about 2000."""
    if rating is None:
        return "normal"
    for below, name in ((1000, "easiest"), (1300, "easier"), (1600, "normal"), (1900, "harder")):
        if rating + STRETCH < below:
            return name
    return "hardest"


def _position(board: chess.Board) -> dict:
    """A position to show, with every move that would mate: any of them solves a puzzle,
    whichever one Lichess lists."""
    mates = {}
    for move in board.legal_moves:
        board.push(move)
        if board.is_checkmate():
            mates[move.uci()] = board.fen()
        board.pop()
    return {
        "fen": board.fen(),
        "move": board.peek().uci() if board.move_stack else None,
        "check": board.is_check(),
        "mates": mates,
    }


def _prepare(raw: dict) -> dict:
    """Replays the source game to the puzzle, then its solution, so the page needs no
    rules of its own. Raises ValueError if the moves do not fit."""
    board = chess.Board()
    for san in raw["game"]["pgn"].split():
        board.push_san(san)
    puzzle = raw["puzzle"]
    positions = [_position(board)]
    for uci in puzzle["solution"]:
        board.push(board.parse_uci(uci))
        positions.append(_position(board))
    return {
        "id": puzzle["id"],
        "rating": puzzle["rating"],
        "solution": puzzle["solution"],
        "positions": positions,
    }


async def get(theme: str, rating: int | None = None) -> list[dict]:
    if theme not in NAMES:
        raise LookupError("There are no puzzles on that theme.")
    ready = []
    for raw in await lichess_client.get_puzzles(theme, BATCH, _difficulty(rating)):
        try:
            ready.append(_prepare(raw))
        except ValueError:
            continue
    return ready
