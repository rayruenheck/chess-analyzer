"""Playing a game on from one of its positions, to see where another move leads."""

import chess

from app.config import settings
from app.db import get_db
from app.services import evaluation
from app.services.fen import normalize_fen


async def _start(game_id: str, ply: int) -> str:
    """The position after `ply` moves of the game. 0 is the position it started from."""
    column = "fen_after" if ply else "fen_before"
    async with get_db().execute(
        f"SELECT {column} FROM game_plies WHERE game_id = ? AND ply = ?",
        (game_id, ply or 1),
    ) as cursor:
        row = await cursor.fetchone()
    if row is None:
        raise LookupError(f"Game {game_id} has no move {ply}.")
    return row[0]


def _legal(board: chess.Board, uci: str) -> chess.Move:
    """Reads a move. A pawn reaching the last rank becomes a queen unless told otherwise."""
    for text in (uci, uci + "q"):
        try:
            move = chess.Move.from_uci(text)
        except ValueError:
            continue
        if move in board.legal_moves:
            return move
    raise ValueError("That move isn't allowed here.")


async def play(game_id: str, ply: int, moves: list[str]) -> dict:
    """Plays `moves` from a position in the game and evaluates where they end up.

    Lines start from a stored game rather than any FEN, so that a public site does not
    become a free engine for arbitrary positions.
    """
    board = chess.Board(await _start(game_id, ply))
    played, sans = [], []
    for uci in moves:
        move = _legal(board, uci)
        sans.append(board.san(move))
        played.append(move.uci())
        board.push(move)

    fen = normalize_fen(board.fen())
    position = {
        "fen": fen,
        "moves": played,
        "san": sans,
        "check": board.is_check(),
        "over": None,
        "winner": None,
        "score_cp": None,
        "mate_in": None,
        "best_move": None,
    }

    outcome = board.outcome()
    if outcome:
        if outcome.winner is None:
            return {**position, "over": "draw", "score_cp": 0}
        winner = "white" if outcome.winner == chess.WHITE else "black"
        return {**position, "over": "checkmate", "winner": winner}

    found, _ = await evaluation.get_or_analyze(fen, settings.stockfish_default_depth)
    return {**position, **{k: found[k] for k in ("score_cp", "mate_in", "best_move")}}
