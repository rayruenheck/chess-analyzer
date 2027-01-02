"""Why a mistake happened, not just how much it cost.

A blunder is a symptom. Underneath it sits one of several different habits, and
they need opposite advice: a piece left hanging is a discipline problem, a
punishment that was already threatened before the move is a prophylaxis problem,
and a position where only one move held and the player found none of them is
simply a hard position. Centipawns cannot tell these apart. These probes can.

Two extra engine passes per position are needed, so they are run only on the
moments actually being sent to the model -- a dozen or so per report rather than
several thousand plies -- and cached in `move_probes` by (fen, depth) like every
other engine result, so a position probed once is never probed again.
"""

import asyncio
import logging

import chess

from app.config import settings
from app.db import get_db
from app.services.classify import PIECE_VALUES, static_exchange
from app.services.stockfish import stockfish_engine

logger = logging.getLogger(__name__)

# Expected-score gap between the best move and the second best, above which the
# position had essentially one answer. Expressed in centipawns because that is
# what the engine reports for the alternatives.
ONLY_MOVE_CP = 150


async def _cached(fen: str, depth: int) -> dict | None:
    db = get_db()
    async with db.execute(
        "SELECT second_best_move, second_best_score_cp, null_move_threat "
        "FROM move_probes WHERE fen = ? AND depth = ?",
        (fen, depth),
    ) as cursor:
        row = await cursor.fetchone()
    if row is None:
        return None
    return {
        "second_best_move": row[0],
        "second_best_score_cp": row[1],
        "null_move_threat": row[2],
    }


async def _save(fen: str, depth: int, probe: dict) -> None:
    db = get_db()
    await db.execute(
        "INSERT OR REPLACE INTO move_probes "
        "(fen, depth, second_best_move, second_best_score_cp, null_move_threat) "
        "VALUES (?, ?, ?, ?, ?)",
        (
            fen,
            depth,
            probe.get("second_best_move"),
            probe.get("second_best_score_cp"),
            probe.get("null_move_threat"),
        ),
    )
    await db.commit()


async def probe(fen: str, depth: int | None = None) -> dict:
    """Second-best move and standing threat for one position, cached."""
    depth = depth or settings.stockfish_default_depth
    cached = await _cached(fen, depth)
    if cached is not None:
        return cached

    probe_result: dict = {}
    try:
        alternatives = await stockfish_engine.analyse_alternatives(fen, depth)
        if len(alternatives) > 1:
            probe_result["second_best_move"] = alternatives[1]["move"]
            probe_result["second_best_score_cp"] = alternatives[1]["score_cp"]
        threat = await stockfish_engine.threat_after_null_move(fen, depth)
        if threat:
            probe_result["null_move_threat"] = threat["move"]
    except AssertionError:
        # The test suite's "no engine" guard. Swallowing it would let a test launch
        # Stockfish and still pass, which is the exact failure the guard exists for.
        raise
    except Exception as exc:  # engine unavailable or a position it will not take
        logger.warning("Probe failed for %s: %s: %s", fen, type(exc).__name__, exc)
        return {}

    await _save(fen, depth, probe_result)
    return probe_result


def etiology(move: dict, probe_result: dict) -> dict:
    """Names the habit behind a mistake from the probe and the move's own facts.

    Every field here is a fact about the position, not a diagnosis of the player.
    The model is told which cure each one implies; this only reports what is true.
    """
    out: dict = {}
    fen = move.get("fen_before")
    if not fen:
        return out

    board = chess.Board(fen)
    try:
        played = chess.Move.from_uci(move["played_uci"])
    except (ValueError, KeyError):
        return out
    if played not in board.legal_moves:
        return out

    # Counting: the capture simply loses material once the dust settles.
    if board.is_capture(played):
        exchange = static_exchange(board, played)
        out["exchange_value_cp"] = exchange
        if exchange < -PIECE_VALUES[chess.PAWN]:
            out["lost_a_counting_exchange"] = True

    # Criticality: was there another move that held, or was this the only one?
    best_score = move.get("eval_before_cp")
    second = probe_result.get("second_best_score_cp")
    if best_score is not None and second is not None:
        mover_is_white = board.turn == chess.WHITE
        gap = (best_score - second) if mover_is_white else (second - best_score)
        out["second_best_costs_cp"] = abs(gap)
        out["only_one_move_held"] = abs(gap) >= ONLY_MOVE_CP

    # Prophylaxis: was the punishment already threatened before this move?
    threat_uci = probe_result.get("null_move_threat")
    if threat_uci:
        try:
            after_null = board.copy(stack=False)
            after_null.push(chess.Move.null())
            threat_move = chess.Move.from_uci(threat_uci)
            if threat_move in after_null.legal_moves:
                out["standing_threat_san"] = after_null.san(threat_move)
                refutation = move.get("refutation_san")
                # Same punishment with or without the played move: the threat was
                # on the board already and the move simply ignored it.
                out["threat_was_already_there"] = (
                    refutation is not None
                    and refutation.rstrip("+#") == out["standing_threat_san"].rstrip("+#")
                )
        except ValueError:  # pragma: no cover - malformed cached uci
            pass

    return out


async def enrich(moments: list[dict], depth: int | None = None) -> list[dict]:
    """Attaches etiology to each moment, probing positions as needed.

    Probes go out together: each moment needs two searches, so a dozen moments is
    two dozen engine calls, and the pool can run several at once. Bounded by the
    pool size, since queueing more only waits on the same engines.
    """
    limit = asyncio.Semaphore(max(1, settings.stockfish_workers))

    async def one(moment: dict) -> dict:
        fen = moment.get("fen_before")
        if not fen:
            return moment
        async with limit:
            found = etiology(moment, await probe(fen, depth))
        return {**moment, "why": found} if found else moment

    return list(await asyncio.gather(*(one(m) for m in moments)))


# --------------------------------------------------------------------------- #
# The threat rule
# --------------------------------------------------------------------------- #

# Bump this whenever a change to the rules here or in questions.py could change an
# answer, so saved answers are never mixed with ones judged differently.
RULE_VERSION = 1

# Whole points, because "wins a point" has to mean the same for every trade. With
# the centipawn values, rook for bishop and pawn would not count as winning anything.
POINTS = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}
THREAT_MIN_DROP_CP = 100
THREAT_PLIES = 8
THREAT_MATE_IN = 3
MATE_CP = 10000


def points(board: chess.Board, colour: bool) -> int:
    return sum(
        POINTS[piece.piece_type] * (1 if piece.color == colour else -1)
        for piece in board.piece_map().values()
    )


def score_for(line: dict, colour: bool) -> int:
    """An engine line's score in centipawns from `colour`'s side, mate as +/-MATE_CP."""
    mate = line.get("mate_in")
    white = (MATE_CP if mate > 0 else -MATE_CP) if mate is not None else line["score_cp"]
    return white if colour == chess.WHITE else -white


def mates_within(line: dict, colour: bool, moves: int) -> bool:
    mate = line.get("mate_in")
    if mate is None:
        return False
    return 0 < (mate if colour == chess.WHITE else -mate) <= moves


def points_kept(
    board: chess.Board, pv: list[str], colour: bool, baseline: int, plies: int
) -> int:
    """Points `colour` is up after about `plies` moves of a line, against `baseline`.

    Counting at a fixed move can land in the middle of a trade, with one side's
    capture played and the recapture still to come. So a trade that is under way is
    played out first, but one that only starts later is not. If the line ends before
    things settle, the lower of the last two counts is used, so a gain about to be
    taken back is not counted.
    """
    line = board.copy(stack=False)
    gained = []
    trading = False
    for uci in pv:
        move = chess.Move.from_uci(uci)
        capture = line.is_capture(move)
        if len(gained) >= plies and not (trading and capture):
            return gained[-1]
        trading = capture
        line.push(move)
        gained.append(points(line, colour) - baseline)
    return min(gained[-2:]) if gained else 0


def skip_turn(fen: str) -> chess.Board | None:
    """The position if the side to move passed. None when it is in check."""
    board = chess.Board(fen)
    if board.is_check():
        return None
    board.push(chess.Move.null())
    # Rebuilt without history: a null move cannot be sent to the engine.
    return chess.Board(board.fen())


def judge_threats(fen: str, now: dict, lines: list[dict]) -> list[dict]:
    """What the opponent threatens in `fen`, where the player is about to move.

    `now` is the engine's line for `fen`. `lines` are its top lines after the
    player skips the turn.

    A worse score alone is not a threat. If the player could win a free queen,
    skipping the turn loses that chance, and nothing was threatened at all. So the
    opponent's line also has to mate, or win material and still have it at the end.
    """
    skipped = skip_turn(fen)
    if skipped is None:
        return []
    them = skipped.turn
    me = not them
    baseline = points(skipped, them)
    score_now = score_for(now, me)

    threats = []
    biggest = None
    for line in lines:
        pv = line["pv"][:THREAT_PLIES]
        drop = score_now - score_for(line, me)
        biggest = drop if biggest is None else biggest
        mate = mates_within(line, them, THREAT_MATE_IN)
        kept = points_kept(skipped, line["pv"], them, baseline, THREAT_PLIES)
        if drop < THREAT_MIN_DROP_CP or drop < biggest / 2 or not (mate or kept >= 1):
            continue

        first = chess.Move.from_uci(pv[0])
        squares = {first.from_square, first.to_square}
        walk = skipped.copy(stack=False)
        for uci in pv:
            move = chess.Move.from_uci(uci)
            if walk.turn == them and walk.is_capture(move):
                squares.add(move.to_square)
            walk.push(move)
        threats.append(
            {
                "uci": pv[0],
                "san": skipped.san(first),
                "squares": sorted(chess.square_name(square) for square in squares),
                "points": kept,
                "mate": mate,
                "drop_cp": drop,
            }
        )
    return threats


async def find_threats(
    fen: str, depth: int | None = None, now: dict | None = None
) -> list[dict] | None:
    """Runs the threat rule on a position. None when it cannot be asked there.

    `now` is the engine's line for `fen`, when the caller already has it.
    """
    skipped = skip_turn(fen)
    if skipped is None or skipped.is_game_over():
        return None
    if now is None:
        found, lines = await asyncio.gather(
            stockfish_engine.analyse_lines(fen, depth),
            stockfish_engine.analyse_lines(skipped.fen(), depth, count=3),
        )
        now = found[0] if found else None
    else:
        lines = await stockfish_engine.analyse_lines(skipped.fen(), depth, count=3)
    return judge_threats(fen, now, lines) if now else None


async def grade_threat_tap(
    fen: str, square: str | None, threats: list[dict], depth: int | None = None
) -> str:
    """Grades "What is your opponent threatening?": right, wrong, missed or attacked.

    `square` is None for "nothing serious". "attacked" means the piece can be taken
    but the player gets it back, which is neither right nor wrong.

    The rule lists only squares from the engine's own top lines, and that list has
    gaps: a second piece that is just as lost may not be on it. So captures from or
    onto the tapped square are looked at one by one before the answer is refused.
    """
    if square is None:
        return "missed" if threats else "right"
    if any(square in threat["squares"] for threat in threats):
        return "right"

    skipped = skip_turn(fen)
    if skipped is None:
        return "wrong"
    tapped = chess.parse_square(square)
    captures = [
        move.uci()
        for move in skipped.legal_moves
        if skipped.is_capture(move) and tapped in (move.from_square, move.to_square)
    ]
    if not captures:
        return "wrong"
    # With no threat on the board, a worse score only means the turn was worth
    # something, so it cannot turn an attacked piece into a lost one.
    if threats:
        now, *tried = await asyncio.gather(
            stockfish_engine.analyse_lines(fen, depth),
            *(
                stockfish_engine.analyse_lines(skipped.fen(), depth, only_move=uci)
                for uci in captures
            ),
        )
        me = not skipped.turn
        needed = max(THREAT_MIN_DROP_CP, max(threat["drop_cp"] for threat in threats) / 2)
        for lines in tried:
            if lines and score_for(now[0], me) - score_for(lines[0], me) >= needed:
                return "right"
    return "attacked"
