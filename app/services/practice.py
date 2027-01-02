"""Rounds of questions, grading, and what a player's answers add up to.

Questions come from three places: the player's own games, questions they got wrong some
days ago, and games behind Lichess puzzles. The last one means there is always something
to practise, with or without new games. A puzzle always has a trick in it, so the same
Lichess games also supply positions where nothing was wrong.

The page is never told where a question came from, or what kind it is, until it has been
answered. Either would give the answer away.
"""

import asyncio
import hashlib
import json
import logging
import random
import time
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import chess

from app.clients.lichess import lichess_client
from app.clients.lichess_tablebase import lichess_tablebase_client
from app.config import settings
from app.db import get_db
from app.services import evaluation, explorer, feedback, phase_questions, puzzles, questions, wording
from app.services.classify import win_probability
from app.services.fen import normalize_fen
from app.services.probes import RULE_VERSION, find_threats, grade_threat_tap

logger = logging.getLogger(__name__)

ROUND_SIZE = 5
# Newest first. Enough variety without reading a whole library on every round.
GAMES_READ = 40
ENDINGS_PER_GAME = 2
# Positions one slot may try before it gives up and something else fills it.
TRIES = 8
# After this long a round is filled up with questions that are already checked, and sent.
ROUND_SECONDS = 15.0
# With nothing at all to show by then, it waits this long and no longer.
LONGEST_WAIT = 45.0
STARTERS = Path(__file__).with_name("starter_questions.json")
# How far a reused Lichess puzzle may be from the rating it should be at.
RATING_SPREAD = 300

# A question answered wrong comes back after each of these, and then it is done. Spacing
# helps and the exact pattern hardly matters (Karpicke 2011), so the days are a guess.
RETURN_AFTER_DAYS = (2, 7, 21)
MAX_RETURNING = 2

FOCUSES = ("mixed", "opening", "middlegame", "endgame")
# Hurts and calm are both "What does your opponent play now?". Apart from the opening and
# endgame slots, about half of each round should have nothing wrong in it.
_SLOTS = {
    "mixed": ("hurts", "calm", "opening", "endgame", "extra"),
    "opening": ("opening", "opening", "opening", "hurts", "calm"),
    "middlegame": ("hurts", "hurts", "calm", "calm", "threat"),
    "endgame": ("endgame", "endgame", "hurts", "calm", "calm"),
}

RIGHT = {"right", "also_strong"}
WRONG = {"wrong", "missed", "false_alarm"}

# Few enough at a time that a round cannot hold up an analysis someone is waiting for.
_building = asyncio.Semaphore(4)


def counted(result: str | None) -> bool | None:
    """Whether an answer counts as right, as wrong, or (None) as neither."""
    if result in RIGHT:
        return True
    return False if result in WRONG else None


def question_id(*parts) -> str:
    """Stable, so a question is only ever built once, and hashed, so it gives nothing away."""
    key = ":".join(str(part) for part in (RULE_VERSION, *parts))
    return hashlib.sha256(key.encode()).hexdigest()[:20]


# --------------------------------------------------------------------------- #
# Storage
# --------------------------------------------------------------------------- #


@lru_cache
def starters() -> dict[str, dict]:
    """Questions from Lichess games, checked ahead of time by scripts/build_starters.py.

    With these a round can start at once, even with nothing stored and a slow engine.
    """
    found = json.loads(STARTERS.read_text("utf-8")) if STARTERS.exists() else []
    return {q["id"]: q for q in found if q["rule_version"] == RULE_VERSION}


async def load(question_id_: str) -> dict | None:
    """A question worth asking, or None."""
    found = await _load_many([question_id_])
    question = found.get(question_id_)
    return question if question and "skip" not in question else None


async def _load_many(ids: list[str]) -> dict[str, dict]:
    if not ids:
        return {}
    marks = ",".join("?" * len(ids))
    async with get_db().execute(
        f"SELECT question_id, data_json FROM questions WHERE question_id IN ({marks})", tuple(ids)
    ) as cursor:
        rows = await cursor.fetchall()
    stored = {row[0]: json.loads(row[1]) | {"id": row[0]} for row in rows}
    return {id_: starters()[id_] for id_ in ids if id_ in starters()} | stored


async def _save(id_: str, type_: str, question: dict, game_id: str | None, ply: int | None) -> dict:
    db = get_db()
    await db.execute(
        "INSERT OR REPLACE INTO questions "
        "(question_id, rule_version, type, kind, theme, phase, game_id, ply, data_json) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            id_,
            RULE_VERSION,
            type_,
            question.get("kind", "skip"),
            question.get("theme"),
            question.get("phase"),
            game_id,
            ply,
            json.dumps(question),
        ),
    )
    await db.commit()
    return question | {"id": id_}


async def _answers(player: str) -> list[dict]:
    fields = ("question_id", "step", "answer", "result", "created_at")
    async with get_db().execute(
        f"SELECT {', '.join(fields)} FROM answers WHERE player = ? ORDER BY answer_id", (player,)
    ) as cursor:
        return [dict(zip(fields, row)) for row in await cursor.fetchall()]


async def record(
    player: str | None, id_: str, step: str, answer: str | None, result: str | None, ms: int | None
) -> None:
    if player is None:
        return
    db = get_db()
    await db.execute(
        "INSERT INTO answers (question_id, player, step, answer, result, ms_taken) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (id_, player, step, answer, result, ms),
    )
    await db.commit()


async def flag(player: str | None, id_: str, answer: str | None, reason: str | None) -> None:
    db = get_db()
    await db.execute(
        "INSERT INTO flags (question_id, player, answer, reason) VALUES (?, ?, ?, ?)",
        (id_, player, answer, reason),
    )
    await db.commit()


async def _flagged(player: str) -> set[str]:
    async with get_db().execute(
        "SELECT question_id FROM flags WHERE player = ?", (player,)
    ) as cursor:
        return {row[0] for row in await cursor.fetchall()}


# --------------------------------------------------------------------------- #
# Building questions
# --------------------------------------------------------------------------- #


async def _stored_line(fen: str) -> dict:
    """The engine's line for a position, from the game's analysis when it is there."""
    found, _ = await evaluation.get_or_analyze(fen, settings.stockfish_default_depth)
    return {
        "pv": found["principal_variation"],
        "score_cp": found["score_cp"],
        "mate_in": found["mate_in"],
    }


async def _build_reply(spot: dict) -> dict:
    now = reply = None
    if spot.get("game_id"):
        board = chess.Board(spot["fen"])
        board.push_uci(spot["uci"])
        now = await _stored_line(spot["fen"])
        if not board.is_game_over():
            reply = await _stored_line(normalize_fen(board.fen()))
    question = await questions.question_for_move(
        spot["fen"], spot["uci"], spot["move_number"], now=now, reply=reply
    )
    if "skip" not in question:
        question["theme"] = _theme(question)
    return question


def _theme(question: dict) -> str | None:
    if question["hurts"]:
        return wording.theme_of(question["fen"], question["best_reply"]["uci"])
    if question["threats"]:
        return _threat_theme(question["fen_before"], question["threats"][0])
    return None


def _threat_theme(fen: str, threat: dict) -> str:
    board = chess.Board(fen)
    board.push(chess.Move.null())
    return wording.theme_of(board.fen(), threat["uci"])


async def _build_threat(spot: dict) -> dict:
    """"What is your opponent threatening?", asked before the player's move."""
    board = chess.Board(spot["fen"])
    now = await _stored_line(spot["fen"])
    white = 100 * win_probability(now["score_cp"], now["mate_in"])
    if not questions.MIN_CHANCE <= white <= questions.MAX_CHANCE:
        return {"skip": "decided"}
    threats = await find_threats(spot["fen"], now=now)
    if threats is None:
        return {"skip": "in_check"}
    passed = board.copy(stack=False)
    passed.push(chess.Move.null())
    if not threats and not any(passed.is_capture(move) for move in passed.legal_moves):
        return {"skip": "nothing_to_weigh"}
    return {
        "rule_version": RULE_VERSION,
        "type": "threat",
        "kind": "threatened" if threats else "quiet",
        "phase": questions.phase(board, spot["move_number"]),
        "theme": _threat_theme(spot["fen"], threats[0]) if threats else None,
        "fen": board.fen(),
        "hurts": bool(threats),
        "threats": threats,
    }


async def _build_opening(spot: dict) -> dict:
    now = await _stored_line(spot["fen"])
    question = phase_questions.build_opening(
        spot["fen"], spot["uci"], now, spot["move_number"]
    )
    if "skip" in question:
        return question
    try:
        stats = await explorer.get_lichess_stats(
            spot["fen"], spot.get("rating") or 1500, ["blitz", "rapid"]
        )
    except Exception as exc:
        # Nice to have. Without it the question still stands on the engine alone.
        logger.info("No opening statistics: %s", type(exc).__name__)
        stats = None
    question["popular"] = phase_questions.popular_moves(stats, chess.Board(spot["fen"]).turn)
    question["times_reached"] = spot.get("times", 1)
    return question


async def _build_endgame(spot: dict) -> dict:
    if not phase_questions.worth_asking_endgame(spot["fen"]):
        return {"skip": "not_a_question"}
    try:
        table = await lichess_tablebase_client.lookup(spot["fen"])
    except Exception as exc:
        logger.warning("Tablebase lookup failed: %s", type(exc).__name__)
        return {"skip": "unavailable"}
    return phase_questions.build_endgame(spot["fen"], table, spot["uci"])


_BUILDERS = {
    "reply": _build_reply,
    "threat": _build_threat,
    "opening": _build_opening,
    "endgame": _build_endgame,
}


async def build(type_: str, spot: dict) -> dict | None:
    """The question of this type at a spot, built once and then read back. None to skip it."""
    id_ = question_id(type_, spot["source"], spot["ply"])
    found = (await _load_many([id_])).get(id_)
    if found is None:
        async with _building:
            question = await _BUILDERS[type_](spot)
        if "skip" not in question:
            question["source"] = {
                key: spot.get(key) for key in ("game_id", "ply", "label", "url", "rating")
            }
        elif question["skip"] == "unavailable":
            return None
        found = await _save(id_, type_, question, spot.get("game_id"), spot["ply"])
    return None if "skip" in found else found


async def threatened(spot: dict) -> bool | None:
    """Whether something was threatened at a spot. None when that cannot be said there.

    Unlike `build`, this counts positions with nothing to ask about. Leaving them out
    would make threats look more common than they are.
    """
    question = await build("threat", spot)
    if question is None:
        id_ = question_id("threat", spot["source"], spot["ply"])
        question = (await _load_many([id_])).get(id_) or {}
        return False if question.get("skip") == "nothing_to_weigh" else None
    return question["hurts"]


# --------------------------------------------------------------------------- #
# Where positions come from
# --------------------------------------------------------------------------- #

_SPOTS_QUERY = """
SELECT p.game_id, p.ply, p.fen_before, p.move_uci,
       b.score_cp, b.mate_in, a.score_cp, a.mate_in
FROM game_plies p
JOIN games g ON g.game_id = p.game_id AND p.mover = g.user_color
JOIN evaluations b ON b.fen = p.fen_before AND b.depth = ?
LEFT JOIN evaluations a ON a.fen = p.fen_after AND a.depth = ?
WHERE p.game_id IN ({marks})
"""


async def _own_spots(games: list[dict]) -> dict[str, list[dict]]:
    """Positions from the player's games, sorted into what each could be asked as."""
    games = [game for game in games if game.get("analyzed")][:GAMES_READ]
    pools: dict[str, list[dict]] = {name: [] for name in ("hurts", "calm", "opening", "endgame")}
    if not games:
        return pools
    by_id = {game["game_id"]: game for game in games}
    depth = settings.stockfish_default_depth
    async with get_db().execute(
        _SPOTS_QUERY.format(marks=",".join("?" * len(by_id))), (depth, depth, *by_id)
    ) as cursor:
        rows = await cursor.fetchall()

    times: dict[str, int] = {}
    for _, ply, fen, *_ in rows:
        if ply <= 2 * phase_questions.OPENING_TO_MOVE:
            times[fen] = times.get(fen, 0) + 1

    openings: dict[str, dict] = {}
    endings: dict[str, list[dict]] = {}
    for game_id, ply, fen, uci, cp, mate, cp_after, mate_after in rows:
        game = by_id[game_id]
        before = win_probability(cp, mate)
        after = win_probability(cp_after, mate_after)
        if before is None:
            continue
        sign = 1 if game["user_color"] == "white" else -1
        mine = 100 * before if sign == 1 else 100 - 100 * before
        number = (ply + 1) // 2
        spot = own_spot(
            game, {"ply": ply, "fen_before": fen, "played_uci": uci, "move_number": number}
        )
        if phase_questions.worth_asking_endgame(fen):
            endings.setdefault(game_id, []).append(spot)
        if after is None or not questions.MIN_CHANCE <= mine <= questions.MAX_CHANCE:
            continue
        cost = 100 * (before - after) * sign
        if cost >= questions.MISTAKE_WIN_PCT - 1:
            pools["hurts"].append(spot)
        elif abs(cost) < 4 and number >= 5:
            pools["calm"].append(spot)
        if phase_questions.OPENING_FROM_MOVE <= number <= phase_questions.OPENING_TO_MOVE and (
            cost >= questions.INACCURACY_WIN_PCT or times[fen] > 1
        ):
            # The same position is one question however often it was reached.
            openings.setdefault(fen, spot | {"times": times[fen]})
    pools["opening"] = list(openings.values())
    for game_id, spots in endings.items():
        # One ending can last fifty moves and stay the same question. Always the same two,
        # so that later rounds don't keep asking about it.
        pools["endgame"] += random.Random(game_id).sample(spots, min(ENDINGS_PER_GAME, len(spots)))
    for pool in pools.values():
        random.shuffle(pool)
    return pools


def own_spot(game: dict, move: dict) -> dict:
    """A move from a stored game, as a place a question can be built."""
    return {
        "source": game["game_id"],
        "game_id": game["game_id"],
        "ply": move["ply"],
        "fen": move["fen_before"],
        "uci": move["played_uci"],
        "move_number": move["move_number"],
        "rating": game.get("user_rating"),
        "url": game.get("url"),
        "label": _game_label(game),
    }


def _game_label(game: dict) -> str:
    when = (game.get("played_at") or "")[:10]
    return f"Your game against {game.get('opponent') or 'an opponent'}" + (f", {when}" if when else "")


# Puzzles waiting to be used, shared by everyone, so that Lichess is asked rarely.
_raw_puzzles: dict[tuple[str, str], list[dict]] = {}
_fetching = asyncio.Lock()


async def _next_puzzle(focus: str, rating: int | None) -> dict | None:
    theme = "mix" if focus == "mixed" else focus
    key = (theme, puzzles._difficulty(rating))
    waiting = _raw_puzzles.setdefault(key, [])
    # One at a time, or every slot of a round would fetch its own batch.
    async with _fetching:
        if not waiting:
            try:
                waiting.extend(await lichess_client.get_puzzles(theme, puzzles.BATCH, key[1]))
            except Exception as exc:
                logger.warning("No puzzles from Lichess: %s", type(exc).__name__)
                return None
            random.shuffle(waiting)
        return waiting.pop() if waiting else None


def puzzle_spots(raw: dict, focus: str = "mixed") -> dict[str, list[dict]]:
    """Positions from the game a puzzle came from, for the side that made the mistake.

    The puzzle starts after their mistake, so the last move played is the one that hurts.
    Moves before it are mostly fine, which is where the calm ones come from.
    """
    board = chess.Board()
    spots = []
    for san in raw["game"]["pgn"].split():
        fen = board.fen()
        move = board.push_san(san)
        spots.append((len(board.move_stack), fen, move.uci()))
    if not spots:
        return {"hurts": [], "calm": [], "endgame": []}
    puzzle = raw["puzzle"]["id"]
    last = spots[-1][0]

    def spot(ply: int, fen: str, uci: str) -> dict:
        return {
            "source": f"lichess:{puzzle}",
            "ply": ply,
            "fen": fen,
            "uci": uci,
            "move_number": (ply + 1) // 2,
            "label": "A real game on Lichess",
            "url": f"https://lichess.org/training/{puzzle}",
            "rating": raw["puzzle"].get("rating"),
        }

    mine = [spot(*s) for s in spots if s[0] % 2 == last % 2]
    calm = [s for s in mine[:-1] if s["move_number"] >= questions.QUIET_FROM_MOVE]
    random.shuffle(calm)
    if focus != "mixed":
        # Any other would be thrown away after the engine had already worked on it.
        calm = [s for s in calm if questions.phase(chess.Board(s["fen"]), s["move_number"]) == focus]
    endgame = [s for s in mine if phase_questions.worth_asking_endgame(s["fen"])]
    random.shuffle(endgame)
    return {"hurts": mine[-1:], "calm": calm[:3], "endgame": endgame[:2]}


async def _checked_earlier(slot: str, focus: str, rating: int | None) -> list[dict]:
    """Questions from Lichess already built for somebody, which need no engine at all."""
    kinds = {
        "hurts": ("allowed", "ignored"),
        "calm": ("handled", "quiet"),
        "endgame": ("win", "draw", "loss"),
    }[slot]
    where = "game_id IS NULL AND rule_version = ? AND kind IN (?, ?, ?) AND type = ?"
    type_ = "endgame" if slot == "endgame" else "reply"
    args = (RULE_VERSION, kinds[0], kinds[1], kinds[-1], type_)
    if focus != "mixed":
        where, args = f"{where} AND phase = ?", (*args, focus)
    async with get_db().execute(
        f"SELECT question_id, data_json FROM questions WHERE {where} ORDER BY random() LIMIT 30", args
    ) as cursor:
        found = [json.loads(row[1]) | {"id": row[0]} for row in await cursor.fetchall()]
    known = {q["id"] for q in found}
    found += [
        q for q in starters().values()
        if q["id"] not in known and q["type"] == type_ and q["kind"] in kinds
        and focus in ("mixed", q["phase"])
    ]
    random.shuffle(found)
    aim = rating + puzzles.STRETCH if rating else None
    return [
        q for q in found
        if aim is None or abs((q["source"].get("rating") or aim) - aim) <= RATING_SPREAD
    ]


# --------------------------------------------------------------------------- #
# Rounds
# --------------------------------------------------------------------------- #


def _due(answers: list[dict], now: datetime) -> list[str]:
    """Questions answered wrong that are ready to be tried again, longest waiting first."""
    history: dict[str, list[dict]] = {}
    for row in answers:
        if row["step"] == "see" and counted(row["result"]) is not None:
            history.setdefault(row["question_id"], []).append(row)
    ready = []
    for id_, rows in history.items():
        since_miss = 0
        for row in reversed(rows):
            if not counted(row["result"]):
                break
            since_miss += 1
        if since_miss == len(rows) or since_miss >= len(RETURN_AFTER_DAYS):
            continue
        last = datetime.fromisoformat(rows[-1]["created_at"]).replace(tzinfo=timezone.utc)
        if now - last >= timedelta(days=RETURN_AFTER_DAYS[since_miss]):
            ready.append((last, id_))
    return [id_ for _, id_ in sorted(ready)]


def _fits(question: dict, slot: str, focus: str) -> bool:
    """Whether what was built is what the slot needed."""
    if focus != "mixed" and question["phase"] != focus:
        return False
    if slot in ("hurts", "calm"):
        return question["hurts"] == (slot == "hurts")
    return True


class _Round:
    """The state one round shares between the slots that are being filled."""

    def __init__(self, focus: str, rating: int | None, pools: dict, seen: set[str]) -> None:
        self.focus = focus
        self.rating = rating
        self.pools = pools
        self.seen = seen
        self.games: set[str] = set()

    def _take(self, pool: str) -> dict | None:
        """The next position, from a game this round has not used while there is one."""
        spots = self.pools.get(pool) or []
        fresh = next((s for s in spots if s["source"] not in self.games), None)
        if fresh is None:
            return None
        spots.remove(fresh)
        return fresh

    async def _try(
        self, type_: str, slot: str, spot: dict, threatened: bool | None = None
    ) -> dict | None:
        if question_id(type_, spot["source"], spot["ply"]) in self.seen:
            return None
        question = await build(type_, spot)
        if question is None or not _fits(question, slot, self.focus):
            return None
        if slot == "threat" and question["hurts"] != threatened:
            return None
        # Another slot may have got there first while this one was being checked.
        if question["id"] in self.seen or self.games & {spot["source"], spot.get("url")}:
            return None
        self.seen.add(question["id"])
        self.games |= {spot["source"], spot.get("url")} - {None}
        return question

    async def fill(self, slot: str) -> dict | None:
        if slot == "extra":
            # A turn for the less common question, or one more of the main one.
            slot = random.choice(("threat", "calm", "puzzle"))
        if slot == "puzzle":
            return await self.from_lichess("hurts")
        pool = "calm" if slot == "threat" else slot
        # Good moves are made with and without a threat on the board. Ask about both.
        threatened = random.random() < 0.5
        type_ = {"hurts": "reply", "calm": "reply"}.get(slot, slot)
        for _ in range(TRIES):
            spot = self._take(pool)
            if spot is None:
                break
            question = await self._try(type_, slot, spot, threatened)
            if question:
                return question
        # Nothing of this sort in their games, so the nearest thing from Lichess.
        if slot == "opening":
            slot = random.choice(("hurts", "calm"))
        if slot == "threat":
            slot = "calm"
        if slot == "endgame" and self.focus == "mixed":
            slot = "calm"
        return await self.from_lichess(slot)

    async def checked(self, slot: str, rating: int | None) -> dict | None:
        """One that needs no engine, because it was checked before."""
        for question in await _checked_earlier(slot, self.focus, rating):
            if question["id"] not in self.seen and question["source"]["url"] not in self.games:
                self.seen.add(question["id"])
                self.games.add(question["source"]["url"])
                return question
        return None

    async def from_lichess(self, slot: str) -> dict | None:
        if question := await self.checked(slot, self.rating):
            return question
        for _ in range(TRIES):
            raw = await _next_puzzle(self.focus, self.rating)
            if raw is None:
                return None
            try:
                spots = puzzle_spots(raw, self.focus)[slot]
            except ValueError:
                continue
            for spot in spots:
                question = await self._try("endgame" if slot == "endgame" else "reply", slot, spot)
                if question:
                    return question
        return None


async def round_of(
    job_id: str | None, player: str | None, focus: str = "mixed", seen: list[str] | None = None
) -> list[dict]:
    """Up to five questions, mixed so that nothing about their order gives an answer away."""
    games = await feedback.list_games(job_id) if job_id else []
    skip = set(seen or ())
    returning: list[dict] = []
    if player:
        answers = await _answers(player)
        skip |= await _flagged(player)
        due = [id_ for id_ in _due(answers, datetime.now(timezone.utc)) if id_ not in skip]
        skip |= {row["question_id"] for row in answers}
        stored = await _load_many(due[:20])
        returning = [
            stored[id_] for id_ in due[:20]
            if id_ in stored and stored[id_]["rule_version"] == RULE_VERSION
            and (focus == "mixed" or stored[id_]["phase"] == focus)
        ][:MAX_RETURNING]

    plan = _Round(
        focus,
        next((game["user_rating"] for game in games if game.get("user_rating")), None),
        await _own_spots(games),
        skip,
    )
    slots = list(_SLOTS[focus])
    for question in returning:
        # A returning question takes the place of a new one of its own sort.
        sort = question["type"] if question["type"] in ("opening", "endgame") else (
            "hurts" if question["hurts"] else "calm"
        )
        slots.remove(sort if sort in slots else slots[-1])

    tasks = [asyncio.create_task(plan.fill(slot)) for slot in slots]
    started = time.monotonic()
    ready = list(returning)
    pending = set(tasks)
    while pending:
        left = ROUND_SECONDS - (time.monotonic() - started)
        if left <= 0:
            # Better one that is further from their level than a shorter round.
            for slot in ("calm", "hurts") * ROUND_SIZE:
                if len(ready) >= ROUND_SIZE:
                    break
                if question := await plan.checked(slot, None):
                    ready.append(question)
            if ready:
                break
            left += LONGEST_WAIT - ROUND_SECONDS
            if left <= 0:
                break
        done, pending = await asyncio.wait(
            pending, timeout=left, return_when=asyncio.FIRST_COMPLETED
        )
        for task in done:
            if task.exception():
                for other in pending:
                    other.cancel()
                raise task.exception()
            if task.result():
                ready.append(task.result())
    for task in pending:
        task.cancel()
    random.shuffle(ready)
    return ready[:ROUND_SIZE]


def _legal(board: chess.Board) -> list[str]:
    """Moves as two squares. Promotions are always to a queen, as on the rest of the site."""
    return sorted({move.uci()[:4] for move in board.legal_moves})


def public(question: dict) -> dict:
    """What the page may know before the answer."""
    board = chess.Board(question["fen"])
    shown = {
        "legal": _legal(board),
        "id": question["id"],
        "type": question["type"],
        "phase": question["phase"],
        "fen": question["fen"],
        "check": board.is_check(),
    }
    if question["type"] == "reply":
        # The player has just moved, so it is the other side's turn.
        return shown | {
            "you": "black" if board.turn == chess.WHITE else "white",
            "played_uci": question["played_uci"],
            "played_san": question["played_san"],
            "fen_before": question["fen_before"],
            "legal_before": _legal(chess.Board(question["fen_before"])),
        }
    return shown | {"you": "white" if board.turn == chess.WHITE else "black"}


# --------------------------------------------------------------------------- #
# Answers
# --------------------------------------------------------------------------- #


def _arrow(uci: str | None, tone: str) -> list[dict]:
    return [{"uci": uci, "tone": tone}] if uci else []


def _reveal(question: dict, result: str, text: str, **extra) -> dict:
    return {
        "result": result,
        "counted": counted(result),
        "title": wording.TITLES[result],
        "text": text,
        "cue": wording.cue_for(question, result),
        "source": question["source"] | {"own": bool(question["source"]["game_id"])},
        "next": None,
        "arrows": [],
    } | extra


def _full_move(board: chess.Board, answer: str | None) -> str | None:
    """Adds the queen a pawn becomes when the page only sent two squares."""
    if answer and len(answer) == 4:
        try:
            move = chess.Move.from_uci(answer)
        except ValueError:
            return answer
        if move not in board.legal_moves:
            move.promotion = chess.QUEEN
            if move in board.legal_moves:
                return move.uci()
    return answer


async def answer(
    question: dict,
    step: str,
    given: str | None,
    *,
    see: str | None = None,
) -> dict:
    """Grades one step of a question. Raises ValueError for an answer that cannot be graded."""
    steps = {
        ("reply", "see"): _see_reply,
        ("threat", "see"): _see_threat,
        ("opening", "see"): _see_opening,
        ("endgame", "see"): _see_endgame,
        ("reply", "choose"): _choose_reply,
        ("endgame", "choose"): _choose_endgame,
    }
    grade = steps.get((question["type"], step))
    if grade is None:
        raise ValueError("That question has no such step.")
    return await (grade(question, given, see) if step == "choose" else grade(question, given))


async def _see_reply(question: dict, given: str | None) -> dict:
    given = _full_move(chess.Board(question["fen"]), given)
    graded = await questions.grade_answer(question, given)
    result, reply = graded["result"], graded["reply"]
    best = question["best_reply"]
    arrows = _arrow(best["uci"], "threat" if question["hurts"] else "calm")
    if reply and reply["uci"] != best["uci"]:
        arrows += _arrow(reply["uci"], "yours")
    return _reveal(
        question,
        result,
        wording.see_text(question, result, reply),
        arrows=arrows,
        line=question["line_san"],
        next="choose" if question["hurts"] else None,
        hurts=question["hurts"],
        guess=_guess(question, result, None),
    )


async def _see_threat(question: dict, given: str | None) -> dict:
    if given is not None and given not in chess.SQUARE_NAMES:
        raise ValueError("Tap a square on the board.")
    result = await grade_threat_tap(question["fen"], given, question["threats"])
    threats = question["threats"]
    if not threats and result == "wrong":
        result = "false_alarm"
    return _reveal(
        question,
        result,
        wording.threat_text(question, result),
        arrows=_arrow(threats[0]["uci"], "threat") if threats else [],
        hurts=bool(threats),
        guess=_guess(question, result, None),
    )


async def _see_opening(question: dict, given: str | None) -> dict:
    board = chess.Board(question["fen"])
    given = _full_move(board, given)
    if given is None:
        raise ValueError("Play a move on the board.")
    tried = await phase_questions.try_move(question["fen"], given, question["before"])
    result = phase_questions.grade_opening(question, tried)
    arrows = _arrow(question["better_uci"], "good")
    if not tried["best"]:
        arrows += _arrow(given, "yours")
    return _reveal(
        question,
        result,
        wording.opening_text(question, result, tried),
        arrows=arrows,
        popular=sorted(question["popular"], key=lambda m: -m["games"])[:3],
        times_reached=question.get("times_reached", 1),
    )


async def _see_endgame(question: dict, given: str | None) -> dict:
    if given not in wording.RESULT_WORDS:
        raise ValueError("Answer win, draw or loss.")
    result = "right" if given == question["kind"] else "wrong"
    return _reveal(
        question,
        result,
        wording.endgame_text(question, given),
        next="choose" if question["has_choice"] else None,
        truth=question["kind"],
    )


def _guess(question: dict, see: str | None, choose: str | None) -> dict | None:
    key = wording.guess_from(see, choose, bool(question["source"]["game_id"]))
    if key is None or not question.get("hurts"):
        return None
    name, text = wording.GUESSES[key]
    return {"key": key, "name": name, "text": text}


async def _choose_reply(question: dict, given: str | None, see: str | None) -> dict:
    fen, now = question["fen_before"], question["before"]
    if given is None:
        return _reveal(
            question, "shown", f"{question['better_san']} was the move.",
            arrows=_arrow(question["better_uci"], "good"), fen=fen,
            cue=wording.cue_for(question, see or "missed"), guess=_guess(question, see, None),
        )
    given = _full_move(chess.Board(fen), given)
    tried = await phase_questions.try_move(fen, given, now)
    guess = _guess(question, see, tried["result"])
    text = wording.tried_text(tried)
    if given == question["played_uci"]:
        text += " That's the move from the game."
    if not tried["best"]:
        text += f" The computer's choice is {question['better_san']}."
    return _reveal(
        question,
        tried["result"],
        text,
        arrows=_arrow(question["better_uci"], "good")
        + ([] if tried["best"] else _arrow(given, "yours")),
        fen=fen,
        guess=guess,
        cue=wording.cue_for(question, see or "missed", guess["key"] if guess else None),
    )


async def _choose_endgame(question: dict, given: str | None, see: str | None) -> dict:
    board = chess.Board(question["fen"])
    after = question["after"]
    keeps = [uci for uci, result in after.items() if result == question["kind"]]
    sans = [board.san(chess.Move.from_uci(uci)) for uci in keeps]
    arrows = _arrow(keeps[0], "good") if keeps else []
    if given is None:
        return _reveal(
            question, "shown", f"{sans[0]} keeps it." if sans else "", arrows=arrows
        )
    given = _full_move(board, given)
    if given not in after:
        raise ValueError("That move is not legal here.")
    result = "good" if given in keeps else "bad"
    san = board.san(chess.Move.from_uci(given))
    return _reveal(
        question,
        result,
        wording.keep_text(question, san, after[given], sans),
        arrows=_arrow(given, "good") if result == "good" else arrows + _arrow(given, "yours"),
    )


# --------------------------------------------------------------------------- #
# Progress
# --------------------------------------------------------------------------- #

# Under this many answers a pattern gets no verdict. Both numbers are guesses.
MIN_ANSWERS = 5
STEADY_SHARE = 0.8
RECENT = 10


def _area(key: str, name: str, results: list[bool]) -> dict:
    recent = results[-RECENT:]
    if len(results) < MIN_ANSWERS:
        step = "early"
    elif sum(recent) / len(recent) >= STEADY_SHARE:
        step = "steady"
    else:
        step = "learning"
    return {
        "key": key,
        "name": name,
        "right": sum(results),
        "total": len(results),
        "recent": recent,
        "step": step,
    }


def tally(answers: list[dict], found: dict[str, dict], real: list[dict]) -> dict:
    """Progress from raw answers alone, so it can always be worked out again.

    `found` holds the questions by id. `real` lists threats the player dealt with in
    their own games, each with a theme, a date and the game.
    """
    groups: dict[str, list[bool]] = {}
    themes: dict[str, list[bool]] = {}
    first: dict[str, str] = {}
    guesses = {key: 0 for key in wording.GUESSES} | {"false_alarm": 0}
    see: dict[str, str] = {}
    guessed: dict[str, str] = {}
    total = 0

    for row in answers:
        question = found.get(row["question_id"])
        if question is None or "skip" in question:
            continue
        id_, step, result = row["question_id"], row["step"], row["result"]
        if step == "see":
            total += 1
            see[id_] = result
            guessed.pop(id_, None)
            verdict = counted(result)
            if result == "false_alarm":
                guesses["false_alarm"] += 1
            guess = wording.guess_from(result, None, True) if question.get("hurts") else None
            if guess:
                guesses[guess] += 1
                guessed[id_] = guess
            if verdict is None:
                continue
            kind = question["type"]
            area = kind if kind in ("opening", "endgame") else "hurts" if question["hurts"] else "calm"
            groups.setdefault(area, []).append(verdict)
            theme = question.get("theme")
            if area == "hurts" and theme:
                themes.setdefault(theme, []).append(verdict)
                first.setdefault(theme, row["created_at"])
        elif step == "choose" and question["type"] == "reply" and id_ not in guessed:
            guess = wording.guess_from(
                see.get(id_), result, bool(question["source"]["game_id"])
            )
            if guess:
                guesses[guess] += 1
                guessed[id_] = guess

    areas = [
        _area(key, name, groups.get(key, []))
        for key, name in (
            ("hurts", "Spotting a reply that hurts"),
            ("calm", "Knowing when nothing is wrong"),
            ("opening", "Opening moves"),
            ("endgame", "Endgame results"),
        )
    ]
    patterns = []
    for theme, results in themes.items():
        area = _area(theme, wording.THEMES[theme], results)
        caught = next(
            (r for r in real if r["theme"] == theme and (r["played_at"] or "") > first[theme]), None
        )
        patterns.append(area | {"caught": caught})
    patterns.sort(key=lambda p: (p["right"] / p["total"], -p["total"]))
    return {"answered": total, "areas": areas, "patterns": patterns, "guesses": guesses}


async def progress(player: str, usernames: dict[str, str]) -> dict:
    answers = await _answers(player)
    found: dict[str, dict] = {}
    ids = sorted({row["question_id"] for row in answers})
    for at in range(0, len(ids), 200):
        found |= await _load_many(ids[at : at + 200])
    real = []
    for platform, username in usernames.items():
        async with get_db().execute(
            "SELECT q.theme, g.played_at, q.game_id, q.ply, g.opponent FROM questions q "
            "JOIN games g ON g.game_id = q.game_id "
            "WHERE q.kind = 'handled' AND q.rule_version = ? AND g.platform = ? "
            "AND g.username = ? COLLATE NOCASE ORDER BY g.played_at",
            (RULE_VERSION, platform, username),
        ) as cursor:
            real += [
                dict(zip(("theme", "played_at", "game_id", "ply", "opponent"), row))
                for row in await cursor.fetchall()
            ]
    return tally(answers, found, real)
