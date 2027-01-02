"""Rounds of questions, grading through the API, and progress from saved answers."""

import asyncio
import json
import sqlite3
import time
from datetime import datetime, timedelta, timezone

import chess
import pytest

from app.clients.lichess import lichess_client
from app.clients.lichess_tablebase import lichess_tablebase_client
from app.config import settings
from app.services import phase_questions, practice, wording
from app.services.stockfish import stockfish_engine
from tests.conftest import AFTER_E4, START_FEN

# After 1.e4 e5 2.Nf3 Nc6 3.Bc4 Nd4, where taking on e5 loses a piece to Qg5.
TRAP_BEFORE = "r1bqkbnr/pppp1ppp/8/4p3/2BnP3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
DRAWN = "8/8/8/4k3/8/4K3/4P3/8 w - - 0 1"


def line(*pv, cp=0, mate=None):
    return {"pv": list(pv), "score_cp": cp, "mate_in": mate}


def reply_question(**changes):
    after = chess.Board(TRAP_BEFORE)
    after.push_san("Nxe5")
    best = {
        "uci": "d8g5", "san": "Qg5", "cost": 25.0, "points": 3, "mate": False,
        "forcing": False, "hurts": True,
    }
    return {
        "rule_version": practice.RULE_VERSION, "type": "reply", "kind": "allowed",
        "hurts": True, "theme": "fork", "phase": "opening", "fen_before": TRAP_BEFORE,
        "fen": after.fen(), "played_uci": "f3e5", "played_san": "Nxe5", "best_reply": best,
        "line_san": "4...Qg5", "better_san": "Nxd4", "better_uci": "f3d4",
        "before": line("f3d4", "e5d4", cp=30), "replies": [best], "threats": [],
        "source": {"game_id": "g", "ply": 7, "label": "Your game", "url": None},
    } | changes


@pytest.fixture
def engine(monkeypatch):
    """Every position is level, except that one move per test can be made to cost a lot."""
    bad = {}

    async def lines(fen, depth=None, count=1, only_move=None):
        board = chess.Board(fen)
        uci = only_move or next(iter(board.legal_moves)).uci()
        return [line(uci, cp=bad.get(uci, 30))]

    monkeypatch.setattr(stockfish_engine, "analyse_lines", lines)
    return bad


@pytest.fixture
def ask(client):
    """Stores a question and answers it through the API."""

    def store(question, id_="q1"):
        db = sqlite3.connect(settings.db_path)
        db.execute(
            "INSERT OR REPLACE INTO questions (question_id, rule_version, type, kind, theme, "
            "phase, game_id, ply, data_json) VALUES (?, 1, ?, ?, ?, ?, ?, ?, ?)",
            (id_, question["type"], question["kind"], question.get("theme"), question["phase"],
             question["source"]["game_id"], 7, json.dumps(question)),
        )
        db.commit()
        db.close()

        def send(step, answer, **more):
            return client.post(
                f"/questions/{id_}/answer", json={"step": step, "answer": answer, **more}
            )

        return send

    return store


@pytest.fixture
def player(client):
    """Logs the test browser in as a new user."""
    db = sqlite3.connect(settings.db_path)
    from app.services.accounts import _hash

    db.execute("INSERT INTO users (user_id) VALUES ('u1')")
    db.execute(
        "INSERT INTO linked_accounts (platform, platform_id, username, user_id) "
        "VALUES ('chesscom', '1', 'tester', 'u1')"
    )
    db.execute("INSERT INTO sessions VALUES (?, 'u1', 9999999999)", (_hash("token"),))
    db.commit()
    db.close()
    from app.routers.auth import SESSION_COOKIE

    client.cookies.set(SESSION_COOKIE, "token")
    return "u1"


def rows(sql):
    db = sqlite3.connect(settings.db_path)
    found = db.execute(sql).fetchall()
    db.close()
    return found


# ---- grading through the API ------------------------------------------------ #


def test_a_whole_question_is_answered_without_a_claude_key(ask, engine):
    send = ask(reply_question())
    see = send("see", "d8g5").json()
    assert (see["result"], see["counted"], see["next"]) == ("right", True, "choose")
    assert see["text"].startswith("Qg5 attacks your knight and pawn at the same time.")
    assert see["arrows"] == [{"uci": "d8g5", "tone": "threat"}]
    assert see["saved"] is False

    good = send("choose", "f3d4", see="right").json()
    assert good["result"] == "good"
    assert good["guess"]["key"] == "habit"


def test_seeing_the_reply_but_choosing_badly_is_a_calculating_guess(ask, engine):
    engine["a2a3"] = -600
    bad = ask(reply_question())("choose", "a2a3", see="right").json()
    assert (bad["result"], bad["guess"]["key"]) == ("bad", "calculating")
    assert "Nxd4" in bad["text"]


def test_missing_it_is_a_seeing_guess_and_gives_one_cue(ask, engine):
    missed = ask(reply_question())("see", None).json()
    assert missed["result"] == "missed"
    assert missed["guess"]["key"] == "seeing"
    assert missed["cue"].startswith("If ")


def test_the_choice_can_be_skipped(ask, engine):
    shown = ask(reply_question())("choose", None, see="missed").json()
    assert shown["result"] == "shown" and shown["counted"] is None
    assert "Nxd4" in shown["text"]


@pytest.mark.parametrize("answer", ["e1e8", "nonsense"])
def test_an_illegal_answer_is_refused_and_not_saved(ask, engine, player, answer):
    assert ask(reply_question())("see", answer).status_code == 400
    assert rows("SELECT * FROM answers") == []


def test_answers_are_saved_for_players_and_not_for_guests(ask, engine, player, client):
    send = ask(reply_question())
    send("see", "d8g5", ms=1200)
    send("remember", "no")
    assert rows("SELECT player, step, answer, result, ms_taken FROM answers") == [
        ("u1", "see", "d8g5", "right", 1200),
        ("u1", "remember", "no", None, None),
    ]
    client.cookies.clear()
    assert send("see", "d8g5").json()["saved"] is False
    assert len(rows("SELECT * FROM answers")) == 2


def test_an_answer_can_be_reported_as_wrong(ask, client, engine):
    ask(reply_question())
    sent = client.post("/questions/q1/flag", json={"answer": "d8g5", "reason": "Bxf7+ first"})
    assert sent.status_code == 200
    assert rows("SELECT question_id, player, reason FROM flags") == [("q1", None, "Bxf7+ first")]
    assert client.post("/questions/none/flag", json={}).status_code == 404


def test_the_page_is_not_told_the_answer_or_where_it_came_from():
    shown = practice.public(reply_question() | {"id": "q1"})
    assert shown["you"] == "white"
    assert not {"kind", "hurts", "best_reply", "source", "theme", "better_san"} & set(shown)


# ---- the opening question ---------------------------------------------------- #


def opening(popular=()):
    return phase_questions.build_opening(
        TRAP_BEFORE, "f3e5", line("f3d4", "e5d4", cp=30), 4
    ) | {"popular": list(popular), "source": {"game_id": "g", "ply": 7, "label": "", "url": None}}


def test_an_opening_move_the_engine_accepts_is_right(ask, engine):
    good = ask(opening())("see", "e1g1").json()
    assert good["result"] == "right"
    assert "In the game you played Nxe5." in good["text"]


def test_a_gambit_that_scores_well_is_risky_rather_than_wrong(ask, engine):
    engine["c4f7"] = -200
    send = ask(opening([{"san": "Bxf7+", "games": 4000, "score": 54.0, "share": 9}]))
    risky = send("see", "c4f7").json()
    assert (risky["result"], risky["counted"]) == ("risky", None)
    assert "54%" in risky["text"]
    assert ask(opening())("see", "c4f7").json()["result"] == "wrong"


def test_popular_moves_score_from_the_movers_side():
    stats = {"moves": [{"san": "e5", "white": 20, "draws": 20, "black": 60}, {"san": "a5"}]}
    assert phase_questions.popular_moves(stats, chess.BLACK) == [
        {"san": "e5", "games": 100, "score": 70.0, "share": 100}
    ]
    assert phase_questions.popular_moves(None, chess.WHITE) == []


# ---- the endgame question ---------------------------------------------------- #


def table(category, moves):
    return {
        "category": category,
        "moves": [{"uci": uci, "category": then} for uci, then in moves.items()],
    }


def endgame():
    built = phase_questions.build_endgame(
        DRAWN, table("draw", {"e3f3": "draw", "e3d3": "draw", "e3f2": "win"}), "e3f2"
    )
    return built | {"source": {"game_id": "g", "ply": 7, "label": "", "url": None}}


def test_the_result_is_graded_and_then_the_move_that_keeps_it(ask):
    send = ask(endgame())
    see = send("see", "draw").json()
    assert (see["result"], see["next"]) == ("right", "choose")
    assert send("see", "win").json()["result"] == "wrong"
    assert send("choose", "e3d3").json()["result"] == "good"
    lost = send("choose", "e3f2").json()
    assert lost["result"] == "bad"
    assert lost["text"] == "Kf2 turns a draw into a loss. Kf3 and Kd3 keep it."


def test_a_lost_endgame_has_nothing_to_keep():
    lost = phase_questions.build_endgame(DRAWN, table("loss", {"e3f3": "win"}))
    assert lost["has_choice"] is False


@pytest.mark.parametrize("fen", [START_FEN, "8/8/8/4k3/8/4K3/8/Q7 w - - 0 1"])
def test_full_boards_and_won_piles_of_material_are_not_asked(fen):
    assert not phase_questions.worth_asking_endgame(fen)


# ---- rounds ------------------------------------------------------------------ #


@pytest.fixture
def lichess(monkeypatch):
    """One short Lichess game: White's last move walks into mate."""
    raw = {"game": {"pgn": "f3 e5 g4"}, "puzzle": {"id": "abc", "solution": ["d8h4"]}}

    async def batch(theme, count, difficulty):
        return [raw]

    monkeypatch.setattr(lichess_client, "get_puzzles", batch)
    practice._raw_puzzles.clear()
    return raw


def test_a_puzzle_is_turned_around_to_the_side_that_erred(lichess):
    [spot] = practice.puzzle_spots(lichess)["hurts"]
    assert spot["uci"] == "g2g4"
    assert chess.Board(spot["fen"]).turn == chess.WHITE


def test_a_visitor_with_no_games_still_gets_questions(client, lichess, monkeypatch):
    async def lines(fen, depth=None, count=1, only_move=None):
        mated = fen.startswith("rnbqkbnr/pppp1ppp/8/4p3/6P1")
        move = "d8h4" if mated else next(iter(chess.Board(fen).legal_moves)).uci()
        return [line(move, cp=-100000 if mated else 0, mate=-1 if mated else None)]

    monkeypatch.setattr(stockfish_engine, "analyse_lines", lines)
    [question] = client.post("/questions/round", json={}).json()["questions"]
    assert question["played_san"] == "g4"
    seen = client.post(f"/questions/{question['id']}/answer", json={"step": "see", "answer": "d8h4"})
    assert seen.json()["text"].startswith("Qh4# is checkmate.")
    # The same one is not sent twice, and running out says so.
    again = client.post("/questions/round", json={"seen": [question["id"]]})
    assert again.status_code == 502


def starter(number, **changes):
    source = {"game_id": None, "ply": 7, "label": "", "url": f"lichess/{number}", "rating": 1500}
    return reply_question(id=f"s{number}", source=source) | changes


def test_a_slow_engine_cannot_hold_up_a_round(client, monkeypatch):
    async def stuck(self, slot):
        await asyncio.sleep(60)

    shelf = {f"s{n}": starter(n, kind="quiet" if n % 2 else "allowed") for n in range(8)}
    monkeypatch.setattr(practice, "starters", lambda: shelf)
    monkeypatch.setattr(practice._Round, "fill", stuck)
    monkeypatch.setattr(practice, "ROUND_SECONDS", 0.1)
    found = client.post("/questions/round", json={"focus": "mixed"}).json()["questions"]
    assert len({q["id"] for q in found}) == 5
    # They were never stored, and can still be answered.
    assert client.post(
        f"/questions/{found[0]['id']}/answer", json={"step": "see", "answer": None}
    ).status_code == 200


def test_a_round_with_nothing_to_show_gives_up(client, monkeypatch):
    async def stuck(self, slot):
        await asyncio.sleep(60)

    monkeypatch.setattr(practice._Round, "fill", stuck)
    monkeypatch.setattr(practice, "ROUND_SECONDS", 0.1)
    monkeypatch.setattr(practice, "LONGEST_WAIT", 0.3)
    started = time.monotonic()
    client.post("/questions/round", json={"focus": "endgame"})
    assert time.monotonic() - started < 5


def test_the_starter_questions_that_ship_are_usable():
    shelf = json.loads(practice.STARTERS.read_text("utf-8"))
    assert {q["rule_version"] for q in shelf} == {practice.RULE_VERSION}, "rebuild the starters"
    for phase in ("opening", "middlegame", "endgame"):
        for hurts in (True, False):
            fit = [q for q in shelf if q["type"] == "reply" and q["phase"] == phase
                   and q["hurts"] is hurts]
            assert len({q["source"]["url"] for q in fit}) >= 10
    assert all(q["source"]["game_id"] is None and practice.public(q)["legal"] for q in shelf)


def test_saved_games_need_a_login(client):
    assert client.post("/questions/round", json={"job_id": "saved:lichess"}).status_code == 401
    assert client.get("/questions/progress").status_code == 401


# ---- coming back later ------------------------------------------------------- #

NOW = datetime(2027, 1, 30, tzinfo=timezone.utc)


def saw(id_, result, days_ago, step="see", answer=None):
    when = (NOW - timedelta(days=days_ago)).strftime("%Y-%m-%d %H:%M:%S")
    return {"question_id": id_, "step": step, "answer": answer, "result": result, "created_at": when}


@pytest.mark.parametrize(
    "history, due",
    [
        ([("missed", 1)], False),
        ([("missed", 3)], True),
        ([("right", 30)], False),
        ([("missed", 9), ("right", 5)], False),
        ([("missed", 12), ("right", 8)], True),
        # Right three times since the miss: learned, so it is left alone.
        ([("missed", 29), ("right", 27), ("right", 20), ("right", 0)], False),
        # An answer that counts neither way changes nothing.
        ([("missed", 3), ("good_idea", 0)], True),
    ],
)
def test_a_missed_question_returns_after_a_while(history, due):
    answers = [saw("q", result, days) for result, days in history]
    assert practice._due(answers, NOW) == (["q"] if due else [])


# ---- progress ---------------------------------------------------------------- #


def test_progress_counts_by_kind_and_waits_before_judging():
    calm = reply_question(hurts=False, kind="quiet", theme=None)
    found = {"a": reply_question(), "b": calm}
    answers = [saw("a", "right", 9), saw("a", "missed", 8), saw("b", "false_alarm", 7)]
    answers += [saw("a", "good_idea", 6)]
    told = practice.tally(answers, found, [])
    spots, quiet, *_ = told["areas"]
    assert (spots["right"], spots["total"], spots["step"]) == (1, 2, "early")
    assert (quiet["right"], quiet["total"]) == (0, 1)
    assert told["answered"] == 4
    assert told["guesses"] == {"seeing": 1, "calculating": 0, "habit": 0, "false_alarm": 1}
    assert told["patterns"][0]["name"] == "Forks"


def test_steady_needs_enough_recent_right_answers():
    found = {"a": reply_question()}
    steady = practice.tally([saw("a", "right", d) for d in range(5, 0, -1)], found, [])
    assert steady["areas"][0]["step"] == "steady"
    mixed = practice.tally(
        [saw("a", "right" if d % 2 else "missed", d) for d in range(6, 0, -1)], found, []
    )
    assert mixed["areas"][0]["step"] == "learning"


def test_a_pattern_is_caught_only_in_a_game_played_after_practising_it():
    found = {"a": reply_question()}
    real = {"theme": "fork", "game_id": "g", "ply": 9, "opponent": "rival"}
    answers = [saw("a", "right", 10)]
    before = practice.tally(answers, found, [real | {"played_at": "2027-01-01T10:00:00"}])
    after = practice.tally(answers, found, [real | {"played_at": "2027-01-29T10:00:00"}])
    assert before["patterns"][0]["caught"] is None
    assert after["patterns"][0]["caught"]["game_id"] == "g"


def test_progress_is_rebuilt_from_saved_answers(ask, engine, player, client):
    send = ask(reply_question())
    send("see", "d8g5")
    send("choose", "f3d4", see="right")
    told = client.get("/questions/progress").json()
    assert told["areas"][0]["total"] == 1
    assert told["guesses"]["habit"] == 1


# ---- wording ----------------------------------------------------------------- #


def test_every_result_has_a_title_and_no_dash():
    for text in [*wording.TITLES.values(), *wording.CUES.values()]:
        assert text and "—" not in text
    for result in practice.RIGHT | practice.WRONG:
        assert result in wording.TITLES


@pytest.mark.parametrize(
    "fen, move, theme",
    [
        (AFTER_E4, "d7d6", "quiet"),
        ("6k1/5ppp/8/8/8/8/r4PPP/6K1 b - - 0 1", "a2a1", "mate"),
        ("6k1/8/8/3q4/8/8/3R4/6K1 w - - 0 1", "d2d5", "hangingPiece"),
    ],
)
def test_a_reply_is_filed_under_one_pattern(fen, move, theme):
    assert wording.theme_of(fen, move) == theme
