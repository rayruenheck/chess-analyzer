"""The analysis job end to end, with fetching and the engine stubbed."""

import sqlite3

import pytest

from app.config import settings
from app.db import close_db, init_db
from app.schemas import NormalizedGame
from app.services import cache, feedback, jobs
from app.services.stockfish import stockfish_engine


def make_game(game_id="g1", white="Ray", black="Rival"):
    game = NormalizedGame.model_construct(
        **{name: None for name in NormalizedGame.model_fields}
    )
    game.game_id = game_id
    game.platform = "lichess"
    game.white_username = white
    game.black_username = black
    game.result = "1-0"
    game.pgn = '[Result "1-0"]\n\n1. e4 e5 2. Nf3 1-0\n'
    return game


@pytest.fixture
async def world(db_path, monkeypatch):
    """A database, a list of games to "fetch", and a log of engine searches."""
    games, searched = [make_game()], []

    async def fake_history(platform, username, max_games):
        return list(games)

    async def fake_analyze(fen, depth=None, time_limit=None):
        searched.append(fen)
        return {"fen": fen, "depth": depth, "score_cp": 0, "best_move": None}

    monkeypatch.setattr(jobs, "get_game_history", fake_history)
    monkeypatch.setattr(stockfish_engine, "analyze_fen", fake_analyze)
    await init_db()
    yield games, searched
    await close_db()


async def run(username="Ray"):
    job_id = await jobs.create_job("lichess", username, 10)
    await jobs.run_analysis_job(job_id, "lichess", username, 10)
    job = await jobs.get_job(job_id)
    assert job["status"] == "done", job["error"]
    assert job["games_done"] == job["games_total"]
    return job_id


def rows(sql):
    with sqlite3.connect(settings.db_path) as connection:
        return connection.execute(sql).fetchall()


async def test_job_saves_every_ply_it_evaluates(world):
    """Evaluating the plies must not use them up before they are saved."""
    await run()
    assert rows("SELECT move_san FROM game_plies ORDER BY ply") == [("e4",), ("e5",), ("Nf3",)]
    assert rows("SELECT analyzed FROM games") == [(1,)]


async def test_rerunning_skips_finished_games_and_keeps_both_jobs(world):
    games, searched = world
    first = await run()
    searched.clear()
    games.append(make_game("g2"))
    second = await run()
    assert searched == []  # g2 has the same moves, so its positions are cached
    assert len(rows("SELECT * FROM game_plies")) == 6
    assert len(await feedback.list_games(first)) == 1
    assert len(await feedback.list_games(second)) == 2


async def test_a_half_finished_game_is_analyzed_again(world):
    await run()
    with sqlite3.connect(settings.db_path) as connection:
        connection.execute("DELETE FROM game_plies")
    await run()
    assert len(rows("SELECT * FROM game_plies")) == 3


async def test_each_player_keeps_their_own_side_of_a_shared_game(world):
    await run("Ray")
    await run("Rival")
    views = {
        g["username"]: (g["user_color"], g["user_score"])
        for name in ("Ray", "Rival")
        for g in await feedback.list_games(jobs.library_id("lichess", name))
    }
    assert views == {"Ray": ("white", 1.0), "Rival": ("black", 0.0)}


async def test_saved_games_span_jobs_and_ignore_username_case(world):
    games, _ = world
    await run("ray")
    games[:] = [make_game("g2")]
    await run("Ray")
    saved = await feedback.list_games(jobs.library_id("lichess", "RAY"))
    assert [g["number"] for g in saved] == [1, 2]
    assert await feedback.list_games(jobs.library_id("chesscom", "ray")) == []


async def test_old_databases_are_upgraded_in_place(world):
    job_id = await run()
    with sqlite3.connect(settings.db_path) as connection:
        connection.execute("UPDATE games SET game_id = 'g1'")
        connection.execute("UPDATE game_plies SET game_id = 'g1'")
        connection.execute("DELETE FROM job_games")
    await close_db()
    await init_db()
    assert rows("SELECT DISTINCT game_id FROM game_plies") == [("g1~ray",)]
    (game,) = await feedback.list_games(job_id)
    assert game["game_id"] == "g1~ray"
    assert len((await feedback.game_moves("g1~ray"))["moves"]) == 3


async def test_cached_evaluations_are_reused(world):
    await run()
    fen = rows("SELECT fen_after FROM game_plies WHERE ply = 1")[0][0]
    assert await cache.get_evaluation(fen, settings.stockfish_default_depth)
