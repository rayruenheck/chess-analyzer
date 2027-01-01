"""The analysis job end to end, with fetching and the engine stubbed."""

import sqlite3

from app.config import settings
from app.db import close_db, init_db
from app.schemas import NormalizedGame
from app.services import evaluation, jobs


async def test_job_saves_every_ply_it_evaluates(db_path, monkeypatch):
    """Evaluating the plies must not use them up before they are saved."""
    game = NormalizedGame.model_construct(
        **{name: None for name in NormalizedGame.model_fields}
    )
    game.game_id = "g1"
    game.platform = "lichess"
    game.white_username = "tester"
    game.black_username = "rival"
    game.result = "1-0"
    game.pgn = '[Result "1-0"]\n\n1. e4 e5 2. Nf3 1-0\n'

    async def fake_history(platform, username, max_games):
        return [game]

    async def fake_analyze(fen, *args, **kwargs):
        return {"depth": 12, "score_cp": 0}, False

    async def fake_diff(*args, **kwargs):
        return 0

    monkeypatch.setattr(jobs, "get_game_history", fake_history)
    monkeypatch.setattr(evaluation, "get_or_analyze", fake_analyze)
    monkeypatch.setattr(evaluation, "get_or_compute_diff", fake_diff)

    await init_db()
    try:
        job_id = await jobs.create_job("lichess", "tester", 1)
        await jobs.run_analysis_job(job_id, "lichess", "tester", 1)
        job = await jobs.get_job(job_id)
    finally:
        await close_db()

    assert job["status"] == "done", job["error"]
    with sqlite3.connect(settings.db_path) as connection:
        saved = connection.execute(
            "SELECT move_san FROM game_plies ORDER BY ply"
        ).fetchall()
    assert saved == [("e4",), ("e5",), ("Nf3",)]
