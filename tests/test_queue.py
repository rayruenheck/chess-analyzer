"""The analysis line: who runs when, and what a restart does to it."""

import asyncio
import sqlite3

import pytest

from app.config import settings
from app.db import close_db, get_db, init_db
from app.services import jobs
from app.services.analysis_queue import (
    MAX_ATTEMPTS,
    AlreadyActive,
    AnalysisQueue,
    QueueFull,
)


@pytest.fixture
async def world(db_path, monkeypatch):
    """A queue whose analyses run until told to finish."""
    started, release = [], {}

    async def fake_run(job_id, platform, username, max_games):
        started.append(username)
        await release.setdefault(username, asyncio.Event()).wait()
        await jobs._update_job(job_id, status="done")

    def finish(username):
        release.setdefault(username, asyncio.Event()).set()

    monkeypatch.setattr(jobs, "run_analysis_job", fake_run)
    monkeypatch.setattr(settings, "analysis_concurrency", 2)
    await init_db()
    queue = AnalysisQueue()
    await queue.start()
    yield queue, started, finish
    await queue.stop()
    await close_db()


async def until(condition):
    for _ in range(300):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("timed out")


async def status(job_id):
    return (await jobs.get_job(job_id))["status"]


async def test_two_run_and_the_rest_wait_their_turn(world):
    queue, started, finish = world
    ids = [await queue.submit(f"user:{n}", "lichess", n, 5) for n in "abcd"]
    await until(lambda: len(started) == 2)
    assert [await jobs.queue_position(i) for i in ids[2:]] == [1, 2]
    await asyncio.sleep(0.05)
    assert started == ["a", "b"]

    finish("b")
    await until(lambda: len(started) == 3)
    assert started[-1] == "c"
    assert await jobs.queue_position(ids[3]) == 1


async def test_no_position_is_claimed_when_there_is_room(world):
    queue, _, _ = world
    job_id = await jobs.create_job("lichess", "a", 5, "user:a")  # Nobody woken yet.
    assert await jobs.queue_position(job_id) is None


async def test_a_double_click_joins_once(world):
    queue, _, _ = world
    first, second = await asyncio.gather(
        queue.submit("user:a", "lichess", "Ray", 5), queue.submit("user:a", "lichess", "ray", 5)
    )
    assert first == second


async def test_one_at_a_time_per_person(world):
    queue, started, finish = world
    first = await queue.submit("user:a", "lichess", "one", 5)
    with pytest.raises(AlreadyActive) as error:
        await queue.submit("user:a", "lichess", "two", 5)
    assert error.value.job_id == first
    await queue.submit("user:b", "lichess", "two", 5)

    finish("one")
    await until(lambda: len(started) == 2)
    for _ in range(300):
        if await status(first) == "done":
            break
        await asyncio.sleep(0.01)
    await queue.submit("user:a", "lichess", "three", 5)


async def test_a_full_line_turns_people_away(world, monkeypatch):
    queue, _, _ = world
    monkeypatch.setattr(settings, "analysis_queue_limit", 1)
    # Back to back: two with room to run and one to wait, whether or not picked up yet.
    for name in "abc":
        await queue.submit(f"user:{name}", "lichess", name, 5)
    with pytest.raises(QueueFull):
        await queue.submit("user:d", "lichess", "d", 5)


async def test_a_restart_resumes_what_was_running_ahead_of_who_was_waiting(world, monkeypatch):
    queue, started, _ = world
    ids = [await queue.submit(f"user:{n}", "lichess", n, 5) for n in "abc"]
    await until(lambda: len(started) == 2)
    await queue.stop()
    assert [await status(i) for i in ids] == ["running", "running", "queued"]

    started.clear()
    await queue.start()
    await until(lambda: len(started) == 2)
    assert started == ["a", "b"]


async def test_a_job_that_keeps_dying_or_is_old_is_not_resumed(world):
    queue, started, _ = world
    await queue.stop()
    looping = await jobs.create_job("lichess", "looping", 5)
    old = await jobs.create_job("lichess", "old", 5)
    db = get_db()
    await db.execute(
        "UPDATE jobs SET status = 'running', attempts = ? WHERE job_id = ?", (MAX_ATTEMPTS, looping)
    )
    await db.execute(
        "UPDATE jobs SET updated_at = datetime('now', '-2 days') WHERE job_id = ?", (old,)
    )
    await db.commit()
    await queue.start()
    assert [await status(looping), await status(old)] == ["error", "error"]
    assert started == []


async def test_a_database_failure_puts_the_job_back(world, monkeypatch):
    queue, started, finish = world
    monkeypatch.setattr("app.services.analysis_queue.RETRY_SECONDS", 0)
    working = jobs.run_analysis_job
    calls = []

    async def fails_once(**job):
        calls.append(job["job_id"])
        if len(calls) == 1:
            raise ConnectionError("database gone")
        await working(**job)

    monkeypatch.setattr(jobs, "run_analysis_job", fails_once)
    job_id = await queue.submit("user:a", "lichess", "a", 5)
    await until(lambda: started == ["a"])
    assert calls == [job_id, job_id]


def test_guests_get_one_each_and_are_told_which_is_running(client, monkeypatch):
    async def forever(**job):
        await asyncio.Event().wait()

    monkeypatch.setattr(jobs, "run_analysis_job", forever)
    ask = lambda name: client.post(
        "/jobs/analyze", json={"platform": "lichess", "username": name, "max_games": 5}
    )
    first = ask("one").json()["job_id"]
    assert ask("one").json()["job_id"] == first
    refused = ask("two")
    assert refused.status_code == 409
    assert refused.json()["detail"]["job_id"] == first
    assert "one" in refused.json()["detail"]["message"]

    client.cookies.clear()
    assert ask("two").status_code == 200


def test_jobs_from_before_the_queue_still_open(db_path):
    """The live database's jobs table predates the owner and attempts columns."""
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            "CREATE TABLE jobs (job_id TEXT PRIMARY KEY, platform TEXT NOT NULL, "
            "username TEXT NOT NULL, max_games INTEGER NOT NULL, status TEXT NOT NULL, "
            "games_total INTEGER NOT NULL DEFAULT 0, games_done INTEGER NOT NULL DEFAULT 0, "
            "error TEXT, created_at TEXT, updated_at TEXT)"
        )
        connection.execute(
            "INSERT INTO jobs (job_id, platform, username, max_games, status) "
            "VALUES ('old', 'lichess', 'ray', 5, 'done')"
        )
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as client:
        assert client.get("/jobs/old").json()["status"] == "done"
