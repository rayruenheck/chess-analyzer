"""The hosted-database client, against a stand-in server backed by in-memory SQLite.

The stand-in follows Turso's documented SQL-over-HTTP protocol, so these tests also
run the real schema and migration through the client.
"""

import json
import sqlite3

import httpx
import pytest

from app import db
from app.clients import turso
from app.clients.turso import TursoConnection, TursoError
from app.config import settings
from app.services import accounts


class FakeTurso:
    def __init__(self) -> None:
        self.sql = sqlite3.connect(":memory:", isolation_level=None, check_same_thread=False)
        self.requests: list[httpx.Request] = []

    def _execute(self, stmt: dict) -> dict:
        args = [turso._decode(a) for a in stmt.get("args", [])]
        cursor = self.sql.execute(stmt["sql"], args)
        return {
            "rows": [[turso._encode(c) for c in row] for row in cursor.fetchall()],
            "affected_row_count": max(cursor.rowcount, 0),
        }

    def _holds(self, condition: dict | None, results: list) -> bool:
        if condition is None:
            return True
        if condition["type"] == "not":
            return not self._holds(condition["cond"], results)
        return results[condition["step"]] is not None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        call = json.loads(request.content)["requests"][0]
        try:
            if call["type"] == "sequence":
                self.sql.executescript(call["sql"])
                result = None
            elif call["type"] == "execute":
                result = self._execute(call["stmt"])
            else:
                results, errors = [], []
                for step in call["batch"]["steps"]:
                    outcome, error = None, None
                    if self._holds(step.get("condition"), results):
                        try:
                            outcome = self._execute(step["stmt"])
                        except sqlite3.Error as exc:
                            error = {"message": str(exc)}
                    results.append(outcome)
                    errors.append(error)
                result = {"step_results": results, "step_errors": errors}
            reply = {"type": "ok", "response": {"type": call["type"], "result": result}}
        except sqlite3.Error as exc:
            reply = {"type": "error", "error": {"message": str(exc)}}
        return httpx.Response(200, json={"baton": None, "results": [reply]})


@pytest.fixture
async def server(monkeypatch):
    fake = FakeTurso()
    real = TursoConnection
    monkeypatch.setattr(settings, "turso_database_url", "libsql://db.example.com")
    monkeypatch.setattr(
        db, "_open_turso", lambda: real("libsql://db.example.com", "tok", httpx.MockTransport(fake))
    )
    await db.init_db()
    yield fake
    await db.close_db()


async def test_values_survive_the_round_trip(server):
    values = (None, 7, 2**60, -1.5, "Sämisch ♞", b"\x00\xff", "")
    async with db.get_db().execute("SELECT ?, ?, ?, ?, ?, ?, ?", values) as cursor:
        assert await cursor.fetchone() == values
        assert await cursor.fetchone() is None


async def test_sends_the_token_over_https(server):
    request = server.requests[0]
    assert str(request.url) == "https://db.example.com/v2/pipeline"
    assert request.headers["authorization"] == "Bearer tok"


async def test_migration_can_run_again(server):
    await db._migrate(db.get_db())


async def test_login_works_on_the_hosted_database(server):
    user = await accounts.sign_in_or_link("lichess", "ray", "Ray", None)
    token = await accounts.create_session(user)
    assert await accounts.session_user(token) == user
    assert await accounts.linked_accounts(user) == {"lichess": "Ray"}
    pending = await accounts.start_pending("lichess", {}, 60)
    assert await accounts.finish_pending(pending) is True
    assert await accounts.finish_pending(pending) is False


async def test_batch_is_one_request_and_all_or_nothing(server):
    insert = "INSERT INTO users (user_id) VALUES (?)"
    before = len(server.requests)
    await db.write_batch([(insert, ("a",)), (insert, ("b",))])
    assert len(server.requests) == before + 1

    with pytest.raises(TursoError, match="UNIQUE"):
        await db.write_batch([(insert, ("c",)), (insert, ("a",))])
    async with db.get_db().execute("SELECT user_id FROM users ORDER BY user_id") as cursor:
        assert await cursor.fetchall() == [("a",), ("b",)]
    await db.write_batch([(insert, ("d",))])


async def test_bad_sql_and_bad_token_are_reported(server):
    with pytest.raises(TursoError, match="nope"):
        await db.get_db().execute("SELECT * FROM nope")
    refused = TursoConnection(
        "libsql://x", "secret", httpx.MockTransport(lambda request: httpx.Response(401))
    )
    with pytest.raises(TursoError, match="TURSO_AUTH_TOKEN") as error:
        await refused.execute("SELECT 1")
    assert "secret" not in str(error.value)
