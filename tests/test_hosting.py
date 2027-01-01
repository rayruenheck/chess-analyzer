"""What changes when the app is open to strangers instead of on its owner's computer."""

import httpx
import pytest

from app.config import Settings, settings
from app.main import check_hosting
from app.services import feedback
from tests.conftest import START_FEN


@pytest.fixture
def railway(monkeypatch):
    monkeypatch.setattr(settings, "railway_project_id", "project")
    monkeypatch.setattr(settings, "railway_public_domain", "chess.up.railway.app")


def analyze(client, username, address=None):
    headers = {"x-real-ip": address} if address else {}
    return client.post(
        "/jobs/analyze",
        json={"platform": "lichess", "username": username, "max_games": 1},
        headers=headers,
    )


@pytest.fixture
def endless(monkeypatch):
    import asyncio

    from app.services import jobs

    async def forever(**job):
        await asyncio.Event().wait()

    monkeypatch.setattr(jobs, "run_analysis_job", forever)


def test_login_uses_the_address_railway_assigned(client, railway):
    response = client.get("/auth/lichess/start", follow_redirects=False)
    assert "https%3A%2F%2Fchess.up.railway.app%2Fauth" in response.headers["location"]
    assert "secure" in response.headers["set-cookie"].lower()


def test_an_address_of_your_own_wins(railway, monkeypatch):
    monkeypatch.setattr(settings, "public_url", "https://chess.example.com/")
    assert settings.site_url == "https://chess.example.com"


def test_raw_routes_are_off_in_public_only(client, monkeypatch):
    url = "/games/lichess/ray?max_games=nonsense"  # Invalid, so nothing is fetched.
    engine = {"json": {"fen": "not a position"}}
    assert client.get(url).status_code == 422
    assert client.post("/analysis/evaluate", **engine).status_code == 400
    monkeypatch.setattr(settings, "public_url", "https://chess.example.com")
    assert client.post("/analysis/evaluate", **engine).status_code == 404
    assert client.get("/explorer/masters?fen=x").status_code == 404
    assert client.get("/").status_code == client.get("/health").status_code == 200


def test_clearing_cookies_does_not_buy_a_second_place(client, railway, endless):
    assert analyze(client, "one", "1.1.1.1").status_code == 200
    client.cookies.clear()
    assert analyze(client, "two", "1.1.1.1").status_code == 409
    assert analyze(client, "two", "2.2.2.2").status_code == 200


def test_the_address_header_means_nothing_off_railway(client, endless):
    assert analyze(client, "one", "1.1.1.1").status_code == 200
    assert analyze(client, "two", "2.2.2.2").status_code == 409


def test_it_will_not_start_where_data_would_be_lost(railway, monkeypatch):
    with pytest.raises(RuntimeError, match="TURSO_DATABASE_URL"):
        check_hosting()
    monkeypatch.setattr(settings, "turso_database_url", "libsql://x")
    monkeypatch.setattr(settings, "turso_auth_token", "x")
    check_hosting()


def test_no_engine_time_for_a_move_nobody_can_pay_to_explain(client):
    """no_engine would fail this test if a search were started."""
    response = client.post("/feedback/move", json={"fen": START_FEN, "move": "e2e4"})
    assert response.status_code == 503
    assert "Claude API key" in response.json()["detail"]
    deep = client.post("/feedback/move", json={"fen": START_FEN, "move": "e2e4", "depth": 60})
    assert deep.status_code == 422


def test_a_line_break_pasted_with_a_token_is_dropped(monkeypatch):
    monkeypatch.setenv("LICHESS_TOKEN", "lip_test\n")
    monkeypatch.setenv("TURSO_AUTH_TOKEN", " turso-test\r\n")
    fresh = Settings(_env_file=None)
    assert (fresh.lichess_token, fresh.turso_auth_token) == ("lip_test", "turso-test")


async def test_a_failed_explorer_lookup_never_logs_the_token(monkeypatch, caplog):
    async def unsendable(*args):
        raise httpx.LocalProtocolError("Illegal header value b'Bearer lip_secret'")

    monkeypatch.setattr(feedback.explorer, "get_lichess_stats", unsendable)
    ply = {"ply": 1, "mover": "white", "fen_before": START_FEN}
    with pytest.raises(feedback.ExplorerUnavailable):
        await feedback.find_book_exit({"speed": "rapid", "user_color": "white"}, [ply])
    assert "LocalProtocolError" in caplog.text
    assert "lip_secret" not in caplog.text
