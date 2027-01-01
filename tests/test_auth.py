"""Login and account linking, with Lichess and Chess.com stubbed."""

import sqlite3
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from app.clients import lichess_oauth
from app.clients.chesscom import chesscom_client
from app.config import settings


@pytest.fixture
def lichess(monkeypatch):
    """Who Lichess says is logging in. Change it to act as someone else."""
    identity = {"id": "ray", "username": "Ray"}

    async def fake_identity(code, verifier, redirect_uri):
        return dict(identity)

    monkeypatch.setattr(lichess_oauth, "fetch_identity", fake_identity)
    return identity


@pytest.fixture
def chesscom(monkeypatch):
    """The public Chess.com profile, editable by the test."""
    profile = {"player_id": 7, "username": "raycc", "location": "Ohio"}

    async def fake_player(username):
        if username != profile["username"]:
            request = httpx.Request("GET", "http://x")
            raise httpx.HTTPStatusError(
                "no", request=request, response=httpx.Response(404, request=request)
            )
        return dict(profile)

    monkeypatch.setattr(chesscom_client, "get_player", fake_player)
    return profile


def lichess_login(client, state=None):
    start = client.get("/auth/lichess/start", follow_redirects=False)
    query = parse_qs(urlparse(start.headers["location"]).query)
    return client.get(
        "/auth/lichess/callback",
        params={"code": "c", "state": state or query["state"][0]},
        follow_redirects=False,
    ).headers["location"]


def chesscom_login(client, profile):
    code = client.post("/auth/chesscom/start", json={"username": "RayCC"}).json()["code"]
    profile["location"] = code
    return client.post("/auth/chesscom/verify")


def linked(client):
    return client.get("/auth/me").json()["accounts"]


def count(table):
    with sqlite3.connect(settings.db_path) as connection:
        return connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_logged_out_by_default(client):
    assert client.get("/auth/me").json() == {
        "logged_in": False,
        "accounts": {},
        "claude_key": {"can_save": False, "hint": None, "has_access": False},
        "chesscom_pending": None,
    }


def test_lichess_redirect_uses_pkce_and_keeps_the_verifier_private(client):
    start = client.get("/auth/lichess/start", follow_redirects=False)
    query = parse_qs(urlparse(start.headers["location"]).query)
    assert query["code_challenge_method"] == ["S256"]
    assert query["redirect_uri"] == ["http://testserver/auth/lichess/callback"]
    assert "verifier" not in start.headers["location"]
    cookie = start.headers["set-cookie"]
    assert "HttpOnly" in cookie and "SameSite=lax" in cookie


def test_public_url_sets_redirect_and_secure_cookie(client, monkeypatch):
    monkeypatch.setattr(settings, "public_url", "https://chess.example.com/")
    start = client.get("/auth/lichess/start", follow_redirects=False)
    query = parse_qs(urlparse(start.headers["location"]).query)
    assert query["redirect_uri"] == ["https://chess.example.com/auth/lichess/callback"]
    assert "Secure" in start.headers["set-cookie"]


def test_lichess_login_then_logout(client, lichess):
    assert lichess_login(client) == "/?login=ok"
    assert linked(client) == {"lichess": "Ray"}
    client.post("/auth/logout")
    assert client.get("/auth/me").json()["logged_in"] is False
    assert count("sessions") == 0


def test_logging_in_again_is_the_same_user(client, lichess):
    lichess_login(client)
    client.cookies.clear()
    lichess_login(client)
    assert count("users") == 1


def test_lichess_rejects_a_mismatched_state(client, lichess):
    assert lichess_login(client, state="forged") == "/?login=expired"
    assert linked(client) == {}


def test_lichess_rejects_a_callback_this_browser_did_not_start(client, lichess):
    start = client.get("/auth/lichess/start", follow_redirects=False)
    state = parse_qs(urlparse(start.headers["location"]).query)["state"][0]
    client.cookies.clear()
    response = client.get(
        "/auth/lichess/callback", params={"code": "c", "state": state}, follow_redirects=False
    )
    assert response.headers["location"] == "/?login=expired"


def test_chesscom_needs_the_code_on_the_profile(client, chesscom):
    started = client.post("/auth/chesscom/start", json={"username": "RayCC"}).json()
    assert client.post("/auth/chesscom/verify").json() == {"verified": False}
    assert client.get("/auth/me").json()["chesscom_pending"] == started
    assert linked(client) == {}

    chesscom["location"] = f"Ohio {started['code'].lower()}"
    assert client.post("/auth/chesscom/verify").json() == {"verified": True}
    assert linked(client) == {"chesscom": "raycc"}
    assert client.post("/auth/chesscom/verify").status_code == 410


def test_chesscom_code_is_useless_in_another_browser(client, chesscom):
    """The code is public once it is on a profile, so seeing it must not be enough."""
    code = client.post("/auth/chesscom/start", json={"username": "raycc"}).json()["code"]
    chesscom["location"] = code
    client.cookies.clear()
    assert client.post("/auth/chesscom/verify").status_code == 410
    client.post("/auth/chesscom/start", json={"username": "raycc"})
    assert client.post("/auth/chesscom/verify").json() == {"verified": False}


def test_chesscom_username_taken_over_by_someone_else_is_refused(client, chesscom):
    code = client.post("/auth/chesscom/start", json={"username": "raycc"}).json()["code"]
    chesscom.update(player_id=8, location=code)
    assert client.post("/auth/chesscom/verify").json() == {"verified": False}


@pytest.mark.parametrize("name, status", [("nobody", 404), ("../x", 400), ("", 400)])
def test_chesscom_bad_usernames(client, chesscom, name, status):
    assert client.post("/auth/chesscom/start", json={"username": name}).status_code == status


def test_linking_the_second_account(client, lichess, chesscom):
    lichess_login(client)
    assert chesscom_login(client, chesscom).json() == {"verified": True}
    assert linked(client) == {"lichess": "Ray", "chesscom": "raycc"}
    assert count("users") == 1

    # Either account now gets back to the same user.
    client.cookies.clear()
    chesscom_login(client, chesscom)
    assert linked(client) == {"lichess": "Ray", "chesscom": "raycc"}


def test_linking_folds_in_a_separate_login_for_the_same_person(client, lichess, chesscom):
    chesscom_login(client, chesscom)
    client.cookies.clear()
    lichess_login(client)
    chesscom_login(client, chesscom)
    assert linked(client) == {"lichess": "Ray", "chesscom": "raycc"}
    assert count("users") == 1


def test_a_second_account_on_one_platform_is_refused(client, lichess):
    lichess_login(client)
    lichess.update(id="other", username="Other")
    assert lichess_login(client) == "/?login=different_account_linked"
    assert linked(client) == {"lichess": "Ray"}


def test_an_account_cannot_be_taken_from_a_user_with_both_linked(client, lichess, chesscom):
    lichess_login(client)
    chesscom_login(client, chesscom)
    client.cookies.clear()
    lichess.update(id="other", username="Other")
    lichess_login(client)
    assert chesscom_login(client, chesscom).status_code == 409
    assert linked(client) == {"lichess": "Other"}


def test_unlink_keeps_one_way_back_in(client, lichess, chesscom):
    assert client.delete("/auth/accounts/lichess").status_code == 401
    lichess_login(client)
    chesscom_login(client, chesscom)
    assert client.delete("/auth/accounts/lichess").json() == {"accounts": {"chesscom": "raycc"}}
    assert client.delete("/auth/accounts/chesscom").status_code == 409


async def test_fetch_identity_sends_the_verifier_and_revokes_the_token(monkeypatch):
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path))
        if request.method == "POST":
            form = parse_qs(request.content.decode())
            assert form["code_verifier"] == ["v"] and form["redirect_uri"] == ["http://r"]
            return httpx.Response(200, json={"access_token": "t"})
        assert request.headers["authorization"] == "Bearer t"
        if request.method == "GET":
            return httpx.Response(200, json={"id": "ray", "username": "Ray", "perfs": {}})
        return httpx.Response(204)

    real = httpx.AsyncClient
    monkeypatch.setattr(
        lichess_oauth.httpx,
        "AsyncClient",
        lambda **kw: real(transport=httpx.MockTransport(handler), **kw),
    )
    assert await lichess_oauth.fetch_identity("c", "v", "http://r") == {
        "id": "ray", "username": "Ray",
    }
    assert seen == [("POST", "/api/token"), ("GET", "/api/account"), ("DELETE", "/api/token")]


def test_saved_games_belong_to_the_logged_in_user(client, lichess, seed):
    seed()
    assert client.get("/feedback/games/saved:chesscom").status_code == 401
    assert client.get("/feedback/games/library:chesscom:tester").status_code == 404

    lichess_login(client)
    assert client.get("/feedback/games/saved:chesscom").status_code == 404
    with sqlite3.connect(settings.db_path) as connection:
        connection.execute("UPDATE linked_accounts SET platform = 'chesscom', username = 'Tester'")
    assert len(client.get("/feedback/games/saved:chesscom").json()) == 2
    assert client.get("/feedback/openings/saved:chesscom").json()


def test_report_works_on_saved_games(client, lichess, seed, with_api_key, stub_llm, stub_explorer):
    seed()
    lichess_login(client)
    with sqlite3.connect(settings.db_path) as connection:
        connection.execute("UPDATE linked_accounts SET platform = 'chesscom', username = 'tester'")
    assert client.get("/feedback/report/saved:chesscom").status_code == 200
