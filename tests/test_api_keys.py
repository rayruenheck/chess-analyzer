"""Users' own Claude keys: stored encrypted, shown to nobody, spent only by their owner.

The Anthropic SDK is real here, on a fake transport, so its error types are the ones
the app will meet. Nothing reaches the network.
"""

import sqlite3

import anthropic
import httpx2
import pytest
from cryptography.fernet import Fernet
from pydantic import BaseModel

from app.config import settings
from app.db import close_db, init_db
from app.services import llm
from tests.test_auth import chesscom, chesscom_login, count, lichess, lichess_login  # noqa: F401

KEY = "sk-ant-api03-not-a-real-key-WXYZ"
OTHER = "sk-ant-api03-another-fake-key-1234"


@pytest.fixture(autouse=True)
def secret(monkeypatch):
    monkeypatch.setattr(settings, "key_encryption_secret", Fernet.generate_key().decode())


@pytest.fixture
def claude(monkeypatch):
    """What the Claude API answers. Records the key each request was made with."""
    state = {"status": 200, "type": "", "message": "", "keys": [], "paths": []}

    def handle(request):
        state["keys"].append(request.headers.get("x-api-key"))
        state["paths"].append(request.url.path)
        if state["status"] == 200:
            return httpx2.Response(200, json={
                "id": settings.llm_model, "type": "model", "display_name": "x",
                "created_at": "2026-01-01T00:00:00Z",
            })
        return httpx2.Response(state["status"], json={
            "type": "error", "error": {"type": state["type"], "message": state["message"]},
        })

    real = anthropic.AsyncAnthropic

    def build(**kwargs):
        kwargs["max_retries"] = 0
        transport = httpx2.MockTransport(handle)
        return real(http_client=anthropic.DefaultAsyncHttpxClient(transport=transport), **kwargs)

    monkeypatch.setattr(anthropic, "AsyncAnthropic", build)
    return state


def save(client, key=KEY):
    return client.put("/auth/claude-key", json={"key": key})


def key_info(client):
    return client.get("/auth/me").json()["claude_key"]


def stored():
    with sqlite3.connect(settings.db_path) as connection:
        return connection.execute("SELECT * FROM user_api_keys").fetchall()


def test_saving_needs_a_login(client, claude):
    assert save(client).status_code == 401
    assert client.delete("/auth/claude-key").status_code == 401
    assert claude["keys"] == []


def test_saved_key_is_encrypted_and_never_returned(client, lichess, claude):
    lichess_login(client)
    response = save(client, f"  {KEY}\n")

    assert response.json() == {"hint": "WXYZ"}
    assert claude["keys"] == [KEY]
    assert claude["paths"] == [f"/v1/models/{settings.llm_model}"], "the check must be free"
    assert key_info(client) == {"can_save": True, "hint": "WXYZ", "has_access": True}
    assert KEY not in client.get("/auth/me").text
    assert KEY not in str(stored()) and "not-a-real-key" not in str(stored())


def test_replace_then_delete(client, lichess, claude):
    lichess_login(client)
    save(client)
    save(client, OTHER)
    assert key_info(client)["hint"] == "1234"
    assert count("user_api_keys") == 1

    client.delete("/auth/claude-key")
    assert key_info(client) == {"can_save": True, "hint": None, "has_access": False}
    assert count("user_api_keys") == 0


@pytest.mark.parametrize("key", ["", "hello", "sk-ant-admin01-abc", "sk-ant-é", "sk-ant-a\nb"])
def test_obviously_wrong_keys_are_never_sent(client, lichess, claude, key):
    lichess_login(client)
    assert save(client, key).status_code == 400
    assert claude["keys"] == []


@pytest.mark.parametrize("status,type_,expected", [
    (401, "authentication_error", 400),
    (403, "permission_error", 400),
    (404, "not_found_error", 400),
    (500, "api_error", 502),
    (429, "rate_limit_error", 502),
])
def test_a_key_that_fails_the_check_is_not_saved(client, lichess, claude, status, type_, expected):
    lichess_login(client)
    claude.update(status=status, type=type_, message="no")
    response = save(client)
    assert response.status_code == expected
    assert KEY not in response.text
    assert count("user_api_keys") == 0


def test_without_a_secret_keys_cannot_be_saved(client, lichess, claude, monkeypatch):
    monkeypatch.setattr(settings, "key_encryption_secret", "")
    lichess_login(client)
    assert key_info(client)["can_save"] is False
    assert save(client).status_code == 503
    assert claude["keys"] == [], "a key that cannot be stored must not be sent anywhere"


def test_changing_the_secret_means_entering_the_key_again(client, lichess, claude, monkeypatch):
    lichess_login(client)
    save(client)
    monkeypatch.setattr(settings, "key_encryption_secret", Fernet.generate_key().decode())
    assert key_info(client) == {"can_save": True, "hint": None, "has_access": False}
    assert save(client).status_code == 200


def test_a_key_copied_to_another_user_is_useless(client, lichess, claude):
    lichess_login(client)
    save(client)
    client.cookies.clear()
    lichess.update(id="eve", username="Eve")
    lichess_login(client)
    with sqlite3.connect(settings.db_path) as connection:
        connection.execute(
            "INSERT INTO user_api_keys (user_id, ciphertext, hint) "
            "SELECT (SELECT user_id FROM linked_accounts WHERE platform_id = 'eve'), "
            "ciphertext, hint FROM user_api_keys"
        )
    assert key_info(client)["has_access"] is False


def test_coaching_runs_on_the_callers_own_key(client, lichess, claude, seed, stub_llm):
    job_id = seed()
    url = f"/feedback/report/{job_id}"
    # Something was written before, so callers without a key are looked up, not refused.
    client.portal.call(llm._save_cached, "old", "report", job_id, {}, None)
    client.get(url)
    lichess_login(client)
    save(client)
    client.get(url)
    client.cookies.clear()
    lichess.update(id="eve", username="Eve")
    lichess_login(client)
    client.get(url)
    assert [call["api_key"] for call in stub_llm] == [None, KEY, None]


def test_server_key_is_only_for_named_accounts(client, lichess, claude, seed, stub_llm, monkeypatch):
    monkeypatch.setattr(settings, "anthropic_api_key", "sk-ant-server")
    lichess_login(client)
    assert key_info(client)["has_access"] is False, "no names listed means nobody"

    monkeypatch.setattr(settings, "server_key_accounts", "chesscom:ray, Lichess:RAY")
    assert key_info(client) == {"can_save": True, "hint": None, "has_access": True}
    client.get(f"/feedback/report/{seed()}")
    assert stub_llm[-1]["api_key"] == "sk-ant-server"

    client.post("/auth/logout")
    assert key_info(client)["has_access"] is False


@pytest.mark.parametrize("both", [False, True])
def test_linking_accounts_keeps_a_key(client, lichess, chesscom, claude, both):
    """Two separate logins become one user; the current user's key wins."""
    lichess_login(client)
    save(client)
    client.cookies.clear()
    chesscom_login(client, chesscom)
    if both:
        save(client, OTHER)
    assert lichess_login(client) == "/?login=ok"
    assert key_info(client)["hint"] == ("1234" if both else "WXYZ")
    assert count("users") == count("user_api_keys") == 1


class Tiny(BaseModel):
    headline: str


@pytest.fixture
async def db(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "db_path", str(tmp_path / "keys.db"))
    await init_db()
    yield
    await close_db()


@pytest.mark.parametrize("status,type_,message,error,text", [
    (401, "authentication_error", "invalid x-api-key", llm.LLMUnavailable, "no longer accepts"),
    (400, "invalid_request_error", "Your credit balance is too low", llm.LLMUnavailable, "out of credit"),
    (402, "billing_error", "billing", llm.LLMUnavailable, "out of credit"),
    (404, "not_found_error", "model", llm.LLMUnavailable, "can't use the coaching model"),
    (429, "rate_limit_error", "slow down", RuntimeError, "usage limit"),
    (400, "invalid_request_error", "bad field", RuntimeError, "rejected"),
    (529, "overloaded_error", "busy", RuntimeError, "isn't responding"),
])
async def test_api_failures_say_what_to_do(db, claude, status, type_, message, error, text):
    claude.update(status=status, type=type_, message=message)
    with pytest.raises(RuntimeError, match=text) as caught:
        await llm.generate("move", "s", {"a": 1}, Tiny, api_key=KEY)
    assert type(caught.value) is error
    assert KEY not in str(caught.value)
    assert claude["keys"] == [KEY]


async def test_a_finished_review_needs_no_key(db):
    key = llm._cache_key("move", {"a": 1}, "Tiny")
    await llm._save_cached(key, "move", "s", {"headline": "hi"}, None)
    assert await llm.generate("move", "s", {"a": 1}, Tiny) == {"headline": "hi"}
