"""Login and account linking.

Lichess has open OAuth. Chess.com only gives OAuth to approved developers, so until
that is granted its users prove ownership by putting a one-time code in the Location
field of their public profile, which the public API lets us read back.
"""

import hashlib
import hmac
import logging
import re
import secrets
from enum import Enum

import httpx
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, SecretStr

from app.clients import lichess_oauth
from app.clients.chesscom import chesscom_client
from app.config import settings
from app.services import accounts, api_keys

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])

SESSION_COOKIE = "session"
LICHESS_COOKIE = "lichess_login"
CHESSCOM_COOKIE = "chesscom_login"

LICHESS_LOGIN_SECONDS = 10 * 60
# Tells visitors apart in the analysis line. It identifies a browser, not a person.
GUEST_COOKIE = "guest"
GUEST_SECONDS = 30 * 24 * 3600
# Chess.com refreshes public profiles at most every 24 hours by its own docs, so the
# code has to outlive a slow refresh comfortably.
CHESSCOM_LOGIN_SECONDS = 3 * 24 * 3600

CHESSCOM_USERNAME = re.compile(r"[A-Za-z0-9_-]{2,50}")
# No look-alike characters: people may retype this on a phone.
CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"

CONFLICTS = {
    "different_account_linked": "You already have a different account from that site linked. Unlink it first.",
    "linked_elsewhere": "That account is linked to another user here. Log in with it and unlink it first.",
    "last_account": "This is your only way to log in, so it can't be unlinked. Link your other account first.",
}
CHESSCOM_DOWN = "Chess.com isn't responding right now. Try again soon."


class Platform(str, Enum):
    lichess = "lichess"
    chesscom = "chesscom"


class ChessComStart(BaseModel):
    username: str


class ClaudeKey(BaseModel):
    key: SecretStr


def _base_url(request: Request) -> str:
    return settings.site_url or str(request.base_url).rstrip("/")


def _set_cookie(request: Request, response: Response, name: str, value: str, age: int) -> None:
    response.set_cookie(
        name,
        value,
        max_age=age,
        httponly=True,
        # Lax still arrives on the redirect back from Lichess, and keeps other sites
        # from making logged-in POST requests.
        samesite="lax",
        secure=_base_url(request).startswith("https://"),
    )


async def current_user(request: Request) -> str | None:
    return await accounts.session_user(request.cookies.get(SESSION_COOKIE))


async def requester(request: Request, response: Response) -> str:
    """Who is asking: the logged-in user, or this browser when nobody is."""
    user_id = await current_user(request)
    if user_id:
        return f"user:{user_id}"
    # On Railway every request carries the visitor's address, so clearing cookies does
    # not buy a second place in line. Hashed, because only telling them apart matters.
    address = request.headers.get("x-real-ip") if settings.railway_project_id else None
    if address:
        salted = f"{settings.key_encryption_secret}:{address}"
        return f"guest:{hashlib.sha256(salted.encode()).hexdigest()}"
    guest = request.cookies.get(GUEST_COOKIE)
    if not guest:
        guest = secrets.token_urlsafe(16)
        _set_cookie(request, response, GUEST_COOKIE, guest, GUEST_SECONDS)
    return f"guest:{guest}"


async def _complete(
    request: Request, response: Response, platform: str, platform_id: str, username: str
) -> None:
    current = await current_user(request)
    user_id = await accounts.sign_in_or_link(platform, platform_id, username, current)
    if user_id != current:
        token = await accounts.create_session(user_id)
        _set_cookie(request, response, SESSION_COOKIE, token, accounts.SESSION_SECONDS)


@router.get("/me")
async def me(request: Request):
    user_id = await current_user(request)
    pending = await accounts.get_pending("chesscom", request.cookies.get(CHESSCOM_COOKIE))
    return {
        "logged_in": user_id is not None,
        "accounts": await accounts.linked_accounts(user_id) if user_id else {},
        "claude_key": {
            "can_save": api_keys.enabled(),
            "hint": await api_keys.hint(user_id) if user_id else None,
            "has_access": await api_keys.for_user(user_id) is not None,
        },
        "chesscom_pending": (
            {"username": pending["username"], "code": pending["code"]} if pending else None
        ),
    }


@router.post("/logout")
async def logout(request: Request, response: Response):
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        await accounts.end_session(token)
    response.delete_cookie(SESSION_COOKIE)
    return {"logged_in": False}


@router.delete("/accounts/{platform}")
async def unlink(platform: Platform, request: Request):
    user_id = await current_user(request)
    if user_id is None:
        raise HTTPException(status_code=401, detail="Log in first.")
    try:
        await accounts.unlink(user_id, platform.value)
    except accounts.AccountConflict as exc:
        raise HTTPException(status_code=409, detail=CONFLICTS[str(exc)]) from exc
    return {"accounts": await accounts.linked_accounts(user_id)}


@router.put("/claude-key")
async def save_claude_key(body: ClaudeKey, request: Request):
    """Checks a key with Claude, then stores it encrypted. It is never sent back."""
    user_id = await current_user(request)
    if user_id is None:
        raise HTTPException(status_code=401, detail="Log in first.")
    try:
        await api_keys.save(user_id, body.key.get_secret_value())
    except api_keys.KeyRejected as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except api_keys.CheckUnavailable as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except api_keys.KeysDisabled as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"hint": await api_keys.hint(user_id)}


@router.delete("/claude-key")
async def delete_claude_key(request: Request):
    user_id = await current_user(request)
    if user_id is None:
        raise HTTPException(status_code=401, detail="Log in first.")
    await api_keys.delete(user_id)
    return {"hint": None}


@router.get("/lichess/start")
async def lichess_start(request: Request):
    redirect_uri = f"{_base_url(request)}/auth/lichess/callback"
    state = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(64)
    token = await accounts.start_pending(
        "lichess",
        {"state": state, "verifier": verifier, "redirect_uri": redirect_uri},
        LICHESS_LOGIN_SECONDS,
    )
    response = RedirectResponse(
        lichess_oauth.authorize_url(redirect_uri, state, verifier), status_code=303
    )
    _set_cookie(request, response, LICHESS_COOKIE, token, LICHESS_LOGIN_SECONDS)
    return response


@router.get("/lichess/callback")
async def lichess_callback(
    request: Request, state: str = "", code: str = "", error: str = ""
):
    def back(result: str) -> RedirectResponse:
        response = RedirectResponse(f"/?login={result}", status_code=303)
        response.delete_cookie(LICHESS_COOKIE)
        return response

    token = request.cookies.get(LICHESS_COOKIE)
    pending = await accounts.get_pending("lichess", token)
    # The state must match the one this same browser started with, or an attacker
    # could feed someone a callback that links the attacker's account to them.
    if not pending or not hmac.compare_digest(pending["state"].encode(), state.encode()):
        return back("expired")
    if not await accounts.finish_pending(token):
        return back("expired")
    if error or not code:
        return back("cancelled" if error == "access_denied" else "failed")

    try:
        identity = await lichess_oauth.fetch_identity(
            code, pending["verifier"], pending["redirect_uri"]
        )
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        logger.warning("Lichess login failed: %s", type(exc).__name__)
        return back("failed")

    response = back("ok")
    try:
        await _complete(request, response, "lichess", identity["id"], identity["username"])
    except accounts.AccountConflict as exc:
        return back(str(exc))
    return response


async def _chesscom_player(username: str) -> dict:
    try:
        return await chesscom_client.get_player(username)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            raise HTTPException(
                status_code=404, detail="Chess.com has no player with that username."
            ) from exc
        raise HTTPException(status_code=502, detail=CHESSCOM_DOWN) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=CHESSCOM_DOWN) from exc


@router.post("/chesscom/start")
async def chesscom_start(body: ChessComStart, request: Request, response: Response):
    username = body.username.strip()
    if not CHESSCOM_USERNAME.fullmatch(username):
        raise HTTPException(status_code=400, detail="That isn't a valid Chess.com username.")
    player = await _chesscom_player(username.lower())
    code = "CA-" + "".join(secrets.choice(CODE_ALPHABET) for _ in range(10))
    token = await accounts.start_pending(
        "chesscom",
        {
            "player_id": str(player["player_id"]),
            "username": player["username"],
            "code": code,
        },
        CHESSCOM_LOGIN_SECONDS,
    )
    _set_cookie(request, response, CHESSCOM_COOKIE, token, CHESSCOM_LOGIN_SECONDS)
    return {"username": player["username"], "code": code}


@router.post("/chesscom/verify")
async def chesscom_verify(request: Request, response: Response):
    token = request.cookies.get(CHESSCOM_COOKIE)
    pending = await accounts.get_pending("chesscom", token)
    if not pending:
        raise HTTPException(status_code=410, detail="That code has expired. Get a new one.")

    player = await _chesscom_player(pending["username"])
    if (
        str(player.get("player_id")) != pending["player_id"]
        or pending["code"] not in (player.get("location") or "").upper()
    ):
        return {"verified": False}

    try:
        await _complete(
            request, response, "chesscom", pending["player_id"], player["username"]
        )
    except accounts.AccountConflict as exc:
        raise HTTPException(status_code=409, detail=CONFLICTS[str(exc)]) from exc
    await accounts.finish_pending(token)
    response.delete_cookie(CHESSCOM_COOKIE)
    return {"verified": True}


@router.post("/chesscom/cancel")
async def chesscom_cancel(request: Request, response: Response):
    token = request.cookies.get(CHESSCOM_COOKIE)
    if token:
        await accounts.finish_pending(token)
    response.delete_cookie(CHESSCOM_COOKIE)
    return {"cancelled": True}
