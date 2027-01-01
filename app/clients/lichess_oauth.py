"""Lichess login: OAuth authorization code flow with PKCE.

Separate from LichessClient, which sends the app's own token on every request; these
calls must carry the visiting user's token or none at all.
"""

import base64
import hashlib
from urllib.parse import urlencode

import httpx

from app.config import settings


def authorize_url(redirect_uri: str, state: str, verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode()).digest()
    # No scope: identity is all that is needed, and games are public.
    return f"{settings.lichess_base_url}/oauth?" + urlencode(
        {
            "response_type": "code",
            "client_id": settings.lichess_client_id,
            "redirect_uri": redirect_uri,
            "code_challenge_method": "S256",
            "code_challenge": base64.urlsafe_b64encode(digest).rstrip(b"=").decode(),
            "state": state,
        }
    )


async def fetch_identity(code: str, verifier: str, redirect_uri: str) -> dict:
    """Trades the code for the user's id and username, then drops the token."""
    async with httpx.AsyncClient(
        base_url=settings.lichess_base_url,
        headers={"Accept": "application/json", "User-Agent": settings.lichess_client_id},
        timeout=15.0,
    ) as client:
        resp = await client.post(
            "/api/token",
            data={
                "grant_type": "authorization_code",
                "code": code,
                "code_verifier": verifier,
                "redirect_uri": redirect_uri,
                "client_id": settings.lichess_client_id,
            },
        )
        resp.raise_for_status()
        bearer = {"Authorization": f"Bearer {resp.json()['access_token']}"}
        account = await client.get("/api/account", headers=bearer)
        account.raise_for_status()
        try:
            # Nothing else needs the token, so do not leave it valid.
            await client.delete("/api/token", headers=bearer)
        except httpx.HTTPError:
            pass
        data = account.json()
        return {"id": data["id"], "username": data["username"]}
