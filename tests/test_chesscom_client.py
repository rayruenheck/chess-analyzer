"""Chess.com lookups must work however the username was typed."""

import httpx
import pytest

from app.clients.chesscom import ChessComClient


@pytest.mark.parametrize("call,path", [
    (lambda c, name: c.get_player(name), ""),
    (lambda c, name: c.get_player_stats(name), "/stats"),
    (lambda c, name: c.get_player_current_games(name), "/games"),
    (lambda c, name: c.get_player_games_by_month(name, 2026, 3), "/games/2026/03"),
    (lambda c, name: c.get_player_game_archives(name), "/games/archives"),
])
async def test_usernames_are_sent_in_lowercase(call, path):
    """Chess.com redirects any other spelling, which used to surface as an error."""
    seen = []

    def handle(request):
        seen.append(request.url.path)
        return httpx.Response(200 if request.url.path.islower() else 301, json={})

    client = ChessComClient()
    await client.close()
    client._client = httpx.AsyncClient(
        base_url="https://chesscom.test/pub", transport=httpx.MockTransport(handle)
    )
    await call(client, " SomePlayer ")
    await client.close()
    assert seen == [f"/pub/player/someplayer{path}"]
