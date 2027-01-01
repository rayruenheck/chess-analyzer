"""Choosing a puzzle theme from a report, and preparing Lichess's puzzles for the board."""

import chess
import httpx
import pytest

from app.clients.lichess import lichess_client
from app.services import puzzles

# 1.e4 e5 2.Bc4 Nc6 3.Qh5 Nf6, and White mates on f7.
MATE = {
    "game": {"pgn": "e4 e5 Bc4 Nc6 Qh5 Nf6"},
    "puzzle": {"id": "abc", "rating": 900, "solution": ["h5f7"]},
}


def report(*drills, **weakness):
    return {"drills": list(drills), "weaknesses": [weakness] if weakness else []}


@pytest.mark.parametrize(
    "text, theme",
    [
        ("Solve ten rook endgames this week.", "rookEndgame"),
        ("Practise rook and pawn endings.", "rookEndgame"),
        ("Do https://lichess.org/training/backRankMate for ten minutes.", "backRankMate"),
        ("Study forks, then pins.", "fork"),
        ("Study endgames, mainly rook endings.", "rookEndgame"),
        ("Play out ten endgames.", "endgame"),
    ],
)
def test_the_theme_is_the_one_the_coach_prescribes(text, theme):
    assert puzzles.choose(report(text), None, [])["theme"] == theme


@pytest.mark.parametrize("text", ["Spin up a game.", "Spend more time on each move."])
def test_ordinary_advice_names_no_theme(text):
    assert puzzles.choose(report(text), None, []) is None


def test_the_drills_outrank_the_weakness_and_the_weakness_outranks_the_numbers():
    rates = {"punished_by": {"themes": {"pin": {"enrichment": 2.0, "drill": "x"}}}}
    weakness = {"title": "You miss forks", "detail": "", "try_this": ""}
    assert puzzles.choose(report("Solve skewers.", **weakness), rates, [])["theme"] == "skewer"
    assert puzzles.choose(report("Slow down.", **weakness), rates, [])["theme"] == "fork"
    assert puzzles.choose(report("Slow down."), rates, [])["theme"] == "pin"


def test_numbers_only_count_when_over_represented():
    rates = {"punished_by": {"themes": {"pin": {"enrichment": 1.0}}}}
    assert puzzles.choose(report(), rates, []) is None
    flips = [{"ending": "rook endgame"}, {"ending": None}]
    assert puzzles.choose(report(), rates, flips) == {"theme": "rookEndgame", "name": "Rook endgames"}


@pytest.fixture
def lichess(monkeypatch):
    calls = []

    async def fake(theme, count, difficulty):
        calls.append((theme, difficulty))
        broken = {"game": {"pgn": "e4"}, "puzzle": {"id": "x", "rating": 1, "solution": ["a1a8"]}}
        return [broken, MATE]

    monkeypatch.setattr(lichess_client, "get_puzzles", fake)
    return calls


def test_a_puzzle_arrives_with_its_positions_and_a_broken_one_is_dropped(client, lichess):
    [puzzle] = client.get("/puzzles/rookEndgame?rating=1500").json()
    start, end = puzzle["positions"]
    assert puzzle["id"] == "abc"
    assert start["move"] == "g8f6"
    assert list(start["mates"]) == ["h5f7"]
    assert chess.Board(end["fen"]).is_checkmate()
    assert start["mates"]["h5f7"] == end["fen"]
    assert lichess == [("rookEndgame", "harder")]


@pytest.mark.parametrize(
    "rating, difficulty",
    [
        (None, "normal"),
        (799, "easiest"),
        (800, "easier"),
        (1100, "normal"),
        (1400, "harder"),
        (1700, "hardest"),
    ],
)
def test_difficulty_aims_200_above_the_rating(rating, difficulty):
    assert puzzles._difficulty(rating) == difficulty


def test_an_unknown_theme_never_reaches_lichess(client, lichess):
    assert client.get("/puzzles/anything").status_code == 404
    assert lichess == []


def test_lichess_being_down_is_said_plainly(client, monkeypatch):
    async def down(*args):
        raise httpx.ConnectError("no")

    monkeypatch.setattr(lichess_client, "get_puzzles", down)
    response = client.get("/puzzles/fork")
    assert response.status_code == 502
    assert "Lichess" in response.json()["detail"]


def test_the_report_offers_puzzles_without_changing_what_the_model_is_asked(
    client, seed, with_api_key, stub_llm
):
    body = client.get(f"/feedback/report/{seed()}").json()
    assert "puzzles" in body
    assert "puzzles" not in stub_llm[0]["payload"]
