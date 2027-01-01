"""Playing on from a position in a game."""

import sqlite3

import pytest

from app.config import settings
from app.services.stockfish import stockfish_engine
from tests.conftest import AFTER_NF3


@pytest.fixture
def engine(monkeypatch):
    """A canned evaluation, recording which positions were asked about."""
    asked = []

    async def analyze(fen, depth=None, time_limit=None):
        asked.append(fen)
        return {
            "fen": fen, "depth": depth, "best_move": "a7a6",
            "principal_variation": ["a7a6"], "score_cp": 40, "mate_in": None,
        }

    monkeypatch.setattr(stockfish_engine, "analyze_fen", analyze)
    return asked


def play(client, job_id, ply, *moves):
    return client.post(f"/feedback/game/{job_id}-g0/play", json={"ply": ply, "moves": moves})


def set_position(fen):
    with sqlite3.connect(settings.db_path) as db:
        db.execute("UPDATE game_plies SET fen_after = ? WHERE ply = 3", (fen,))
    db.close()


def test_a_different_move_is_played_and_evaluated(client, seed, engine):
    body = play(client, seed(), 2, "f1c4", "g8f6").json()
    assert body["san"] == ["Bc4", "Nf6"]
    assert body["fen"].split()[1] == "w"
    assert (body["score_cp"], body["best_move"]) == (40, "a7a6")
    assert engine == [body["fen"]]


def test_a_position_already_in_the_game_does_not_start_the_engine(client, seed, engine):
    body = play(client, seed(), 2, "g1f3").json()
    assert body["fen"] == AFTER_NF3
    assert body["score_cp"] == -100
    assert engine == []


def test_the_start_of_the_game_can_be_played_from(client, seed, engine):
    assert play(client, seed(), 0, "d2d4").json()["san"] == ["d4"]


@pytest.mark.parametrize("move", ["e1e3", "e7e5", "e4e4", "nonsense"])
def test_an_illegal_move_is_refused(client, seed, engine, move):
    response = play(client, seed(), 2, move)
    assert response.status_code == 400
    assert response.json()["detail"] == "That move isn't allowed here."
    assert engine == []


def test_unknown_games_and_moves_are_not_found(client, seed, engine):
    job_id = seed()
    assert play(client, "nobody", 0, "e2e4").status_code == 404
    assert play(client, job_id, 99, "e2e4").status_code == 404
    assert play(client, job_id, -1, "e2e4").status_code == 422


def test_a_pawn_becomes_a_queen(client, seed, engine):
    job_id = seed()
    set_position("8/P6k/8/8/8/8/7K/8 w - -")
    body = play(client, job_id, 3, "a7a8").json()
    assert body["moves"] == ["a7a8q"]
    assert body["san"] == ["a8=Q"]


def test_checkmate_names_the_winner_without_the_engine(client, seed, engine):
    job_id = seed()
    set_position("6k1/5ppp/8/8/8/8/8/R6K w - -")
    body = play(client, job_id, 3, "a1a8").json()
    assert (body["over"], body["winner"], body["check"]) == ("checkmate", "white", True)
    assert engine == []


def test_stalemate_is_a_draw(client, seed, engine):
    job_id = seed()
    set_position("7k/8/8/6Q1/8/8/8/K7 w - -")
    body = play(client, job_id, 3, "g5g6").json()
    assert (body["over"], body["winner"], body["score_cp"]) == ("draw", None, 0)
