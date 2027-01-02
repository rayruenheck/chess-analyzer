"""What the coach report says about how much its claims rest on."""

from app.services import facts, feedback, practice
from app.services.feedback import _threat_base_rate

RATE = {"id": "F1", "statement": "overall blunder rate", "value": 4.0, "n": 412, "sufficient": True}
THIN = {"id": "F2", "statement": "score in Sicilian as white", "value": 0, "n": 2, "sufficient": False}


def test_a_claim_shows_its_thinnest_sample():
    assert facts.basis(["F1", "[F2]"], [RATE, THIN], 20) == {"sample": "2 games", "early": False}
    assert facts.basis(["[F1]"], [RATE, THIN], 20) == {"sample": "412 moves", "early": False}


def test_a_claim_is_an_early_guess_without_enough_behind_it():
    assert facts.basis(["F2"], [RATE, THIN], 20)["early"]
    assert facts.basis(["F1"], [RATE], 9)["early"]
    assert facts.basis(["[G3#47]"], [RATE], 20) == {"sample": None, "early": True}


async def test_threats_before_mistakes_are_set_beside_threats_before_good_moves(monkeypatch):
    async def threatened(spot):
        # Ply 1 to 20 are the mistakes. One position could not be asked about.
        if spot["ply"] == 1:
            return None
        return spot["ply"] % 2 == 0

    monkeypatch.setattr(practice, "threatened", threatened)
    move = {"game_id": "g", "fen_before": "", "played_uci": "", "move_number": 9}
    moves = [move | {"ply": p, "severity": "blunder", "win_prob_lost": 30} for p in range(1, 5)]
    moves += [move | {"ply": p, "severity": "ok"} for p in (11, 12)]
    found = await _threat_base_rate(moves, [{"game_id": "g"}])
    assert found == {
        "mistakes": {"threatened": 2, "of": 3},
        "good_moves": {"threatened": 1, "of": 2},
    }
    assert await _threat_base_rate(moves[:4], [{"game_id": "g"}]) is None


async def test_a_position_with_nothing_to_ask_about_counts_as_no_threat(monkeypatch):
    async def build(type_, spot):
        return None

    async def stored(ids):
        return {id_: {"skip": reason} for id_ in ids}

    monkeypatch.setattr(practice, "build", build)
    monkeypatch.setattr(practice, "_load_many", stored)
    reason = "nothing_to_weigh"
    assert await practice.threatened({"source": "g", "ply": 1}) is False
    reason = "in_check"
    assert await practice.threatened({"source": "g", "ply": 1}) is None


async def test_moves_from_decided_games_and_the_opponents_are_left_out(monkeypatch):
    start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    row = {"fen_before": start, "mate_in_before": None}

    async def list_games(job_id):
        return [{"game_id": "g", "analyzed": True, "speed": "rapid", "user_color": "white"}]

    async def load_plies(game_id, depth):
        return [row | {"ply": 1, "score_cp_before": 0}, row | {"ply": 3, "score_cp_before": 1500},
                row | {"ply": 5, "score_cp_before": None}]

    async def compare(moves, games):
        return [move["ply"] for move in moves]

    monkeypatch.setattr(feedback, "list_games", list_games)
    monkeypatch.setattr(feedback, "_load_plies", load_plies)
    monkeypatch.setattr(feedback, "_annotate", lambda ply, game: ply | {"side_to_move": "white"})
    monkeypatch.setattr(feedback, "_threat_base_rate", compare)
    assert await feedback.threat_base_rate("job") == [1]
    assert await feedback.threat_base_rate("job", "blitz") == []
