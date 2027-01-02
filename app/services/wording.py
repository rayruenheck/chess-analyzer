"""Every sentence the question flow shows, built from facts the engine already decided.

Kept in one place so the wording can change without touching rules or saved answers.
"""

import chess

from app.services import motifs

NAMES = {
    chess.PAWN: "pawn",
    chess.KNIGHT: "knight",
    chess.BISHOP: "bishop",
    chess.ROOK: "rook",
    chess.QUEEN: "queen",
    chess.KING: "king",
}

# Patterns progress is counted by. Pins and skewers are left out: the detector also finds
# ones that were on the board already, so they would name the wrong lesson.
THEMES = {
    motifs.MATE: "Checkmate threats",
    motifs.FORK: "Forks",
    motifs.HANGING_PIECE: "Undefended pieces",
    motifs.DISCOVERED_ATTACK: "Discovered attacks",
    motifs.PROMOTION: "Pawns about to queen",
    "capture": "Captures and trades",
    "check": "Checks",
    "quiet": "Quiet moves",
}

TITLES = {
    "right": "Right",
    "also_strong": "Also strong",
    "partly": "That hurts, but there's worse",
    "good_idea": "Good idea, but there's something stronger",
    "harmless": "A fair move, but it doesn't hurt",
    "false_alarm": "False alarm",
    "attacked": "Attacked, but you get it back",
    "wrong": "Not this time",
    "missed": "There was something",
    "playable": "Playable, but there's better",
    "risky": "Risky, but it can work at your level",
    "good": "That works",
    "bad": "That doesn't hold",
    "shown": "Here's a better move",
}

CUES = {
    "forcing": "If I've picked a move, then I check their checks and captures before I play it.",
    "quiet": "If they have no good capture, then I ask where their next piece wants to go.",
    "calculating": "If my move looks safe, then I picture their best reply to it as well.",
    "habit": "If I'm about to move, then I stop for one look at their replies.",
    "false_alarm": "If a move looks scary, then I check that it really wins something.",
    "opening": "If I don't know the next move, then I bring out a piece or get my king safe.",
    "endgame": "If pieces are about to come off, then I ask who wins what's left.",
}

GUESSES = {
    "seeing": ("Seeing", "The reply was hard to spot."),
    "calculating": ("Calculating", "You spotted it, but the answer didn't hold up."),
    "habit": ("Habit or time", "You can find it here, but it didn't happen in the game."),
}


def theme_of(fen: str, uci: str) -> str:
    """The one pattern an opponent's move is filed under."""
    found = motifs.tag(fen, uci)
    board = chess.Board(fen)
    move = chess.Move.from_uci(uci)
    for theme in THEMES:
        if theme in found:
            return theme
    if board.is_capture(move):
        return "capture"
    return "check" if board.gives_check(move) else "quiet"


def worth(points: int) -> str:
    if points <= 1:
        return "a pawn"
    if points == 2:
        return "about two pawns' worth"
    if points == 3:
        return "about a piece"
    if points == 4:
        return "about a piece and a pawn"
    if points <= 6:
        return "about a rook"
    return "about a queen" if points >= 8 else "more than a rook"


def _join(words: list[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def _target(board: chess.Board, move: chess.Move) -> str:
    return "pawn" if board.is_en_passant(move) else NAMES[board.piece_type_at(move.to_square)]


def _forked(board: chess.Board, move: chess.Move) -> list[str]:
    hit = sorted(motifs.fork_targets(board, move), reverse=True)
    return [NAMES[piece] for piece in dict.fromkeys(hit)][:2]


def reply_reason(question: dict) -> str:
    """Why the opponent's best reply hurts, and where the chance came from."""
    board = chess.Board(question["fen"])
    best = question["best_reply"]
    move = chess.Move.from_uci(best["uci"])
    san, me = best["san"], not board.turn
    after = board.copy(stack=False)
    after.push(move)
    lost = f"You end up {worth(best['points'])} down." if best["points"] > 0 else ""

    if after.is_checkmate():
        what = f"{san} is checkmate."
    elif best["mate"]:
        what = f"{san} leads to checkmate."
    elif board.is_capture(move):
        taken = _target(board, move)
        loose = not board.is_en_passant(move) and not board.attackers(me, move.to_square)
        what = f"{san} takes your {taken}" + (
            ", and nothing defends it." if loose else f". {lost}"
        )
    else:
        forked = _forked(board, move) if motifs.FORK in motifs.tag(question["fen"], best["uci"]) else []
        if len(forked) == 2:
            what = f"{san} attacks your {_join(forked)} at the same time. {lost}"
        elif any(len(uci) == 5 for uci in best_line(question)):
            what = f"After {san} you can't stop a pawn from promoting."
        else:
            what = f"After {san} you can't save everything. {lost}"
    return f"{what.strip()} {_origin(question, board, move)}".strip()


def best_line(question: dict) -> list[str]:
    """The opponent's own moves in the line behind their best reply."""
    return (question["best_reply"].get("line") or [])[::2]


def _origin(question: dict, board: chess.Board, move: chess.Move) -> str:
    played = question["played_san"]
    if question["kind"] == "ignored":
        return f"That was already threatened before you played {played}."
    before = chess.Board(question["fen_before"])
    mine = chess.Move.from_uci(question["played_uci"])
    me = before.turn
    if board.is_capture(move) and not board.is_en_passant(move):
        if move.to_square == mine.to_square:
            return f"{played} put it on a square they attack."
        was, now = (len(b.attackers(me, move.to_square)) for b in (before, board))
        if now < was:
            return f"{played} took away a defender."
    return f"{played} is what allowed it."


def calm_reason(question: dict) -> str:
    """Why nothing was wrong."""
    best = question["best_reply"]["san"]
    text = f"Their best move is {best}, and it doesn't cost you anything serious."
    if question["kind"] == "handled" and question["threats"][0]["san"] != best:
        text += f" {question['played_san']} dealt with the threat of {question['threats'][0]['san']}."
    return text


def see_text(question: dict, result: str, reply: dict | None) -> str:
    """The sentence under a "What does your opponent play now?" result."""
    if not question["hurts"]:
        if result == "false_alarm":
            return f"{reply['san']} doesn't work for them. {calm_reason(question)}"
        if result == "harmless" and reply["uci"] != question["best_reply"]["uci"]:
            return f"{reply['san']} is playable for them. {calm_reason(question)}"
        return calm_reason(question)
    best = question["best_reply"]["san"]
    lead = {
        "also_strong": f"{reply['san']} hurts too. The clearest one is {best}." if reply else "",
        "partly": f"{reply['san']} does cost you, but {best} costs more." if reply else "",
        "good_idea": f"{reply['san']} gives you some trouble, but {best} is stronger." if reply else "",
        "wrong": f"{reply['san']} doesn't hurt much. {best} does." if reply else "",
    }.get(result, "")
    return f"{lead} {reply_reason(question)}".strip()


def threat_text(question: dict, result: str) -> str:
    threats = question["threats"]
    if not threats:
        return {
            "attacked": "It's attacked, but you can get it back, so it isn't a real threat.",
            "wrong": "Nothing there wins anything for them. This was a quiet moment.",
        }.get(result, "Right now they aren't threatening to win anything.")
    threat = threats[0]
    what = (
        "checkmate" if threat["mate"] else f"to win {worth(threat['points'])}"
    )
    text = f"They're threatening {threat['san']}, {what}."
    if result == "attacked":
        text = f"That piece is attacked, but you can get it back. {text}"
    return text


def tried_text(tried: dict) -> str:
    """What happens after a move the player chose."""
    if tried["best"]:
        return f"{tried['san']} is the best move here."
    reply = tried["reply_san"]
    if tried["result"] == "good":
        return f"{tried['san']} holds up." + (f" Their best reply is {reply}, and you're fine." if reply else "")
    lost = f" and you end up {worth(tried['points_lost'])} down" if tried["points_lost"] else ""
    if tried["result"] == "playable":
        return f"{tried['san']} is playable, but after {reply} you're a little worse off."
    return f"{tried['san']} runs into {reply}{lost}." if reply else f"{tried['san']} doesn't work."


def opening_text(question: dict, result: str, tried: dict) -> str:
    text = tried_text(tried)
    crowd = next((m for m in question["popular"] if m["san"] == tried["san"]), None)
    if result == "risky":
        text = (
            f"The computer doesn't like {tried['san']}, but players around your level score "
            f"{crowd['score']:.0f}% with it."
        )
    elif crowd:
        text += f" About {crowd['share']}% of players around your level choose it."
    if not tried["best"] and result != "right":
        text += f" The computer's choice is {question['better_san']}."
    if question["played_uci"] == tried["uci"]:
        text += " It's also what you played in the game."
    else:
        text += f" In the game you played {question['played_san']}."
    return text


RESULT_WORDS = {"win": "a win", "draw": "a draw", "loss": "a loss"}


def endgame_text(question: dict, answer: str) -> str:
    truth = RESULT_WORDS[question["kind"]]
    text = f"With best play this is {truth} for you."
    ending = question["ending"] or ""
    if ending.endswith("endgame"):
        text += f" It's a {ending}."
    if question["has_choice"]:
        keeps = sum(1 for result in question["after"].values() if result == question["kind"])
        text += f" {'Only ' if keeps <= 2 else ''}{keeps} of your {len(question['after'])} moves keep{'s' if keeps == 1 else ''} it that way."
    return text


def keep_text(question: dict, san: str, outcome: str, keeps: list[str]) -> str:
    """How a move in an endgame changed the result, or didn't."""
    if outcome == question["kind"]:
        return f"{san} keeps {RESULT_WORDS[outcome].replace('a ', 'the ')}."
    others = _join(keeps[:3]) if keeps else ""
    return (
        f"{san} turns {RESULT_WORDS[question['kind']]} into {RESULT_WORDS[outcome]}. "
        f"{'Only ' if len(keeps) == 1 else ''}{others} {'keeps' if len(keeps) == 1 else 'keep'} it."
    )


def cue_for(question: dict, result: str, guess: str | None = None) -> str | None:
    """One line to take into the next game. None when there is nothing to fix."""
    if question["type"] in ("opening", "endgame"):
        return CUES[question["type"]] if result not in ("right", "good") else None
    if guess in ("calculating", "habit"):
        return CUES[guess]
    if result == "false_alarm":
        return CUES["false_alarm"]
    if result in ("missed", "wrong", "partly", "good_idea"):
        quiet = question["type"] == "reply" and not question["best_reply"]["forcing"]
        return CUES["quiet" if quiet and question["hurts"] else "forcing"]
    return None


def guess_from(see: str | None, choose: str | None, played_in_game: bool) -> str | None:
    """Where the thinking broke, as a guess. None when the answers don't point anywhere."""
    if see in ("wrong", "missed"):
        return "seeing"
    if see in ("right", "also_strong"):
        if choose == "bad":
            return "calculating"
        if choose == "good" and played_in_game:
            return "habit"
    return None
