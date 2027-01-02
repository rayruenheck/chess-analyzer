"""Builds questions from a player's real games and prints them to be judged by hand.

    python -m scripts.try_questions chesscom NAME --games 40 --skip 40 --questions 50

Nothing is saved to the app's database. `--json FILE` keeps the questions, so a later
change to the rules can be compared with them.

Every move gets a quick look at a lower depth first, only to choose which ones are
worth the full depth. What is printed always comes from the full depth.
"""

import argparse
import asyncio
import io
import json
import random
import time
from collections import Counter

import chess
import chess.pgn

from app.services.games import get_game_history
from app.services.questions import chance, question_for_move
from app.services.stockfish import stockfish_engine

SCAN_DEPTH = 12
FULL_DEPTH = 18
# A little under the 10 points that make a mistake, since the quick look is less exact.
SCAN_MIN_COST = 8.0
SPEEDS = ("blitz", "rapid", "classical")


def own_moves(game, username: str) -> list[dict]:
    """The player's own moves, with the position before each."""
    parsed = chess.pgn.read_game(io.StringIO(game.pgn or ""))
    if parsed is None or parsed.headers.get("Variant", "Standard") not in ("Standard", "Chess"):
        return []
    me = (game.white_username or "").lower() == username.lower()
    board = parsed.board()
    nodes = list(parsed.mainline())
    moves = []
    for index, node in enumerate(nodes):
        if board.turn == me:
            moves.append(
                {
                    "url": game.url,
                    "speed": game.speed,
                    "date": (game.played_at or "")[:10],
                    "fen": board.fen(),
                    "uci": node.move.uci(),
                    "number": board.fullmove_number,
                    "actual_reply": nodes[index + 1].san() if index + 1 < len(nodes) else None,
                }
            )
        board.push(node.move)
    return moves


async def scan(move: dict) -> dict:
    """Roughly what the move cost, from one short search on each side of it."""
    before = chess.Board(move["fen"])
    after = before.copy(stack=False)
    after.push_uci(move["uci"])
    if after.is_game_over():
        return {**move, "cost": None}
    now, then = await asyncio.gather(
        stockfish_engine.analyse_lines(move["fen"], SCAN_DEPTH),
        stockfish_engine.analyse_lines(after.fen(), SCAN_DEPTH),
    )
    cost = chance(now[0], before.turn) - chance(then[0], before.turn)
    return {**move, "cost": 0.0 if now[0]["pv"][0] == move["uci"] else cost}


async def build(move: dict) -> dict:
    question = await question_for_move(move["fen"], move["uci"], move["number"], FULL_DEPTH)
    return {**move, "question": question}


def choose(built: list[dict], wanted: int, rng: random.Random) -> list[dict]:
    """Half with a reply that hurts and half without, spread over the games."""
    chosen = []
    for hurts in (True, False):
        # Keyed by position, since the same opening comes up in many games.
        pool = list(
            {
                item["question"]["fen"]: item
                for item in built
                if item["question"].get("hurts") is hurts
            }.values()
        )
        rng.shuffle(pool)
        used: Counter = Counter()
        turns = []
        for item in pool:
            turns.append((used[item["url"]], len(turns), item))
            used[item["url"]] += 1
        turns.sort(key=lambda turn: turn[:2])
        chosen += [item for _, _, item in turns[: wanted // 2]]
    rng.shuffle(chosen)
    return chosen


def show(number: int, item: dict) -> None:
    question = item["question"]
    best = question["best_reply"]
    side = "White" if chess.Board(question["fen_before"]).turn else "Black"
    print(f"\n{number}. {question['phase']}, {item['speed']}, {item['date']}, you were {side}")
    print(f"   {question['fen']}")
    print(f"   You played {question['played_san']}. What does your opponent play now?")
    answer = best["san"] if question["hurts"] else "nothing serious"
    print(f"   Answer: {answer} ({question['kind']}), costs {best['cost']:.0f} points")
    print(f"   Line: {question['line_san']}")
    print(f"   Better: {question['better_san']}. Actually played: {item['actual_reply']}")
    print(f"   {item['url']}")


async def main(args: argparse.Namespace) -> None:
    started = time.monotonic()
    rng = random.Random(args.seed)
    fetched = await get_game_history(args.platform, args.username, args.fetch)
    games = [g for g in fetched if g.rated and g.speed in SPEEDS][args.skip :][: args.games]
    moves = [move for game in games for move in own_moves(game, args.username)]
    print(f"{len(games)} games, {len(moves)} moves of your own")

    try:
        scanned = [m for m in await asyncio.gather(*map(scan, moves)) if m["cost"] is not None]
        bad = [m for m in scanned if m["cost"] >= SCAN_MIN_COST]
        good = [m for m in scanned if m["cost"] < 3.0]
        rng.shuffle(bad)
        bad = bad[: args.limit]
        good = rng.sample(good, min(len(good), len(bad)))
        print(f"{len(bad)} costly moves and {len(good)} good ones get the full depth", flush=True)
        built = await asyncio.gather(*map(build, bad + good))
    finally:
        await stockfish_engine.close()

    for name, group in (("costly moves", built[: len(bad)]), ("good moves", built[len(bad) :])):
        found = Counter(
            item["question"].get("kind") or f"skipped, {item['question']['skip']}"
            for item in group
        )
        shares = ", ".join(f"{kind} {n} ({100 * n / len(group):.0f}%)" for kind, n in found.most_common())
        print(f"{name}: {shares}")

    chosen = choose(built, args.questions, rng)
    for number, item in enumerate(chosen, 1):
        show(number, item)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as out:
            json.dump({"chosen": chosen, "built": built}, out)
    print(f"\n{len(chosen)} questions in {time.monotonic() - started:.0f} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("platform", choices=("chesscom", "lichess"))
    parser.add_argument("username")
    parser.add_argument("--games", type=int, default=25, help="how many games to use")
    parser.add_argument("--skip", type=int, default=0, help="leave out this many of the newest")
    parser.add_argument("--fetch", type=int, default=100, help="how many games to download first")
    parser.add_argument("--questions", type=int, default=20, help="how many to print")
    parser.add_argument("--limit", type=int, default=150, help="most costly moves to look at fully")
    parser.add_argument("--seed", type=int, default=1, help="same number, same choice of questions")
    parser.add_argument("--json", help="also write the questions to this file")
    asyncio.run(main(parser.parse_args()))
