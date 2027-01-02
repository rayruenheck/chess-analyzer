"""Checks positions from Lichess puzzle games ahead of time, for practice to start on.

    python -m scripts.build_starters            all of them
    python -m scripts.build_starters endgame    more of one phase, added to the rest

Writes app/services/starter_questions.json. Run it again after changing RULE_VERSION:
questions from an older version are ignored. Set DB_PATH to a scratch file first, since
every question it checks is also stored there. Takes a few minutes.
"""

import asyncio
import json
import sys
from collections import Counter

import httpx

from app.clients.lichess import lichess_client
from app.db import close_db, init_db
from app.services import practice, puzzles
from app.services.stockfish import stockfish_engine

DIFFICULTIES = ("easiest", "easier", "normal", "harder", "hardest")
PHASES = ("opening", "middlegame", "endgame")
# Of each sort, for each phase and difficulty.
WANTED = 5
BATCHES = 2


async def collect(theme: str, difficulty: str) -> list[dict]:
    kept, have = [], Counter()

    async def check(type_: str, spot: dict) -> None:
        question = await practice.build(type_, spot)
        if question is None:
            return
        sort = (question["type"], question.get("hurts"))
        if question["phase"] == theme and have[sort] < WANTED:
            have[sort] += 1
            kept.append(question)

    sorts = 3 if theme == "endgame" else 2
    for _ in range(BATCHES):
        try:
            raws = await lichess_client.get_puzzles(theme, puzzles.BATCH, difficulty)
        except httpx.HTTPError as exc:
            print(f"{theme} {difficulty}: {type(exc).__name__}")
            break
        for start in range(0, len(raws), 4):
            if len(have) == sorts and min(have.values()) >= WANTED:
                return kept
            jobs = []
            for raw in raws[start : start + 4]:
                spots = practice.puzzle_spots(raw, theme)
                jobs += [check("reply", s) for s in spots["hurts"] + spots["calm"][:2]]
                if theme == "endgame":
                    jobs += [check("endgame", s) for s in spots["endgame"][:1]]
            await asyncio.gather(*jobs)
    return kept


async def main() -> None:
    only = sys.argv[1:]
    found = dict(practice.starters()) if only else {}
    practice.starters = dict
    await init_db()
    for theme in only or PHASES:
        for difficulty in DIFFICULTIES:
            batch = await collect(theme, difficulty)
            found |= {q["id"]: q for q in batch}
            print(f"{theme} {difficulty}: {len(batch)}", flush=True)
            # One question a line, so that a rebuild can be read as a diff.
            lines = ",\n".join(json.dumps(found[id_], separators=(",", ":")) for id_ in sorted(found))
            practice.STARTERS.write_text(f"[\n{lines}\n]\n", "utf-8", newline="\n")
    await stockfish_engine.close()
    await lichess_client.close()
    await close_db()


if __name__ == "__main__":
    asyncio.run(main())
