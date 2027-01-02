"""Practice: rounds of questions and their grading.

Every position here comes from a stored game or from Lichess, never from the caller, so
the public site is not a free chess engine.
"""

from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.routers.auth import current_user
from app.routers.feedback import job_or_saved
from app.services import accounts, practice

router = APIRouter(prefix="/questions", tags=["questions"])


class RoundRequest(BaseModel):
    job_id: str | None = None
    focus: Literal["mixed", "opening", "middlegame", "endgame"] = "mixed"
    # What this browser has already been asked, which is all there is to go on for a guest.
    seen: list[str] = Field(default=[], max_length=500)


class AnswerRequest(BaseModel):
    step: Literal["see", "remember", "choose"]
    # A move like "e2e4", a square, a word, or null for "nothing serious".
    answer: str | None = Field(default=None, max_length=10)
    # How the first step went, for wording the later ones. Nothing is scored from it.
    see: str | None = Field(default=None, max_length=20)
    ms: int | None = Field(default=None, ge=0, le=86_400_000)


class FlagRequest(BaseModel):
    answer: str | None = Field(default=None, max_length=10)
    reason: str | None = Field(default=None, max_length=500)


async def _question(question_id: str) -> dict:
    question = await practice.load(question_id)
    if question is None:
        raise HTTPException(status_code=404, detail="That question is gone. Start a new round.")
    return question


@router.post("/round")
async def start_round(body: RoundRequest, request: Request):
    """Five questions, without their answers."""
    job_id = await job_or_saved(body.job_id, request) if body.job_id else None
    found = await practice.round_of(job_id, await current_user(request), body.focus, body.seen)
    if not found:
        raise HTTPException(
            status_code=502,
            detail="No questions are ready right now. Try again in a minute.",
        )
    return {"questions": [practice.public(question) for question in found]}


@router.get("/progress")
async def get_progress(request: Request):
    player = await current_user(request)
    if player is None:
        raise HTTPException(status_code=401, detail="Log in to keep track of your answers.")
    return await practice.progress(player, await accounts.linked_accounts(player))


@router.post("/{question_id}/answer")
async def answer(question_id: str, body: AnswerRequest, request: Request):
    """Grades a step. Saved for logged-in players; a guest's answer is graded and forgotten."""
    question = await _question(question_id)
    player = await current_user(request)
    if body.step == "remember":
        if body.answer not in ("yes", "no", "unsure"):
            raise HTTPException(status_code=400, detail="Answer yes, no or unsure.")
        await practice.record(player, question_id, "remember", body.answer, None, body.ms)
        return {"saved": player is not None}
    try:
        graded = await practice.answer(question, body.step, body.answer, see=body.see)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await practice.record(
        player, question_id, body.step, body.answer, graded["result"], body.ms
    )
    return graded | {"saved": player is not None}


@router.post("/{question_id}/flag")
async def flag(question_id: str, body: FlagRequest, request: Request):
    """"This answer is wrong"."""
    await _question(question_id)
    await practice.flag(await current_user(request), question_id, body.answer, body.reason)
    return {"flagged": True}
