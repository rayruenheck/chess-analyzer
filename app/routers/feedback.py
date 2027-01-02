import asyncio

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.routers.auth import current_user
from app.services import accounts, api_keys, feedback, play, reports
from app.services.feedback import AnalysisIncomplete
from app.services.jobs import LIBRARY_PREFIX, library_id
from app.services.llm import LLMUnavailable

router = APIRouter(prefix="/feedback", tags=["feedback"])


SAVED_PREFIX = "saved:"


async def job_or_saved(job_id: str, request: Request) -> str:
    """Lets "saved:lichess" stand in for a job: the caller's own saved games."""
    if job_id.startswith(LIBRARY_PREFIX):
        raise HTTPException(status_code=404, detail="No such job.")
    if not job_id.startswith(SAVED_PREFIX):
        return job_id

    user_id = await current_user(request)
    if user_id is None:
        raise HTTPException(status_code=401, detail="Log in to see your saved games.")
    platform = job_id[len(SAVED_PREFIX):]
    username = (await accounts.linked_accounts(user_id)).get(platform)
    if username is None:
        raise HTTPException(status_code=404, detail="That account isn't linked.")
    return library_id(platform, username)


async def claude_key(request: Request) -> str | None:
    """The key the caller's coaching is billed to. None still allows cached answers."""
    return await api_keys.for_user(await current_user(request))


async def claude_key_if_asked(
    saved_only: bool = False, api_key: str | None = Depends(claude_key)
) -> str | None:
    """With ?saved_only=true, the key is withheld: an answer already paid for comes back,
    and anything else is a 503 instead of a charge."""
    return None if saved_only else api_key


class MoveFeedbackRequest(BaseModel):
    fen: str
    move: str
    depth: int | None = Field(default=None, ge=1, le=24)
    rating: int | None = None
    refresh: bool = False


class PlayRequest(BaseModel):
    ply: int = Field(ge=0)
    moves: list[str] = Field(min_length=1, max_length=200)


def _unavailable(exc: LLMUnavailable) -> HTTPException:
    return HTTPException(status_code=503, detail=str(exc))


def _upstream(exc: RuntimeError) -> HTTPException:
    """502 for a model-side failure (refusal, truncation, unparseable output).

    These carry an actionable message, so they are surfaced to the caller rather
    than left to become an opaque 500 with a traceback in the server log.
    """
    return HTTPException(status_code=502, detail=str(exc))


@router.get("/games/{job_id}")
async def list_analyzed_games(job_id: str = Depends(job_or_saved)):
    """The games a job analyzed, with the colour the player had. Drives the UI list."""
    return await feedback.list_games(job_id)


@router.get("/game/{game_id}/moves")
async def game_moves(game_id: str, depth: int | None = None):
    """Full move list with evaluations. Pure engine data -- costs nothing to call."""
    try:
        return await feedback.game_moves(game_id, depth)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/game/{game_id}/play")
async def play_on(game_id: str, request: PlayRequest):
    """Plays other moves from a position in the game. Engine only -- no model call."""
    try:
        return await play.play(game_id, request.ply, request.moves)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/move")
async def explain_move(
    request: MoveFeedbackRequest, api_key: str | None = Depends(claude_key)
):
    """Explains one move. Analyzes the position with Stockfish first if needed."""
    try:
        return await feedback.explain_move(
            request.fen, request.move, request.depth, request.rating, request.refresh, api_key
        )
    except LLMUnavailable as exc:
        raise _unavailable(exc) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise _upstream(exc) from exc


@router.get("/game/{game_id}")
async def explain_game(
    game_id: str,
    depth: int | None = None,
    refresh: bool = False,
    api_key: str | None = Depends(claude_key_if_asked),
):
    """Reviews one already-analyzed game."""
    try:
        return await feedback.explain_game(game_id, depth, refresh, api_key)
    except LLMUnavailable as exc:
        raise _unavailable(exc) from exc
    except AnalysisIncomplete as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise _upstream(exc) from exc


@router.get("/openings/{job_id}")
async def list_openings(job_id: str = Depends(job_or_saved)):
    """Opening families in a job with the player's score in each. No model call."""
    return await feedback.list_openings(job_id)


@router.get("/opening/{job_id}")
async def coach_opening(
    name: str,
    job_id: str = Depends(job_or_saved),
    colour: str | None = None,
    depth: int | None = None,
    refresh: bool = False,
    api_key: str | None = Depends(claude_key),
):
    """Coaches one opening: what it aims for, and whether the player got there.

    `name` is an opening family as returned by /feedback/openings/{job_id}.
    """
    try:
        return await feedback.coach_opening(
            job_id, name, colour, depth, refresh, api_key
        )
    except LLMUnavailable as exc:
        raise _unavailable(exc) from exc
    except AnalysisIncomplete as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise _upstream(exc) from exc


@router.get("/threats/{job_id}")
async def threat_base_rate(job_id: str = Depends(job_or_saved), speed: str | None = None):
    """How often a threat stood before the worst moves and before good ones. Engine only.

    Null when there are too few games to compare.
    """
    return await feedback.threat_base_rate(job_id, speed)


async def _collect(report: asyncio.Task) -> dict:
    try:
        # Shielded: the reader leaving must not stop a report others may be waiting for.
        return await asyncio.shield(report)
    except LLMUnavailable as exc:
        raise _unavailable(exc) from exc
    except AnalysisIncomplete as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise _upstream(exc) from exc


@router.get("/report/{job_id}")
async def player_report(
    job_id: str = Depends(job_or_saved),
    depth: int | None = None,
    refresh: bool = False,
    speed: str | None = None,
    api_key: str | None = Depends(claude_key),
):
    """The cross-game coaching report for a finished analysis job.

    `speed` narrows it to one time control (bullet/blitz/rapid/classical/daily).
    Waits for the whole report; POST to this path instead to have it written in the
    background.
    """
    return await _collect(
        reports.get(reports.start(job_id, depth, refresh, speed, api_key))
    )


@router.post("/report/{job_id}", status_code=202)
async def start_report(
    job_id: str = Depends(job_or_saved),
    depth: int | None = None,
    refresh: bool = False,
    speed: str | None = None,
    api_key: str | None = Depends(claude_key_if_asked),
):
    """Starts the report in the background, or joins it if it is already being written."""
    return {"report_id": reports.start(job_id, depth, refresh, speed, api_key)}


@router.get("/reports/{report_id}")
async def collect_report(report_id: str):
    """A report started in the background: {"status": "running"}, or the report itself."""
    report = reports.get(report_id)
    if report is None:
        raise HTTPException(
            status_code=404,
            detail="The server restarted before this report was finished. Open it again to retry.",
        )
    if not report.done():
        return {"status": "running"}
    return {"status": "done", "report": await _collect(report)}
