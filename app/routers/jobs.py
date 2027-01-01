from enum import Enum

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.routers.auth import requester
from app.services import jobs
from app.services.analysis_queue import AlreadyActive, QueueFull, analysis_queue

router = APIRouter(prefix="/jobs", tags=["jobs"])


class Platform(str, Enum):
    lichess = "lichess"
    chesscom = "chesscom"


class AnalyzeJobRequest(BaseModel):
    platform: Platform
    username: str = Field(min_length=1, max_length=50)
    max_games: int = Field(default=20, ge=1, le=100)


@router.post("/analyze")
async def create_analyze_job(request: AnalyzeJobRequest, owner: str = Depends(requester)):
    """Joins the analysis line. One at a time per person; asking twice joins once."""
    try:
        job_id = await analysis_queue.submit(
            owner, request.platform.value, request.username, request.max_games
        )
    except AlreadyActive as exc:
        raise HTTPException(
            status_code=409, detail={"message": str(exc), "job_id": exc.job_id}
        ) from exc
    except QueueFull as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    return {"job_id": job_id, "status": "queued"}


@router.get("/{job_id}")
async def get_job_status(job_id: str):
    job = await jobs.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] == "queued":
        job["queue_position"] = await jobs.queue_position(job_id)
    return job
