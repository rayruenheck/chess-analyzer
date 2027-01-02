import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.clients.chesscom import chesscom_client
from app.clients.lichess import lichess_client
from app.clients.lichess_explorer import lichess_explorer_client
from app.clients.lichess_tablebase import lichess_tablebase_client
from app.config import settings
from app.db import close_db, init_db
from app.routers import (
    analysis,
    auth,
    chesscom,
    explorer,
    feedback,
    games,
    jobs,
    lichess,
    puzzles,
    questions,
)
from app.services import reports
from app.services.analysis_queue import analysis_queue
from app.services.stockfish import stockfish_engine


logger = logging.getLogger(__name__)


def check_hosting() -> None:
    """Refuses to start in a way that would quietly lose people's data."""
    if not settings.railway_project_id:
        return
    if not (settings.turso_database_url and settings.turso_auth_token):
        raise RuntimeError(
            "Set TURSO_DATABASE_URL and TURSO_AUTH_TOKEN. Without them everything is "
            "saved inside the container and lost on the next deploy."
        )
    if not settings.key_encryption_secret:
        logger.warning("KEY_ENCRYPTION_SECRET is not set, so nobody can save a Claude key.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    check_hosting()
    await init_db()
    await analysis_queue.start()
    yield
    await analysis_queue.stop()
    await reports.stop()
    await lichess_client.close()
    await chesscom_client.close()
    await lichess_explorer_client.close()
    await lichess_tablebase_client.close()
    await stockfish_engine.close()
    await close_db()


app = FastAPI(title="Chess Analyzer", lifespan=lifespan)


def local_only() -> None:
    """Hides the raw engine and platform routes on a public site.

    The page does not use them. Open to anyone, they would be a free chess engine and
    a proxy spending this server's Lichess token.
    """
    if settings.hosted:
        raise HTTPException(status_code=404, detail="Not Found")


app.include_router(auth.router)
app.include_router(jobs.router)
app.include_router(feedback.router)
app.include_router(puzzles.router)
app.include_router(questions.router)
for raw in (lichess, chesscom, explorer, games, analysis):
    app.include_router(raw.router, dependencies=[Depends(local_only)])


@app.get("/health")
async def health():
    return {"status": "ok"}


STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(STATIC_DIR / "index.html")
