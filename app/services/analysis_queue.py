"""The line analyses wait in.

Every analysis shares one pool of engines, so running them all at once only makes
everyone's slow. A few run at a time and the rest wait, oldest first.

The line is the `jobs` table itself, so it survives a restart: whatever was running
is put back and picks up where it left off, skipping games already finished. This
assumes one server process per database; two would both resume the same jobs.
"""

import asyncio
import logging

from app.config import settings
from app.db import get_db
from app.services import jobs

logger = logging.getLogger(__name__)

# A job that keeps being interrupted may be what is taking the server down.
MAX_ATTEMPTS = 5
RETRY_SECONDS = 5


class AlreadyActive(Exception):
    """This person already has a different analysis waiting or running."""

    def __init__(self, job: dict) -> None:
        super().__init__(
            f"Your analysis of {job['username']} is still going. "
            "You can start another when it finishes."
        )
        self.job_id = job["job_id"]


class QueueFull(Exception):
    pass


class AnalysisQueue:
    def __init__(self) -> None:
        self._workers: list[asyncio.Task] = []

    async def start(self) -> None:
        # Created here, not in __init__, because they belong to the running loop.
        self._wake = asyncio.Event()
        self._lock = asyncio.Lock()
        self._stranded: set[str] = set()
        await self._recover()
        self._workers = [
            asyncio.create_task(self._work())
            for _ in range(max(1, settings.analysis_concurrency))
        ]

    async def stop(self) -> None:
        """Stops mid-analysis. The jobs stay "running", which is what resumes them."""
        for worker in self._workers:
            worker.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers = []

    async def _recover(self) -> None:
        db = get_db()
        await db.execute(
            "UPDATE jobs SET status = 'error', "
            "error = 'This analysis was interrupted. Run it again to finish it.' "
            "WHERE status IN ('queued', 'running') "
            "AND (attempts >= ? OR updated_at < datetime('now', '-1 day'))",
            (MAX_ATTEMPTS,),
        )
        await db.execute("UPDATE jobs SET status = 'queued' WHERE status = 'running'")
        await db.commit()

    async def submit(self, owner: str, platform: str, username: str, max_games: int) -> str:
        """Joins the line, or returns the caller's own identical job already in it."""
        # Locked so a double click cannot pass the check twice.
        async with self._lock:
            active = await jobs.active_job(owner)
            if active:
                wanted = (platform, username.casefold(), max_games)
                if wanted != (
                    active["platform"], active["username"].casefold(), active["max_games"]
                ):
                    raise AlreadyActive(active)
                return active["job_id"]
            # Counted together: a job not yet picked up is not waiting if there is room.
            unfinished = await jobs.count_jobs("queued") + await jobs.count_jobs("running")
            if unfinished >= settings.analysis_queue_limit + settings.analysis_concurrency:
                raise QueueFull("Too many analyses are waiting right now. Try again in a few minutes.")
            job_id = await jobs.create_job(platform, username, max_games, owner)
        self._wake.set()
        return job_id

    async def _claim(self) -> dict | None:
        async with self._lock:
            db = get_db()
            for job_id in list(self._stranded):
                await db.execute(
                    "UPDATE jobs SET status = CASE WHEN attempts >= ? THEN 'error' ELSE 'queued' END, "
                    "error = CASE WHEN attempts >= ? THEN 'The analysis kept failing. Try again later.' END "
                    "WHERE job_id = ? AND status = 'running'",
                    (MAX_ATTEMPTS, MAX_ATTEMPTS, job_id),
                )
                await db.commit()
                self._stranded.discard(job_id)
            async with db.execute(
                "SELECT job_id, platform, username, max_games FROM jobs "
                "WHERE status = 'queued' ORDER BY rowid LIMIT 1"
            ) as cursor:
                row = await cursor.fetchone()
            if row is None:
                # Cleared under the lock, so a job added after this look sets it again.
                self._wake.clear()
                return None
            job = dict(zip(("job_id", "platform", "username", "max_games"), row))
            await db.execute(
                "UPDATE jobs SET status = 'running', attempts = attempts + 1, games_total = 0, "
                "games_done = 0, updated_at = datetime('now') WHERE job_id = ?",
                (job["job_id"],),
            )
            await db.commit()
            return job

    async def _work(self) -> None:
        while True:
            job = None
            try:
                job = await self._claim()
                if job is None:
                    await self._wake.wait()
                    continue
                await jobs.run_analysis_job(**job)
            except Exception:
                # run_analysis_job records its own failures, so this is the database
                # not answering. Put the job back once it does.
                logger.exception("Analysis worker failed; retrying")
                if job:
                    self._stranded.add(job["job_id"])
                await asyncio.sleep(RETRY_SECONDS)


analysis_queue = AnalysisQueue()
