"""Coaching reports written in the background.

A report takes a minute or more and costs its reader money, so it must not depend on
a browser tab staying open, and asking twice must not pay twice. Each one runs as a
task that everybody asking for it shares.

Kept in memory on purpose. A finished report is already saved by services.llm, and one
cut off by a restart must not start itself again: that would be a second charge
nobody asked for.
"""

import asyncio
import hashlib
import uuid

from app.services import feedback

# How long a finished report waits to be collected. Later, asking again rebuilds it
# from the saved answer for free.
KEEP_SECONDS = 15 * 60

_tasks: dict[str, asyncio.Task] = {}
_running: dict[tuple, str] = {}


def start(
    job_id: str,
    depth: int | None,
    refresh: bool,
    speed: str | None,
    api_key: str | None,
) -> str:
    """Starts a report, or joins the same one already being written. Returns its id."""
    # Split by key, so nobody is billed for, or shown the key errors of, someone else.
    payer = hashlib.sha256(api_key.encode()).hexdigest() if api_key else None
    key = (job_id, depth, speed or None, payer)
    if key in _running:
        return _running[key]

    report_id = uuid.uuid4().hex
    task = asyncio.create_task(
        feedback.build_report(job_id, depth, refresh, speed or None, api_key)
    )
    _tasks[report_id] = task
    _running[key] = report_id

    def finished(done: asyncio.Task) -> None:
        _running.pop(key, None)
        if not done.cancelled():
            done.exception()  # Read, so an uncollected failure is not logged as lost.
            done.get_loop().call_later(KEEP_SECONDS, _tasks.pop, report_id, None)

    task.add_done_callback(finished)
    return report_id


def get(report_id: str) -> asyncio.Task | None:
    return _tasks.get(report_id)


async def stop() -> None:
    tasks = list(_tasks.values())
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    _tasks.clear()
    _running.clear()
