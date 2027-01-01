"""Reports written in the background: shared, collected later, never billed twice."""

import asyncio
import time

import pytest

from app.services import feedback, reports


@pytest.fixture
def slow_report(monkeypatch):
    """build_report held open until released. Returns the calls and the release switch."""
    calls, gate = [], {"open": False, "error": None}

    async def build(job_id, depth, refresh, speed, api_key):
        calls.append((job_id, speed, api_key))
        while not gate["open"]:
            await asyncio.sleep(0.01)
        if gate["error"]:
            raise gate["error"]
        return {"for": job_id, "speed": speed}

    monkeypatch.setattr(feedback, "build_report", build)
    return calls, gate


def start(client, query=""):
    response = client.post(f"/feedback/report/job-1{query}")
    assert response.status_code == 202
    return response.json()["report_id"]


def collect(client, report_id):
    for _ in range(300):
        response = client.get(f"/feedback/reports/{report_id}")
        if response.json().get("status") != "running":
            return response
        time.sleep(0.01)
    raise AssertionError("never finished")


def test_asking_again_joins_the_report_being_written(client, with_api_key, slow_report):
    calls, gate = slow_report
    report_id = start(client)
    assert client.get(f"/feedback/reports/{report_id}").json() == {"status": "running"}
    assert start(client) == report_id
    assert start(client, "?speed=blitz") != report_id

    gate["open"] = True
    assert collect(client, report_id).json() == {
        "status": "done", "report": {"for": "job-1", "speed": None}
    }
    # Still there for a second tab, and nothing ran twice.
    assert collect(client, report_id).status_code == 200
    assert len(calls) == 2


def test_someone_elses_key_is_never_shared(client, slow_report):
    from app.main import app
    from app.routers.feedback import claude_key

    calls, gate = slow_report
    try:
        ids = []
        for key in ("key-a", "key-b", None):
            app.dependency_overrides[claude_key] = lambda key=key: key
            ids.append(start(client))
    finally:
        app.dependency_overrides.pop(claude_key)
    gate["open"] = True
    assert len(set(ids)) == 3
    for report_id in ids:
        collect(client, report_id)
    assert [call[2] for call in calls] == ["key-a", "key-b", None]


def test_a_failure_is_reported_and_only_a_new_request_retries(client, with_api_key, slow_report):
    calls, gate = slow_report
    gate.update(open=True, error=RuntimeError("The model declined"))
    report_id = start(client)
    for _ in range(2):
        response = collect(client, report_id)
        assert response.status_code == 502
        assert "declined" in response.json()["detail"]
    assert len(calls) == 1
    start(client)
    client.get("/health")
    assert len(calls) == 2


def test_guards_still_apply_in_the_background(client, seed, with_api_key):
    seed(status="running")
    assert collect(client, start(client)).status_code == 409


def test_a_report_lost_to_a_restart_says_so(client):
    response = client.get("/feedback/reports/gone")
    assert response.status_code == 404
    assert "restarted" in response.json()["detail"]


async def test_a_reader_leaving_does_not_stop_the_report(slow_report):
    calls, gate = slow_report
    task = reports.get(reports.start("job-1", None, False, None, "key"))
    reader = asyncio.create_task(asyncio.wait_for(asyncio.shield(task), 0.02))
    with pytest.raises(asyncio.TimeoutError):
        await reader
    gate["open"] = True
    assert (await task)["for"] == "job-1"
    await reports.stop()
