"""Turso (hosted SQLite) behind the small part of the aiosqlite API this app uses.

Talks Turso's SQL-over-HTTP protocol directly, which keeps the app free of a native
dependency. Each statement is its own request and commits itself, so `commit` has
nothing to do; statements that must succeed or fail together go through `batch`.
"""

import base64

import httpx


class TursoError(RuntimeError):
    pass


def _encode(value) -> dict:
    if value is None:
        return {"type": "null"}
    if isinstance(value, int):  # bool included
        # A string, because JSON numbers lose precision past 2^53.
        return {"type": "integer", "value": str(int(value))}
    if isinstance(value, float):
        return {"type": "float", "value": value}
    if isinstance(value, bytes):
        return {"type": "blob", "base64": base64.b64encode(value).decode()}
    return {"type": "text", "value": str(value)}


def _decode(cell: dict):
    kind = cell["type"]
    if kind == "null":
        return None
    if kind == "integer":
        return int(cell["value"])
    if kind == "float":
        return float(cell["value"])
    if kind == "blob":
        data = cell["base64"]
        return base64.b64decode(data + "=" * (-len(data) % 4))
    return cell["value"]


def _stmt(sql: str, args=()) -> dict:
    return {"sql": sql, "args": [_encode(a) for a in args]}


class _Cursor:
    def __init__(self, result: dict) -> None:
        self._rows = [tuple(_decode(c) for c in row) for row in result.get("rows", [])]
        self.rowcount = result.get("affected_row_count", 0)

    async def fetchone(self):
        return self._rows.pop(0) if self._rows else None

    async def fetchall(self):
        rows, self._rows = self._rows, []
        return rows


class _Execution:
    """Usable as `await db.execute(...)` and `async with db.execute(...)`."""

    def __init__(self, run) -> None:
        self._run = run

    def __await__(self):
        return self._run().__await__()

    async def __aenter__(self) -> _Cursor:
        return await self._run()

    async def __aexit__(self, *exc) -> None:
        return None


class TursoConnection:
    def __init__(self, url: str, token: str, transport=None) -> None:
        for scheme in ("libsql://", "turso://"):
            if url.startswith(scheme):
                url = "https://" + url[len(scheme):]
        self._client = httpx.AsyncClient(
            base_url=url,
            headers={"Authorization": f"Bearer {token}"} if token else {},
            timeout=30.0,
            # Retries cover failing to connect only, so a write is never sent twice.
            transport=transport or httpx.AsyncHTTPTransport(retries=3),
        )

    async def _request(self, request: dict) -> dict:
        resp = await self._client.post(
            "/v2/pipeline", json={"requests": [request, {"type": "close"}]}
        )
        if resp.status_code in (401, 403):
            raise TursoError("The database refused the token. Check TURSO_AUTH_TOKEN.")
        if resp.is_error:
            raise TursoError(f"Database error {resp.status_code}: {resp.text[:300]}")
        result = resp.json()["results"][0]
        if result["type"] == "error":
            raise TursoError(result["error"]["message"])
        return result["response"].get("result") or {}

    def execute(self, sql: str, args=()) -> _Execution:
        async def run() -> _Cursor:
            return _Cursor(await self._request({"type": "execute", "stmt": _stmt(sql, args)}))

        return _Execution(run)

    async def executescript(self, sql: str) -> None:
        await self._request({"type": "sequence", "sql": sql})

    async def batch(self, statements: list[tuple[str, tuple]]) -> None:
        """Runs every statement in one transaction and one round trip."""
        # Each step runs only if the one before it worked; the last one undoes
        # everything if the commit was never reached.
        steps = [{"stmt": _stmt("BEGIN IMMEDIATE")}]
        for sql, args in [*statements, ("COMMIT", ())]:
            steps.append(
                {"condition": {"type": "ok", "step": len(steps) - 1}, "stmt": _stmt(sql, args)}
            )
        commit = len(steps) - 1
        steps.append(
            {
                "condition": {"type": "not", "cond": {"type": "ok", "step": commit}},
                "stmt": _stmt("ROLLBACK"),
            }
        )
        result = await self._request({"type": "batch", "batch": {"steps": steps}})
        for error in result["step_errors"][: commit + 1]:
            if error:
                raise TursoError(error["message"])
        if result["step_results"][commit] is None:
            raise TursoError("The transaction did not commit.")

    async def commit(self) -> None:
        return None

    async def close(self) -> None:
        await self._client.aclose()
