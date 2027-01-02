from pathlib import Path

import aiosqlite

from app.clients.turso import TursoConnection
from app.config import settings

_connection: aiosqlite.Connection | TursoConnection | None = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS evaluations (
    fen TEXT NOT NULL,
    depth INTEGER NOT NULL,
    best_move TEXT,
    principal_variation TEXT,
    score_cp INTEGER,
    mate_in INTEGER,
    created_at TEXT DEFAULT (datetime('now')),
    PRIMARY KEY (fen, depth)
);

CREATE TABLE IF NOT EXISTS move_evaluations (
    fen TEXT NOT NULL,
    previous_fen TEXT NOT NULL,
    depth INTEGER NOT NULL,
    eval_diff_cp INTEGER,
    created_at TEXT DEFAULT (datetime('now')),
    PRIMARY KEY (fen, previous_fen, depth)
);

CREATE TABLE IF NOT EXISTS tablebase_cache (
    fen TEXT PRIMARY KEY,
    category TEXT,
    dtz INTEGER,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS move_probes (
    fen TEXT NOT NULL,
    depth INTEGER NOT NULL,
    second_best_move TEXT,
    second_best_score_cp INTEGER,
    null_move_threat TEXT,
    created_at TEXT DEFAULT (datetime('now')),
    PRIMARY KEY (fen, depth)
);

CREATE TABLE IF NOT EXISTS explorer_cache (
    fen TEXT NOT NULL,
    source TEXT NOT NULL,
    ratings TEXT NOT NULL DEFAULT '',
    speeds TEXT NOT NULL DEFAULT '',
    player TEXT NOT NULL DEFAULT '',
    color TEXT NOT NULL DEFAULT '',
    response_json TEXT NOT NULL,
    created_at TEXT DEFAULT (datetime('now')),
    PRIMARY KEY (fen, source, ratings, speeds, player, color)
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    platform TEXT NOT NULL,
    username TEXT NOT NULL,
    max_games INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',
    games_total INTEGER NOT NULL DEFAULT 0,
    games_done INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    -- Who asked ("user:..." or "guest:..."), so each person runs one at a time.
    owner TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at TEXT DEFAULT (datetime('now')),
    updated_at TEXT DEFAULT (datetime('now'))
);

-- The one copy of the app allowed to run queued analyses. See services.analysis_queue.
CREATE TABLE IF NOT EXISTS queue_lease (
    id INTEGER PRIMARY KEY,
    holder TEXT NOT NULL,
    expires_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS game_plies (
    job_id TEXT NOT NULL,
    game_id TEXT NOT NULL,
    ply INTEGER NOT NULL,
    platform TEXT NOT NULL,
    fen_before TEXT NOT NULL,
    fen_after TEXT NOT NULL,
    move_uci TEXT NOT NULL,
    move_san TEXT,
    mover TEXT NOT NULL,
    clock_after_seconds REAL,
    seconds_spent REAL,
    created_at TEXT DEFAULT (datetime('now')),
    PRIMARY KEY (game_id, ply)
);

CREATE TABLE IF NOT EXISTS games (
    game_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    platform TEXT NOT NULL,
    username TEXT NOT NULL,
    user_color TEXT NOT NULL,
    opponent TEXT,
    user_rating INTEGER,
    opponent_rating INTEGER,
    result TEXT NOT NULL,
    user_score REAL,
    speed TEXT,
    url TEXT,
    played_at TEXT,
    eco TEXT,
    opening_name TEXT,
    opening_ply INTEGER,
    initial_seconds INTEGER,
    increment_seconds INTEGER,
    analyzed INTEGER NOT NULL DEFAULT 0,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS games_job_idx ON games (job_id);
CREATE INDEX IF NOT EXISTS games_player_idx ON games (platform, username COLLATE NOCASE);

-- Which games each job covered. games.job_id only names the job that first analyzed
-- a game; later jobs reuse that work, and must not take the game away from it.
CREATE TABLE IF NOT EXISTS job_games (
    job_id TEXT NOT NULL,
    game_id TEXT NOT NULL,
    PRIMARY KEY (job_id, game_id)
);

CREATE TABLE IF NOT EXISTS llm_feedback (
    cache_key TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    subject TEXT NOT NULL,
    model TEXT NOT NULL,
    response_json TEXT NOT NULL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cache_read_tokens INTEGER,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS llm_feedback_subject_idx ON llm_feedback (kind, subject);

CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    created_at TEXT DEFAULT (datetime('now'))
);

-- One user has at most one account per platform, and one platform account
-- belongs to at most one user. Keyed by the platform's own id, not the username,
-- because Chess.com usernames can change.
CREATE TABLE IF NOT EXISTS linked_accounts (
    platform TEXT NOT NULL,
    platform_id TEXT NOT NULL,
    username TEXT NOT NULL,
    user_id TEXT NOT NULL,
    created_at TEXT DEFAULT (datetime('now')),
    PRIMARY KEY (platform, platform_id),
    UNIQUE (user_id, platform)
);

-- Tokens are stored hashed, so a leaked database does not hand out sessions.
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    expires_at INTEGER NOT NULL
);

-- Encrypted with KEY_ENCRYPTION_SECRET, which is never stored here. The hint is the
-- key's last four characters, to tell keys apart.
CREATE TABLE IF NOT EXISTS user_api_keys (
    user_id TEXT PRIMARY KEY,
    ciphertext TEXT NOT NULL,
    hint TEXT NOT NULL,
    created_at TEXT DEFAULT (datetime('now'))
);

-- Questions built from a move, by rule version. Ones not worth asking are kept too, with
-- kind "skip", so the engine is not asked about them again.
CREATE TABLE IF NOT EXISTS questions (
    question_id TEXT PRIMARY KEY,
    rule_version INTEGER NOT NULL,
    type TEXT NOT NULL,
    kind TEXT NOT NULL,
    theme TEXT,
    phase TEXT,
    -- Null for positions from Lichess.
    game_id TEXT,
    ply INTEGER,
    data_json TEXT NOT NULL,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS questions_game_idx ON questions (game_id);

-- Every answer a logged-in player gives, one row per step. Progress is always worked out
-- from these rows, never stored.
CREATE TABLE IF NOT EXISTS answers (
    answer_id INTEGER PRIMARY KEY AUTOINCREMENT,
    question_id TEXT NOT NULL,
    player TEXT NOT NULL,
    step TEXT NOT NULL,
    answer TEXT,
    result TEXT,
    ms_taken INTEGER,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS answers_player_idx ON answers (player);

-- "This answer is wrong". Guests can send one too, so player can be null.
CREATE TABLE IF NOT EXISTS flags (
    flag_id INTEGER PRIMARY KEY AUTOINCREMENT,
    question_id TEXT NOT NULL,
    player TEXT,
    answer TEXT,
    reason TEXT,
    created_at TEXT DEFAULT (datetime('now'))
);

-- Logins that have started but not finished, each tied to one browser's cookie.
CREATE TABLE IF NOT EXISTS pending_logins (
    token_hash TEXT PRIMARY KEY,
    platform TEXT NOT NULL,
    data_json TEXT NOT NULL,
    expires_at INTEGER NOT NULL
);
"""


# Columns added to tables that predate them. CREATE TABLE IF NOT EXISTS is a no-op
# on an existing table, so new columns have to be ALTERed in for databases created
# before they were introduced.
ADDED_COLUMNS = {
    "jobs": {
        "owner": "TEXT",
        "attempts": "INTEGER NOT NULL DEFAULT 0",
    },
    "game_plies": {
        "move_san": "TEXT",
        "clock_after_seconds": "REAL",
        "seconds_spent": "REAL",
    },
    "games": {
        "analyzed": "INTEGER NOT NULL DEFAULT 0",
        "eco": "TEXT",
        "opening_name": "TEXT",
        "opening_ply": "INTEGER",
        "initial_seconds": "INTEGER",
        "increment_seconds": "INTEGER",
    },
}


async def _migrate(connection: aiosqlite.Connection) -> None:
    for table, columns in ADDED_COLUMNS.items():
        async with connection.execute(f"PRAGMA table_info({table})") as cursor:
            existing = {row[1] for row in await cursor.fetchall()}
        for column, column_type in columns.items():
            if column not in existing:
                await connection.execute(
                    f"ALTER TABLE {table} ADD COLUMN {column} {column_type}"
                )

    # games.analyzed defaults to 0, which would retroactively lock out every game
    # from a job that finished before the column existed. A job marked done walked
    # all of its games to completion, so its games are analyzed by definition.
    # Idempotent, so it is safe to re-run on every startup.
    await connection.execute(
        "UPDATE games SET analyzed = 1 "
        "WHERE analyzed = 0 AND job_id IN (SELECT job_id FROM jobs WHERE status = 'done')"
    )

    # Game ids gained a "~player" suffix (see services.games.stored_game_id), and
    # jobs gained an explicit game list. Plies go first: they find the player
    # through the old id.
    await connection.execute(
        "UPDATE game_plies SET game_id = game_id || '~' || "
        "(SELECT lower(g.username) FROM games g WHERE g.game_id = game_plies.game_id) "
        "WHERE instr(game_id, '~') = 0 "
        "AND EXISTS (SELECT 1 FROM games g WHERE g.game_id = game_plies.game_id)"
    )
    await connection.execute(
        "UPDATE games SET game_id = game_id || '~' || lower(username) "
        "WHERE instr(game_id, '~') = 0"
    )
    await connection.execute(
        "INSERT OR IGNORE INTO job_games (job_id, game_id) SELECT job_id, game_id FROM games"
    )
    await connection.commit()


def _open_turso() -> TursoConnection:
    return TursoConnection(settings.turso_database_url, settings.turso_auth_token)


async def init_db() -> None:
    global _connection
    if settings.turso_database_url:
        _connection = _open_turso()
    else:
        Path(settings.db_path).parent.mkdir(parents=True, exist_ok=True)
        _connection = await aiosqlite.connect(settings.db_path)
    await _connection.executescript(SCHEMA)
    await _connection.commit()
    await _migrate(_connection)


async def close_db() -> None:
    global _connection
    if _connection is not None:
        await _connection.close()
        _connection = None


def get_db() -> aiosqlite.Connection | TursoConnection:
    if _connection is None:
        raise RuntimeError("Database not initialized; call init_db() first")
    return _connection


async def write_batch(statements: list[tuple[str, tuple]]) -> None:
    """Writes that belong together: all or none, and one round trip when hosted."""
    db = get_db()
    if isinstance(db, TursoConnection):
        await db.batch(statements)
        return
    try:
        for sql, args in statements:
            await db.execute(sql, args)
    except Exception:
        await db.rollback()
        raise
    await db.commit()
