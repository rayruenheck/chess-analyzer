"""Users, their sessions, and the chess accounts they have proved they own.

There are no passwords. A user exists because someone proved control of a Lichess
or Chess.com account, and proving control of the other one links it to the same
user. Everything here assumes that proof has already happened; see routers/auth.py.
"""

import hashlib
import json
import secrets
import time
import uuid

from app.db import get_db, write_batch

SESSION_SECONDS = 30 * 24 * 3600


class AccountConflict(Exception):
    """The link would break the one-account-per-platform rule."""


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


async def _one(sql: str, args: tuple):
    async with get_db().execute(sql, args) as cursor:
        return await cursor.fetchone()


async def create_session(user_id: str) -> str:
    db = get_db()
    token = secrets.token_urlsafe(32)
    now = int(time.time())
    await db.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
    await db.execute(
        "INSERT INTO sessions (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
        (_hash(token), user_id, now + SESSION_SECONDS),
    )
    await db.commit()
    return token


async def session_user(token: str | None) -> str | None:
    if not token:
        return None
    row = await _one(
        "SELECT user_id FROM sessions WHERE token_hash = ? AND expires_at > ?",
        (_hash(token), int(time.time())),
    )
    return row[0] if row else None


async def end_session(token: str) -> None:
    db = get_db()
    await db.execute("DELETE FROM sessions WHERE token_hash = ?", (_hash(token),))
    await db.commit()


async def start_pending(platform: str, data: dict, seconds: int) -> str:
    db = get_db()
    token = secrets.token_urlsafe(32)
    now = int(time.time())
    await db.execute("DELETE FROM pending_logins WHERE expires_at <= ?", (now,))
    await db.execute(
        "INSERT INTO pending_logins (token_hash, platform, data_json, expires_at) "
        "VALUES (?, ?, ?, ?)",
        (_hash(token), platform, json.dumps(data), now + seconds),
    )
    await db.commit()
    return token


async def get_pending(platform: str, token: str | None) -> dict | None:
    if not token:
        return None
    row = await _one(
        "SELECT data_json FROM pending_logins "
        "WHERE token_hash = ? AND platform = ? AND expires_at > ?",
        (_hash(token), platform, int(time.time())),
    )
    return json.loads(row[0]) if row else None


async def finish_pending(token: str) -> bool:
    """Uses up a pending login. False if another request already did."""
    db = get_db()
    cursor = await db.execute(
        "DELETE FROM pending_logins WHERE token_hash = ?", (_hash(token),)
    )
    await db.commit()
    return cursor.rowcount == 1


async def linked_accounts(user_id: str) -> dict[str, str]:
    """Platform -> username."""
    async with get_db().execute(
        "SELECT platform, username FROM linked_accounts WHERE user_id = ?", (user_id,)
    ) as cursor:
        return dict(await cursor.fetchall())


async def sign_in_or_link(
    platform: str, platform_id: str, username: str, current_user: str | None
) -> str:
    """Attaches a proven account to a user and returns that user's id.

    Logged out, this signs in to the account's user, creating one if needed.
    Logged in, it links the account to the current user.
    """
    db = get_db()
    row = await _one(
        "SELECT user_id FROM linked_accounts WHERE platform = ? AND platform_id = ?",
        (platform, platform_id),
    )
    owner = row[0] if row else None
    user_id = current_user or owner

    if owner and owner == user_id:
        await db.execute(
            "UPDATE linked_accounts SET username = ? WHERE platform = ? AND platform_id = ?",
            (username, platform, platform_id),
        )
        await db.commit()
        return user_id

    if user_id and platform in await linked_accounts(user_id):
        raise AccountConflict("different_account_linked")

    if owner:
        # They signed in with each account separately before linking, which left two
        # users. Both are proven theirs, so fold the other in -- but only if this is
        # all it holds, since there is no right answer for a second linked account.
        if len(await linked_accounts(owner)) > 1:
            raise AccountConflict("linked_elsewhere")
        from app.services import api_keys

        writes = [
            *await api_keys.merge_statements(owner, user_id),
            (
                "UPDATE linked_accounts SET user_id = ?, username = ? "
                "WHERE platform = ? AND platform_id = ?",
                (user_id, username, platform, platform_id),
            ),
            ("UPDATE answers SET player = ? WHERE player = ?", (user_id, owner)),
            ("UPDATE flags SET player = ? WHERE player = ?", (user_id, owner)),
            ("DELETE FROM sessions WHERE user_id = ?", (owner,)),
            ("DELETE FROM users WHERE user_id = ?", (owner,)),
        ]
    else:
        writes = []
        if user_id is None:
            user_id = str(uuid.uuid4())
            writes.append(("INSERT INTO users (user_id) VALUES (?)", (user_id,)))
        writes.append(
            (
                "INSERT INTO linked_accounts (platform, platform_id, username, user_id) "
                "VALUES (?, ?, ?, ?)",
                (platform, platform_id, username, user_id),
            )
        )
    await write_batch(writes)
    return user_id


async def unlink(user_id: str, platform: str) -> None:
    accounts = await linked_accounts(user_id)
    if platform not in accounts:
        return
    if len(accounts) == 1:
        # It is the only way back in to this user.
        raise AccountConflict("last_account")
    db = get_db()
    await db.execute(
        "DELETE FROM linked_accounts WHERE user_id = ? AND platform = ?",
        (user_id, platform),
    )
    await db.commit()
