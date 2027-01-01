"""Each user's own Claude API key, encrypted at rest.

Coaching is billed to whoever's key makes the request, so users bring their own.
Keys are encrypted with KEY_ENCRYPTION_SECRET, which lives in the server's settings
and never in the database: a copy of the database alone reveals no keys. Nothing here
logs a key or puts one in an error message.
"""

import json

import anthropic
from cryptography.fernet import Fernet, InvalidToken

from app.config import settings
from app.db import get_db
from app.services import accounts


class KeysDisabled(RuntimeError):
    """KEY_ENCRYPTION_SECRET is missing or malformed, so keys cannot be stored."""


class KeyRejected(ValueError):
    """The key is not one coaching could use. The message is safe to show."""


class CheckUnavailable(RuntimeError):
    """Claude could not be reached to check the key."""


def _cipher() -> Fernet:
    try:
        return Fernet(settings.key_encryption_secret)
    except ValueError as exc:
        raise KeysDisabled("Saving API keys isn't set up on this server.") from exc


def enabled() -> bool:
    try:
        _cipher()
    except KeysDisabled:
        return False
    return True


def _encrypt(user_id: str, key: str) -> str:
    # The owner goes inside, so a row copied onto another user does not decrypt to a
    # key that user can spend.
    return _cipher().encrypt(json.dumps([user_id, key]).encode()).decode()


def _decrypt(user_id: str, ciphertext: str) -> str | None:
    try:
        owner, key = json.loads(_cipher().decrypt(ciphertext))
    except (InvalidToken, KeysDisabled):
        # The secret changed or is gone. The user has to enter the key again.
        return None
    return key if owner == user_id else None


async def _row(user_id: str):
    async with get_db().execute(
        "SELECT ciphertext, hint FROM user_api_keys WHERE user_id = ?", (user_id,)
    ) as cursor:
        return await cursor.fetchone()


async def get(user_id: str) -> str | None:
    row = await _row(user_id)
    return _decrypt(user_id, row[0]) if row else None


async def hint(user_id: str) -> str | None:
    """The last four characters of a saved, readable key."""
    row = await _row(user_id)
    return row[1] if row and _decrypt(user_id, row[0]) else None


def _save_statement(user_id: str, key: str) -> tuple[str, tuple]:
    return (
        "INSERT OR REPLACE INTO user_api_keys (user_id, ciphertext, hint) VALUES (?, ?, ?)",
        (user_id, _encrypt(user_id, key), key[-4:]),
    )


async def check(key: str) -> None:
    """Raises KeyRejected unless Claude accepts the key for the coaching model.

    Looks the model up rather than sending a message, which costs nothing. It cannot
    tell whether the account has credit; that only shows when coaching is requested.
    """
    async with anthropic.AsyncAnthropic(api_key=key, timeout=15.0, max_retries=1) as client:
        try:
            await client.models.retrieve(settings.llm_model)
        except anthropic.AuthenticationError as exc:
            raise KeyRejected("Claude didn't accept that key. Check that you copied all of it.") from exc
        except (anthropic.PermissionDeniedError, anthropic.NotFoundError) as exc:
            raise KeyRejected(
                f"That key works, but it can't use the coaching model ({settings.llm_model})."
            ) from exc
        except anthropic.APIError as exc:
            raise CheckUnavailable(
                "Couldn't reach Claude to check the key. Nothing was saved. Try again soon."
            ) from exc


async def save(user_id: str, key: str) -> None:
    _cipher()  # Fail before sending the key anywhere if it could not be stored.
    key = key.strip()
    if key.startswith(("sk-ant-admin", "sk-ant-oat")):
        raise KeyRejected("That's a different kind of credential. Create a regular API key instead.")
    if not (key.startswith("sk-ant-") and key.isascii() and key.isprintable() and len(key) < 300):
        raise KeyRejected("That doesn't look like a Claude API key. They start with sk-ant-.")
    await check(key)
    db = get_db()
    await db.execute(*_save_statement(user_id, key))
    await db.commit()


async def delete(user_id: str) -> None:
    db = get_db()
    await db.execute("DELETE FROM user_api_keys WHERE user_id = ?", (user_id,))
    await db.commit()


async def merge_statements(source: str, target: str) -> list[tuple[str, tuple]]:
    """Writes that carry a key along when one user is folded into another."""
    statements = [("DELETE FROM user_api_keys WHERE user_id = ?", (source,))]
    if await get(target) is None and (key := await get(source)):
        statements.append(_save_statement(target, key))
    return statements


async def _may_use_server_key(user_id: str) -> bool:
    allowed = {a.strip().lower() for a in settings.server_key_accounts.split(",") if a.strip()}
    if not allowed:
        return False
    linked = await accounts.linked_accounts(user_id)
    return any(f"{platform}:{name}".lower() in allowed for platform, name in linked.items())


async def for_user(user_id: str | None) -> str | None:
    """The key this person's coaching is billed to, or None.

    The server's own key is only for the accounts it names. With none named nobody
    gets it, so forgetting the setting cannot let strangers spend it.
    """
    if user_id is None:
        return None
    if key := await get(user_id):
        return key
    if settings.anthropic_api_key and await _may_use_server_key(user_id):
        return settings.anthropic_api_key
    return None
