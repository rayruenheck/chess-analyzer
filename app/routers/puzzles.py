import httpx
from fastapi import APIRouter, HTTPException

from app.services import puzzles

router = APIRouter(prefix="/puzzles", tags=["puzzles"])


@router.get("/{theme}")
async def get_puzzles(theme: str, rating: int | None = None):
    """Lichess puzzles on one theme, a little above a rating, with each position worked out."""
    try:
        found = await puzzles.get(theme, rating)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except httpx.HTTPError:
        found = []
    if not found:
        raise HTTPException(
            status_code=502,
            detail="Lichess isn't sending puzzles right now. Try again in a minute.",
        )
    return found
