"""Authenticated local evidence lookup. No imports or remote fetches over HTTP."""
import sqlite3

from fastapi import APIRouter, Depends, HTTPException, Response

from app.api.deps import get_current_user
from app.config import get_settings
from app.rag.retriever import configured
from app.rag.schemas import Results, Search

router = APIRouter(prefix="/api/v1/rag", tags=["Document retrieval"])
PRIVATE = {"Cache-Control": "private, no-store"}


@router.post("/search", response_model=Results)
def search(payload: Search, response: Response, user=Depends(get_current_user), settings=Depends(get_settings)):
    response.headers.update(PRIVATE)
    try:
        return configured(settings, payload.method).search(payload)
    except OverflowError:
        raise HTTPException(422, "shorten_query", headers=PRIVATE) from None
    except (ValueError, OSError, ImportError, TypeError, KeyError, sqlite3.Error, RuntimeError):
        raise HTTPException(503, "retrieval_unavailable", headers=PRIVATE) from None
