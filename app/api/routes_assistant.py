"""Authenticated JSON and SSE transports sharing one evidence pipeline."""
import asyncio
from contextlib import suppress
import json
from typing import Annotated
from uuid import UUID

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import StreamingResponse
from fastapi.routing import APIRoute
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.exceptions import AssistantError
from app.ai.memory import sessions
from app.ai.orchestrator import chat
from app.ai.providers.diagnostics import health
from app.ai.providers import ChatProvider, availability
from app.ai.schemas import ChatInput, Answer
from app.api.deps import get_current_user, get_db
from app.config import get_settings
from app.database import User

PRIVATE = {"Cache-Control": "private, no-store"}


class PrivateRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()

        async def run(request: Request):
            if request.method == "POST":
                body = bytearray()
                async for chunk in request.stream():
                    body.extend(chunk)
                    if len(body) > 32768:
                        raise HTTPException(413, "input_too_large", headers=PRIVATE)
                # Cache the bounded body for Starlette's JSON parser.
                request._body = bytes(body)
            try:
                response = await handle(request)
                response.headers.update(PRIVATE)
                return response
            except RequestValidationError:
                raise HTTPException(422, "invalid_request", headers=PRIVATE) from None
            except AssistantError as exc:
                raise HTTPException(exc.status, exc.code, headers=PRIVATE) from None

        return run


router = APIRouter(prefix="/api/v1/assistant", tags=["AgriAI Copilot"], route_class=PrivateRoute)
Auth = Annotated[User, Depends(get_current_user)]
DB = Annotated[AsyncSession, Depends(get_db)]


async def provider_for_request(settings=Depends(get_settings)):
    if availability(settings) != "configured":
        raise AssistantError("unavailable")
    async with httpx.AsyncClient(trust_env=False) as client:
        yield ChatProvider(settings, client, health=health)


def provider_status(settings=Depends(get_settings)):
    state = availability(settings)
    signal = health.state(settings) if state == "configured" else state
    return {"status": signal, "available": signal in ("configured", "verified"),
            "documents": settings.AI_RAG_ENABLED and settings.AI_ROUTING_MODE == "structured",
            "provider": settings.AI_PROVIDER if state == "configured" else None}


@router.get("/status")
async def status(state=Depends(provider_status)):
    return state


@router.delete("/conversations/{conversation_id}", status_code=204)
async def clear(conversation_id: UUID, user: Auth):
    sessions.clear(user.id, conversation_id)
    return Response(status_code=204)


async def run_turn(request, payload, owner, db, settings, provider, emit):
    await db.rollback()
    task = asyncio.create_task(chat(payload, owner, db, settings, provider, emit))
    try:
        while not task.done():
            await asyncio.wait([task], timeout=0.25)
            if not task.done() and await request.is_disconnected():
                raise asyncio.CancelledError
        return await task
    finally:
        if not task.done():
            task.cancel()
        with suppress(asyncio.CancelledError, AssistantError):
            await task


@router.post("/chat")
async def respond(request: Request, payload: ChatInput, user: Auth, db: DB,
                  provider=Depends(provider_for_request), settings=Depends(get_settings)) -> Answer:
    return await run_turn(request, payload, user.id, db, settings, provider, lambda *_: None)


@router.post("/chat/stream")
async def stream(request: Request, payload: ChatInput, user: Auth, db: DB,
                 provider=Depends(provider_for_request), settings=Depends(get_settings)):
    owner = user.id

    async def events():
        queue = asyncio.Queue()

        def emit(event, data):
            queue.put_nowait(f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n")

        async def produce():
            try:
                await run_turn(request, payload, owner, db, settings, provider, emit)
            except AssistantError as exc:
                emit("error", {"code": exc.code})
            except Exception:
                emit("error", {"code": "assistant_failed"})
            finally:
                queue.put_nowait(None)

        task = asyncio.create_task(produce())
        try:
            while True:
                try:
                    chunk = await asyncio.wait_for(queue.get(), timeout=10)
                except TimeoutError:
                    yield ": keep-alive\n\n"
                    continue
                if chunk is None:
                    break
                yield chunk
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={**PRIVATE, "X-Accel-Buffering": "no"})
