"""A bounded function-calling turn with a single grounded output boundary."""
import asyncio
from copy import deepcopy
import logging
import re
from time import monotonic

from .exceptions import AssistantError
from .grounding import CROPS, SENSITIVE, UNSUPPORTED, language, mentioned, normal, normalize_dates, render
from .memory import sessions
from .prompts import evidence, messages
from .providers import Provider
from .schemas import Answer, ChatInput, Result
from .structured import DOCUMENT_INSTRUCTION, INSTRUCTION, KNOWLEDGE, parse_turn, unsafe_instruction
from .tools import REGISTRY, definitions_for, execute, parse_arguments

log = logging.getLogger("agriai")
MAX_ROUNDS = 4


async def run_tool(db, settings, ctx, message, emit, used, name, raw):
    if name not in REGISTRY:
        raise AssistantError("tool_denied", 422)
    emit("tool_started", {"tool": name})
    started = monotonic()
    try:
        args = parse_arguments(name, raw)
        signature = (name, args.model_dump_json(exclude_none=True))
        if signature in used:
            raise AssistantError("tool_limit", 422)
        used.add(signature)
        async with asyncio.timeout(min(15, settings.AI_REQUEST_TIMEOUT)):
            candidate = deepcopy(ctx)
            result = await execute(db, settings, candidate, name, args, message)
            # Preserve a historical scenario after a failed same-market live lookup.
            # Invalid or unverified financial edits must never become assumptions.
            if result.status in ("ok", "expenses", "quantity", "ambiguous", "horizon", "window"):
                ctx.selection, ctx.identity = candidate.selection, candidate.identity
                ctx.history, ctx.inference_mode = candidate.history, candidate.inference_mode
    except (ValueError, RecursionError):
        result = Result(tool=name, status="invalid")
    except (AssistantError, TimeoutError):
        raise
    except Exception:
        result = Result(tool=name, status="tool_error")
    finally:
        # Release read transactions before waiting on provider I/O.
        await db.rollback()
    log.info("tool=%s status=%s elapsed_ms=%d", name, result.status, (monotonic()-started)*1000)
    emit("tool_completed", {"tool": name, "status": result.status})
    return result


async def plan(provider: Provider, db, settings, ctx, message, emit):
    documents = settings.AI_ROUTING_MODE == "structured" and settings.AI_RAG_ENABLED
    if UNSUPPORTED.search(message) and not documents:
        return '{"sections":["unavailable"]}', []
    thread = messages(ctx, message)
    results, used, ids = [], set(), set()
    if settings.AI_ROUTING_MODE == "structured":
        if unsafe_instruction(message):
            return '{"sections":["unavailable"]}', []
        thread[0]["content"] = INSTRUCTION + (DOCUMENT_INSTRUCTION if documents else "")
        reply = await provider.complete(thread, [], output="intent")
        turn, actions, content = parse_turn(reply)
        if len(actions) > settings.AI_MAX_TOOL_CALLS:
            raise AssistantError("tool_limit", 422)
        wants_docs = KNOWLEDGE in turn.intents
        if wants_docs and not documents:
            raise AssistantError("tool_denied", 422)
        if documents and UNSUPPORTED.search(message) and (not wants_docs or len(actions) > 1):
            # Policy questions must not become market-price lookups, even on misclassification.
            ctx.forget_documents()
            return '{"sections":["unavailable"]}', []
        if not wants_docs and turn.intents != ["clarification"]:
            ctx.forget_documents()
        # Keep the two evidence paths independent even if one needs clarification.
        for name, raw in actions:
            if name == KNOWLEDGE:
                continue
            result = await run_tool(db, settings, ctx, message, emit, used, name, raw)
            results.append(result)
            if result.status != "ok":
                break
        if wants_docs:
            from .knowledge import search_agricultural_knowledge
            emit("tool_started", {"tool": KNOWLEDGE})
            result = await search_agricultural_knowledge(
                settings, ctx, message, provider, emit, mixed=len(actions) > 1)
            results.append(result)
            emit("tool_completed", {"tool": KNOWLEDGE, "status": result.status})
        return content, results
    definitions = definitions_for(ctx, message)
    for iteration in range(MAX_ROUNDS):
        available = len(results) < settings.AI_MAX_TOOL_CALLS and iteration < MAX_ROUNDS - 1
        # Groq strict schemas cannot be combined with tools. Keep tools open for compound questions.
        # Conjoined expense fields belong to one calculation, not extra actions.
        compound = re.search(r"\b(and|also|then|aur)\b|और", message, re.I)
        if results and results[-1].tool == "simulate_selling_options":
            compound = re.search(r"\b(break[- ]even|compare|forecast|history)\b|बराबरी|तुलना", message, re.I)
        if results and (results[-1].status != "ok" or not compound):
            available = False
        started = monotonic()
        try:
            reply = await provider.complete(thread, definitions if available else [])
        except BaseException:
            log.info("provider_failure elapsed_ms=%d", (monotonic()-started)*1000)
            raise
        log.info("provider_success elapsed_ms=%d", (monotonic()-started)*1000)
        if not reply.tool_calls:
            return reply.content, results
        if not available or len(reply.tool_calls) > settings.AI_MAX_TOOL_CALLS - len(results):
            raise AssistantError("tool_limit", 422)
        thread.append(reply.model_dump(include={"role", "tool_calls"}))
        for call in reply.tool_calls:
            name = call.function.name
            if name not in REGISTRY:
                raise AssistantError("tool_denied", 422)
            if call.id in ids:
                raise AssistantError("tool_limit", 422)
            ids.add(call.id)
            result = await run_tool(db, settings, ctx, message, emit, used, name, call.function.arguments)
            results.append(result)
            thread.append({"role": "tool", "tool_call_id": call.id, "content": evidence(result)})
    raise AssistantError("tool_limit", 422)


async def chat(request: ChatInput, owner, db, settings, provider: Provider, emit=lambda *args: None):
    started = monotonic()
    outcome = "cancelled"
    try:
        if SENSITIVE.search(request.message):
            raise AssistantError("private_input", 422)
        with sessions.lease(owner, request.conversation_id, settings.AI_REQUESTS_PER_MINUTE) as (key, entry):
            async with asyncio.timeout(settings.AI_REQUEST_TIMEOUT):
                ctx = deepcopy(entry.context)
                ctx.language = language(request, ctx.language)
                if request.selection or any(mentioned(crop, request.message)
                        and normal(ctx.identity.get("crop", "")) != crop
                        for crop in CROPS):
                    ctx.reset()
                    ctx.selection = deepcopy(request.selection)
                emit("response_started", {"conversation_id": str(key), "language": ctx.language})
                content, results = await plan(provider, db, settings, ctx, normalize_dates(request.message), emit)
                if results and all(r.status in {"invalid", "tool_error", "missing", "date", "live_missing"}
                                   for r in results):
                    # A rejected edit (including an attempted crop change) must not
                    # discard the last verified scenario.
                    ctx = deepcopy(entry.context)
                    ctx.language = language(request, ctx.language)
                    ctx.forget_documents()
                clarification = "market"
                if settings.AI_ROUTING_MODE == "structured" and ctx.selection and not results:
                    prior = ctx.history[-1].split("/")[-1] if ctx.history else ""
                    if re.search(r"\b(expenses?|transport|storage|commission|loss)\b|खर्च|ढुलाई", request.message, re.I):
                        clarification = "expenses"
                    elif prior in {"quantity", "expenses", "horizon", "date"}:
                        clarification = prior
                if settings.AI_ROUTING_MODE == "structured" and settings.AI_RAG_ENABLED and not results:
                    from .knowledge import time_sensitive
                    if time_sensitive(request.message):
                        content, clarification = '{"sections":["clarify"]}', "current_unverified"
                    elif ctx.document_topic == "eNAM registration" and not ctx.document_role:
                        clarification = "role"
                text, invalid = render(ctx.language, content, results, clarification=clarification)
                if invalid:
                    log.info("grounding_rejected")
                answer = Answer(conversation_id=key, language=ctx.language, text=text, results=results)
                ctx.history.extend(f"{r.tool}/{r.status}" for r in results)
                ctx.history = ctx.history[-settings.AI_MAX_HISTORY_MESSAGES:]
                for start in range(0, len(text), 42):
                    emit("text_delta", {"text": text[start:start+42]})
                    await asyncio.sleep(0)
                for result in results:
                    emit("structured_result", result.model_dump(mode="json"))
                entry.context = ctx
                outcome = "success"
                emit("response_completed", {"conversation_id": str(key), "active_advice": False})
                return answer
    except TimeoutError:
        outcome = "timeout"
        raise AssistantError("timeout", 504) from None
    except AssistantError as exc:
        outcome = exc.code
        raise
    except Exception:
        outcome = "internal_error"
        raise AssistantError("assistant_failed", 500) from None
    finally:
        log.info("assistant=%s elapsed_ms=%d tokens=%d", outcome, (monotonic()-started)*1000,
                 getattr(provider, "tokens", 0))
