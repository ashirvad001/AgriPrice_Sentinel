"""Single-process, owner-scoped sessions. No conversation transcripts or auth tokens."""
from collections import OrderedDict, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic
from uuid import UUID, uuid4

from .exceptions import AssistantError
from .schemas import Language, Selection


@dataclass
class Context:
    language: Language = "en"
    selection: Selection | None = None
    identity: dict[str, str] = field(default_factory=dict)
    history: list[str] = field(default_factory=list)
    inference_mode: str | None = None
    # Public topic and evidence identifiers only. Never store source prose or user messages.
    document_topic: str | None = None
    document_role: str | None = None
    document_refs: tuple[tuple[str, str, float], ...] = ()

    def forget_documents(self):
        self.document_topic = self.document_role = None
        self.document_refs = ()

    def reset(self):
        self.selection = self.inference_mode = None
        self.identity.clear()
        self.history.clear()
        self.forget_documents()

    def saved_arguments(self):
        """Only verified values. Never infer a blanket zero-cost confirmation."""
        values = dict(self.identity)
        if self.selection:
            sel = self.selection
            values.update(sel.model_dump(exclude_none=True, include={
                "origin", "mode", "horizon_days", "quantity_q", "storage_inr_per_q_month",
                "storage_loss_pct", "hypothetical_price",
            }))
            for when in ("now", "future"):
                costs = getattr(sel, when)
                if costs is not None:
                    values[when + "_transport_inr"] = costs.transport_inr
                elif when in sel._pending_transport:
                    values[when + "_transport_inr"] = sel._pending_transport[when]
        return values


@dataclass
class Session:
    owner: int
    context: Context = field(default_factory=Context)
    touched: float = field(default_factory=monotonic)
    busy: bool = False


class Sessions:
    def __init__(self, capacity=512, ttl=1800):
        self.capacity, self.ttl = capacity, ttl
        self.lock = Lock()
        self.sessions: OrderedDict[UUID, Session] = OrderedDict()
        self.rates: dict[int, deque] = {}

    def _prune(self, now):
        for key, entry in list(self.sessions.items()):
            if not entry.busy and now - entry.touched >= self.ttl:
                del self.sessions[key]
        for user, times in list(self.rates.items()):
            if times[-1] <= now - 60:
                del self.rates[user]

    def _owned(self, owner, key):
        entry = self.sessions.get(key)
        if not entry or owner != entry.owner:
            raise AssistantError("session_expired", 404)
        if entry.busy:
            raise AssistantError("session_busy", 409)
        return entry

    def clear(self, owner, key):
        with self.lock:
            self._owned(owner, key)
            del self.sessions[key]

    def saved_arguments(self, owner, key):
        with self.lock:
            self._prune(monotonic())
            return self._owned(owner, key).context.saved_arguments()

    @contextmanager
    def lease(self, owner, key, rpm):
        with self.lock:
            now = monotonic()
            self._prune(now)
            if owner not in self.rates and len(self.rates) >= 4096:
                raise AssistantError("rate_limited", 429)
            times = self.rates.setdefault(owner, deque())
            while times and times[0] <= now - 60:
                times.popleft()
            if len(times) >= rpm:
                raise AssistantError("rate_limited", 429)
            times.append(now)
            fresh = key is None
            if fresh:
                owned = [k for k, s in self.sessions.items() if s.owner == owner]
                if len(owned) >= 8 or len(self.sessions) >= self.capacity:
                    candidates = owned if len(owned) >= 8 else self.sessions
                    victim = next((k for k in candidates if not self.sessions[k].busy), None)
                    if victim is None:
                        raise AssistantError("session_busy", 409)
                    del self.sessions[victim]
                key = uuid4()
                self.sessions[key] = Session(owner)
            entry = self._owned(owner, key)
            self.sessions.move_to_end(key)
            entry.busy = True
        try:
            yield key, entry
        except BaseException:
            if fresh:
                with self.lock:
                    self.sessions.pop(key, None)
            raise
        finally:
            with self.lock:
                entry.touched, entry.busy = monotonic(), False


sessions = Sessions()
