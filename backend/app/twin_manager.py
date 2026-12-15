"""Per-browser-session twins with a pre-settled template, capacity limits and idle eviction."""

import logging
import threading
import time

from app.config import Settings
from sim.twin import TwinSession

logger = logging.getLogger(__name__)


class TwinManager:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._sessions: dict[str, TwinSession] = {}
        self._drivers: dict[str, str] = {}
        self._template: TwinSession | None = None
        self._template_lock = threading.Lock()
        self._lock = threading.Lock()

    @property
    def count(self) -> int:
        return len(self._sessions)

    def warm_up(self) -> None:
        """Settle one twin at start-up so new visitors get a clone in milliseconds, not seconds."""
        self._template_twin()

    def _template_twin(self) -> TwinSession:
        with self._template_lock:
            if self._template is None:
                self._template = TwinSession("template")
            return self._template

    def get(self, session_id: str) -> TwinSession | None:
        with self._lock:
            return self._sessions.get(session_id)

    def get_or_create(self, session_id: str) -> tuple[TwinSession, list[TwinSession]]:
        with self._lock:
            twin = self._sessions.get(session_id)
            if twin is not None:
                twin.last_seen = time.time()
                return twin, []
        fresh = self._new_twin(session_id)
        with self._lock:
            existing = self._sessions.get(session_id)
            if existing is not None:
                return existing, []
            evicted = self._evict_for_capacity()
            self._sessions[session_id] = fresh
        logger.info("session %s opened (%d active)", session_id, self.count)
        return fresh, evicted

    def replace(self, session_id: str) -> tuple[TwinSession | None, TwinSession]:
        fresh = self._new_twin(session_id)
        with self._lock:
            previous = self._sessions.get(session_id)
            self._sessions[session_id] = fresh
        return previous, fresh

    def evict_idle(self) -> list[TwinSession]:
        cutoff = time.time() - self.settings.session_idle_timeout_s
        with self._lock:
            idle = [sid for sid, twin in self._sessions.items() if twin.last_seen < cutoff]
            evicted = [self._sessions.pop(sid) for sid in idle]
            for sid in idle:
                self._drivers.pop(sid, None)
        if evicted:
            logger.info("evicted %d idle sessions", len(evicted))
        return evicted

    def claim_driver(self, session_id: str, token: str) -> bool:
        """Only one stream advances a twin; extra tabs on the same session just mirror it."""
        with self._lock:
            owner = self._drivers.setdefault(session_id, token)
            return owner == token

    def release_driver(self, session_id: str, token: str) -> None:
        with self._lock:
            if self._drivers.get(session_id) == token:
                del self._drivers[session_id]

    def _new_twin(self, session_id: str) -> TwinSession:
        twin = self._template_twin().clone(session_id)
        twin.speed = self.settings.default_speed
        return twin

    def _evict_for_capacity(self) -> list[TwinSession]:
        evicted = []
        while len(self._sessions) >= self.settings.max_sessions:
            oldest_id = min(self._sessions, key=lambda sid: self._sessions[sid].last_seen)
            evicted.append(self._sessions.pop(oldest_id))
            self._drivers.pop(oldest_id, None)
        return evicted
