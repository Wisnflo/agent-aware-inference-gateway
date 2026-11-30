"""Per-backend EWMA TTFT tracker and half-open circuit breaker (v0.4).

Tracks observed streaming TTFT (exponentially weighted moving average) and
consecutive upstream errors/timeouts so slow or degraded backends can be
isolated before they drag down multi-turn Agent tail latency.

All state transitions are synchronous inside the event loop (zero I/O, zero
locks held across awaits).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable


@dataclass
class _CircuitEntry:
    state: str = "closed"  # "closed" | "open" | "half_open"
    ewma_ttft_ms: float | None = None
    consecutive_errors: int = 0
    consecutive_slow: int = 0
    opened_at: float = 0.0
    half_open_probe_in_flight: bool = False
    trips: int = 0


class BackendCircuitTracker:
    """EWMA TTFT + half-open circuit breaker per backend/target."""

    def __init__(
        self,
        *,
        ewma_alpha: float = 0.25,
        error_threshold: int = 3,
        slow_ttft_ms: float = 0.0,
        slow_threshold: int = 3,
        open_cooldown_s: float = 15.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._alpha = ewma_alpha
        self._error_threshold = max(1, error_threshold)
        self._slow_ttft_ms = max(0.0, slow_ttft_ms)
        self._slow_threshold = max(1, slow_threshold)
        self._open_cooldown_s = max(0.01, open_cooldown_s)
        self._clock = clock
        self._entries: dict[str, _CircuitEntry] = {}

    def _entry(self, backend_id: str) -> _CircuitEntry:
        entry = self._entries.get(backend_id)
        if entry is None:
            entry = _CircuitEntry()
            self._entries[backend_id] = entry
        return entry

    def is_available(self, backend_id: str) -> bool:
        """Return True if routing may select this backend right now."""
        entry = self._entries.get(backend_id)
        if entry is None or entry.state == "closed":
            return True
        now = self._clock()
        if entry.state == "open":
            if now - entry.opened_at >= self._open_cooldown_s:
                entry.state = "half_open"
                entry.half_open_probe_in_flight = False
                return True
            return False
        # half_open: allow only a single probe request at a time.
        return not entry.half_open_probe_in_flight

    def acquire_probe_if_half_open(self, backend_id: str) -> bool:
        """Mark the single half-open probe slot occupied when dispatching."""
        entry = self._entries.get(backend_id)
        if entry is None or entry.state != "half_open":
            return False
        entry.half_open_probe_in_flight = True
        return True

    def record_ttft(self, backend_id: str, ttft_ms: float) -> None:
        if ttft_ms < 0:
            return
        entry = self._entry(backend_id)
        if entry.ewma_ttft_ms is None:
            entry.ewma_ttft_ms = float(ttft_ms)
        else:
            entry.ewma_ttft_ms = (
                self._alpha * float(ttft_ms)
                + (1.0 - self._alpha) * entry.ewma_ttft_ms
            )
        if self._slow_ttft_ms > 0 and entry.ewma_ttft_ms > self._slow_ttft_ms:
            entry.consecutive_slow += 1
            if entry.consecutive_slow >= self._slow_threshold and entry.state == "closed":
                self._trip_open(entry)
        else:
            entry.consecutive_slow = 0

    def record_success(self, backend_id: str) -> None:
        entry = self._entry(backend_id)
        entry.consecutive_errors = 0
        if entry.state == "half_open":
            entry.state = "closed"
            entry.half_open_probe_in_flight = False
            entry.consecutive_slow = 0

    def record_error(self, backend_id: str) -> None:
        entry = self._entry(backend_id)
        entry.consecutive_errors += 1
        if entry.state == "half_open":
            self._trip_open(entry)
        elif entry.state == "closed" and entry.consecutive_errors >= self._error_threshold:
            self._trip_open(entry)

    def _trip_open(self, entry: _CircuitEntry) -> None:
        entry.state = "open"
        entry.opened_at = self._clock()
        entry.half_open_probe_in_flight = False
        entry.trips += 1

    def ewma_ttft_map(self) -> dict[str, float]:
        return {
            bid: entry.ewma_ttft_ms
            for bid, entry in self._entries.items()
            if entry.ewma_ttft_ms is not None
        }

    def available_ids(self, candidate_ids: set[str]) -> set[str]:
        """Filter out open circuits; preserve candidates if every single one is open."""
        filtered = {bid for bid in candidate_ids if self.is_available(bid)}
        return filtered if filtered else set(candidate_ids)

    def snapshot(self) -> dict[str, dict[str, object]]:
        return {
            bid: {
                "state": entry.state,
                "ewma_ttft_ms": (
                    round(entry.ewma_ttft_ms, 2)
                    if entry.ewma_ttft_ms is not None
                    else None
                ),
                "consecutive_errors": entry.consecutive_errors,
                "trips": entry.trips,
            }
            for bid, entry in self._entries.items()
        }
