"""Bounded admission control with provider bulkheads, RPM pacing, and step priority.

The controller is the single owner of execution capacity.  It is intentionally
small and run-loop local: every state transition happens synchronously inside
one event-loop call, so no lock is held while network I/O is performed (the
controller never performs I/O at all).

Lifecycle:

    ARRIVED -> ADMITTED -> FINISHED
        |          |
        |          +-> FAILED      (upstream error)
        |          +-> CANCELLED   (stream client disconnect)
        +-> QUEUED -> ADMITTED
              |
              +-> REJECTED         (queue full)
              +-> TIMED_OUT        (queue wait exceeded)
              +-> CANCELLED        (waiter cancelled / client gone)

Invariants, checked by tests and exposed through ``stats()``:

* ``active_total <= max_in_flight``
* ``active_by_provider[p] <= provider_limit[p]``
* ``active_by_backend[b] <= per_backend_limit[b]``
* ``queued_total <= max_queue_size``
* When ``provider_rpm_limits[p]`` is set, at most ``rpm_limit`` admissions
  occur per sliding ``rpm_window_s`` window on provider ``p``.

Queue ordering prefers higher ``priority`` (e.g. higher ``X-Agent-Step`` so
in-progress multi-turn trajectories finish before new turn-0 work starts),
preserving strict FIFO (lowest ``ticket_id``) within the same priority level.
"""
from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Deque, Mapping, Sequence

from .config import AdmissionConfig


class AdmissionState(str, Enum):
    ARRIVED = "arrived"
    QUEUED = "queued"
    ADMITTED = "admitted"
    FINISHED = "finished"
    REJECTED = "rejected"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"
    FAILED = "failed"


class AdmissionError(Exception):
    def __init__(self, backend_id: str, message: str) -> None:
        super().__init__(message)
        self.backend_id = backend_id


class AdmissionRejected(AdmissionError):
    """The bounded queue is full; the request was never queued."""


class AdmissionTimedOut(AdmissionError):
    """The request waited longer than ``queue_timeout_ms``."""


class AdmissionDeadlineExceeded(AdmissionError):
    """The whole-request deadline expired before the ticket was admitted."""


class ClientDisconnected(AdmissionError):
    """The client went away while its request was waiting for capacity."""


class AdmissionDraining(AdmissionError):
    """The target backend is draining and accepts no new execution work."""


@dataclass(eq=False)
class AdmissionTicket:
    ticket_id: int
    backend_id: str
    priority: int = 0
    state: AdmissionState = AdmissionState.ARRIVED
    arrived_at: float = field(default_factory=time.perf_counter)
    enqueued_at: float | None = None
    admitted_at: float | None = None
    finished_at: float | None = None
    future: asyncio.Future | None = None

    @property
    def queue_wait_s(self) -> float | None:
        if self.admitted_at is None:
            return None
        return max(0.0, self.admitted_at - self.arrived_at)

    @property
    def execution_s(self) -> float | None:
        if self.admitted_at is None or self.finished_at is None:
            return None
        return max(0.0, self.finished_at - self.admitted_at)


@dataclass(frozen=True)
class AdmissionStats:
    enabled: bool
    max_in_flight: int
    max_queue_size: int
    active_total: int
    queued_total: int
    active_by_backend: Mapping[str, int]
    queued_by_backend: Mapping[str, int]
    peak_active: int
    peak_queued: int
    active_by_provider: Mapping[str, int] = field(default_factory=dict)


class AdmissionController:
    def __init__(
        self,
        config: AdmissionConfig,
        backend_ids: Sequence[str],
        on_change: Callable[[], None] | None = None,
        *,
        provider_by_backend: Mapping[str, str] | None = None,
        provider_limits: Mapping[str, int] | None = None,
        target_limits: Mapping[str, int] | None = None,
        provider_rpm_limits: Mapping[str, int] | None = None,
        rpm_window_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not backend_ids:
            raise ValueError("admission controller needs at least one backend")
        self.config = config
        self._backend_ids = tuple(backend_ids)
        self._clock = clock
        self._rpm_window_s = float(rpm_window_s)
        self._limits = {
            bid: (
                target_limits[bid]
                if target_limits is not None and bid in target_limits
                else config.limit_for(bid)
            )
            for bid in self._backend_ids
        }
        self._provider_of: dict[str, str] = {
            bid: (
                provider_by_backend[bid]
                if provider_by_backend is not None and bid in provider_by_backend
                else bid
            )
            for bid in self._backend_ids
        }
        self._provider_limits: dict[str, int] = {}
        self._active_by_provider: dict[str, int] = {}
        self._provider_rpm_limits: dict[str, int | None] = {}
        self._provider_timestamps: dict[str, Deque[float]] = {}
        self._provider_cooldown_until: dict[str, float] = {}
        for bid in self._backend_ids:
            pid = self._provider_of[bid]
            if pid not in self._provider_limits:
                limit = (
                    provider_limits[pid]
                    if provider_limits is not None and pid in provider_limits
                    else config.max_in_flight
                )
                if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                    raise ValueError(
                        f"provider {pid!r} limit must be a positive integer"
                    )
                self._provider_limits[pid] = limit
                self._active_by_provider[pid] = 0
                rpm_limit = (
                    provider_rpm_limits.get(pid)
                    if provider_rpm_limits is not None
                    else None
                )
                self._provider_rpm_limits[pid] = rpm_limit
                self._provider_timestamps[pid] = deque()
                self._provider_cooldown_until[pid] = 0.0
        self._active: dict[str, int] = {bid: 0 for bid in self._backend_ids}
        self._queues: dict[str, Deque[AdmissionTicket]] = {
            bid: deque() for bid in self._backend_ids
        }
        self._active_total = 0
        self._queued_total = 0
        self._next_ticket_id = 0
        self._peak_active = 0
        self._peak_queued = 0
        self._on_change = on_change
        self._draining: set[str] = set()
        self._rpm_timer: asyncio.TimerHandle | None = None

    def set_on_change(self, callback: Callable[[], None] | None) -> None:
        self._on_change = callback

    def provider_for(self, backend_id: str) -> str:
        self._check_backend(backend_id)
        return self._provider_of[backend_id]

    def record_provider_rate_limit(
        self,
        provider_id: str,
        *,
        remaining_requests: int | None = None,
        retry_after_s: float | None = None,
    ) -> None:
        """Apply upstream 429 or zero-remaining rate-limit feedback to a provider."""
        if provider_id not in self._provider_limits:
            return
        now = self._clock()
        if retry_after_s is not None and retry_after_s > 0:
            until = now + float(retry_after_s)
            if until > self._provider_cooldown_until.get(provider_id, 0.0):
                self._provider_cooldown_until[provider_id] = until
        elif remaining_requests == 0:
            rpm_limit = self._provider_rpm_limits.get(provider_id)
            ts = self._provider_timestamps[provider_id]
            self._prune_rpm(provider_id, now)
            if rpm_limit is not None and len(ts) < rpm_limit:
                # Pad the window to the limit so the pacer waits for the oldest
                # real request (or a short protective cooldown) before firing again.
                pad_ts = ts[0] if ts else (now - self._rpm_window_s + 5.0)
                while len(ts) < rpm_limit:
                    ts.append(pad_ts)
            elif rpm_limit is None:
                self._provider_cooldown_until[provider_id] = max(
                    self._provider_cooldown_until.get(provider_id, 0.0),
                    now + 5.0,
                )
        self._schedule_rpm_drain()

    def is_provider_rate_limited(self, backend_id: str) -> bool:
        """Return True if the backend's provider is currently paced by RPM or cooldown."""
        self._check_backend(backend_id)
        pid = self._provider_of[backend_id]
        return not self._provider_rpm_ready(pid, self._clock())

    def estimated_provider_wait_s(self, backend_id: str) -> float:
        """Return estimated seconds until the backend's provider has RPM/cooldown capacity."""
        self._check_backend(backend_id)
        pid = self._provider_of[backend_id]
        delay = self._next_provider_ready_delay(pid, self._clock())
        return 0.0 if delay is None else max(0.0, delay)

    def mark_draining(self, backend_id: str) -> None:
        """Stop admitting new work for a backend that is being drained.

        Already admitted requests keep their capacity and queued tickets stay
        in the queue so they can finish; only new admissions are refused.
        """
        self._check_backend(backend_id)
        self._draining.add(backend_id)
        self._notify()

    def cancel_draining(self, backend_id: str) -> None:
        self._check_backend(backend_id)
        self._draining.discard(backend_id)
        self._notify()

    def is_draining(self, backend_id: str) -> bool:
        return backend_id in self._draining

    def add_backend(
        self,
        backend_id: str,
        limit: int | None = None,
        *,
        provider_id: str | None = None,
        provider_limit: int | None = None,
        provider_rpm_limit: int | None = None,
    ) -> None:
        """Add a backend to an existing controller; no I/O is performed."""
        if backend_id in self._queues:
            raise ValueError(f"backend already exists: {backend_id!r}")
        if limit is None:
            limit = self.config.max_in_flight
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("backend limit must be a positive integer")
        if limit > self.config.max_in_flight:
            raise ValueError("backend limit exceeds max_in_flight")
        pid = provider_id or backend_id
        if pid not in self._provider_limits:
            p_lim = (
                provider_limit
                if provider_limit is not None
                else self.config.max_in_flight
            )
            if isinstance(p_lim, bool) or not isinstance(p_lim, int) or p_lim < 1:
                raise ValueError("provider limit must be a positive integer")
            if p_lim > self.config.max_in_flight:
                raise ValueError("provider limit exceeds max_in_flight")
            self._provider_limits[pid] = p_lim
            self._active_by_provider[pid] = 0
            self._provider_rpm_limits[pid] = provider_rpm_limit
            self._provider_timestamps[pid] = deque()
            self._provider_cooldown_until[pid] = 0.0
        self._backend_ids = self._backend_ids + (backend_id,)
        self._limits[backend_id] = limit
        self._provider_of[backend_id] = pid
        self._active[backend_id] = 0
        self._queues[backend_id] = deque()
        self._notify()

    def remove_backend(self, backend_id: str) -> None:
        """Remove an idle backend. Active/queued work must finish first."""
        self._check_backend(backend_id)
        if self._active[backend_id] or self._queues[backend_id]:
            raise ValueError(f"backend {backend_id!r} still has active or queued work")
        pid = self._provider_of.pop(backend_id)
        self._backend_ids = tuple(
            item for item in self._backend_ids if item != backend_id
        )
        del self._limits[backend_id]
        del self._active[backend_id]
        del self._queues[backend_id]
        self._draining.discard(backend_id)
        if pid not in self._provider_of.values():
            self._provider_limits.pop(pid, None)
            self._active_by_provider.pop(pid, None)
            self._provider_rpm_limits.pop(pid, None)
            self._provider_timestamps.pop(pid, None)
            self._provider_cooldown_until.pop(pid, None)
        self._notify()

    async def wait_idle(
        self, backend_id: str, timeout_s: float, poll_interval_s: float = 0.02
    ) -> bool:
        """Wait until a backend has no active or queued work."""
        self._check_backend(backend_id)
        deadline = time.monotonic() + timeout_s
        while True:
            if not self._active[backend_id] and not self._queues[backend_id]:
                return True
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(poll_interval_s)

    async def wait_all_idle(
        self, timeout_s: float, poll_interval_s: float = 0.02
    ) -> bool:
        deadline = time.monotonic() + timeout_s
        while True:
            if self._active_total == 0 and self._queued_total == 0:
                if self._rpm_timer is not None:
                    self._rpm_timer.cancel()
                    self._rpm_timer = None
                return True
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(poll_interval_s)

    # ------------------------------------------------------------------
    # acquisition
    # ------------------------------------------------------------------
    def try_acquire(
        self, backend_id: str, *, priority: int = 0
    ) -> AdmissionTicket | None:
        """Admit immediately if possible, otherwise return None."""
        self._check_backend(backend_id)
        if backend_id in self._draining:
            raise AdmissionDraining(backend_id, "backend is draining")
        ticket = self._new_ticket(backend_id, priority=priority)
        if not self.config.enabled or self._has_capacity(backend_id):
            self._admit(ticket)
            return ticket
        return None

    async def acquire(
        self,
        backend_id: str,
        deadline_at: float | None = None,
        *,
        priority: int = 0,
    ) -> AdmissionTicket:
        """Admit or queue the request, honouring queue bound, priority, RPM, and deadline."""
        self._check_backend(backend_id)
        if backend_id in self._draining:
            raise AdmissionDraining(backend_id, "backend is draining")
        ticket = self._new_ticket(backend_id, priority=priority)
        now = time.perf_counter()
        if deadline_at is not None and now >= deadline_at:
            ticket.state = AdmissionState.TIMED_OUT
            raise AdmissionDeadlineExceeded(
                backend_id, "request deadline expired before admission"
            )
        if not self.config.enabled or self._has_capacity(backend_id):
            self._admit(ticket)
            return ticket

        if self._queued_total >= self.config.max_queue_size:
            ticket.state = AdmissionState.REJECTED
            self._notify()
            raise AdmissionRejected(backend_id, "admission queue is full")

        wait_s = self.config.queue_timeout_ms / 1000.0
        if deadline_at is not None:
            remaining = deadline_at - now
            if remaining < wait_s:
                wait_s = remaining

        ticket.state = AdmissionState.QUEUED
        ticket.enqueued_at = time.perf_counter()
        self._enqueue_priority(self._queues[backend_id], ticket)
        self._queued_total += 1
        self._peak_queued = max(self._peak_queued, self._queued_total)
        ticket.future = asyncio.get_running_loop().create_future()
        self._schedule_rpm_drain()
        self._notify()

        try:
            if wait_s <= 0:
                raise asyncio.TimeoutError
            async with asyncio.timeout(wait_s):
                await asyncio.shield(ticket.future)
        except asyncio.TimeoutError:
            if self._remove_queued(ticket, AdmissionState.TIMED_OUT):
                if deadline_at is not None and time.perf_counter() >= deadline_at:
                    raise AdmissionDeadlineExceeded(
                        backend_id, "request deadline expired while queued"
                    ) from None
                raise AdmissionTimedOut(
                    backend_id, "admission queue wait timed out"
                ) from None
        except asyncio.CancelledError:
            if self._remove_queued(ticket, AdmissionState.CANCELLED):
                raise
            if ticket.state is AdmissionState.ADMITTED:
                self.release(ticket, AdmissionState.CANCELLED)
            raise

        return ticket

    def release(
        self,
        ticket: AdmissionTicket,
        state: AdmissionState = AdmissionState.FINISHED,
    ) -> bool:
        """Return capacity exactly once.  Idempotent for finished tickets."""
        if ticket.state is not AdmissionState.ADMITTED:
            return False
        if state not in (
            AdmissionState.FINISHED,
            AdmissionState.FAILED,
            AdmissionState.CANCELLED,
            AdmissionState.TIMED_OUT,
        ):
            raise ValueError(f"invalid release state: {state}")
        ticket.state = state
        ticket.finished_at = time.perf_counter()
        pid = self._provider_of[ticket.backend_id]
        self._active_total -= 1
        self._active[ticket.backend_id] -= 1
        self._active_by_provider[pid] -= 1
        if (
            self._active_total < 0
            or self._active[ticket.backend_id] < 0
            or self._active_by_provider[pid] < 0
        ):
            raise RuntimeError("admission accounting underflow")
        self._drain()
        self._notify()
        return True

    # ------------------------------------------------------------------
    # internals (synchronous; no I/O, no awaits)
    # ------------------------------------------------------------------
    def _new_ticket(self, backend_id: str, *, priority: int = 0) -> AdmissionTicket:
        ticket = AdmissionTicket(
            self._next_ticket_id, backend_id, priority=priority
        )
        self._next_ticket_id += 1
        return ticket

    @staticmethod
    def _enqueue_priority(
        queue: Deque[AdmissionTicket], ticket: AdmissionTicket
    ) -> None:
        """Insert ticket keeping descending priority, FIFO within same priority."""
        if not queue or ticket.priority <= queue[-1].priority:
            queue.append(ticket)
            return
        items = list(queue)
        inserted = False
        for idx, existing in enumerate(items):
            if ticket.priority > existing.priority:
                items.insert(idx, ticket)
                inserted = True
                break
        if not inserted:
            items.append(ticket)
        queue.clear()
        queue.extend(items)

    def _check_backend(self, backend_id: str) -> None:
        if backend_id not in self._queues:
            raise KeyError(f"unknown backend: {backend_id}")

    def _prune_rpm(self, provider_id: str, now: float) -> None:
        ts = self._provider_timestamps[provider_id]
        cutoff = now - self._rpm_window_s
        while ts and ts[0] <= cutoff:
            ts.popleft()

    def _provider_rpm_ready(self, provider_id: str, now: float) -> bool:
        if now < self._provider_cooldown_until.get(provider_id, 0.0):
            return False
        rpm_limit = self._provider_rpm_limits.get(provider_id)
        if rpm_limit is None:
            return True
        self._prune_rpm(provider_id, now)
        return len(self._provider_timestamps[provider_id]) < rpm_limit

    def _next_provider_ready_delay(
        self, provider_id: str, now: float
    ) -> float | None:
        delays: list[float] = []
        cooldown_until = self._provider_cooldown_until.get(provider_id, 0.0)
        if now < cooldown_until:
            delays.append(cooldown_until - now)
        rpm_limit = self._provider_rpm_limits.get(provider_id)
        if rpm_limit is not None:
            self._prune_rpm(provider_id, now)
            ts = self._provider_timestamps[provider_id]
            if len(ts) >= rpm_limit and ts:
                delays.append(max(0.001, (ts[0] + self._rpm_window_s) - now))
        return max(delays) if delays else None

    def _has_concurrency_capacity(self, backend_id: str) -> bool:
        pid = self._provider_of[backend_id]
        return (
            self._active_total < self.config.max_in_flight
            and self._active_by_provider[pid] < self._provider_limits[pid]
            and self._active[backend_id] < self._limits[backend_id]
        )

    def _has_capacity(self, backend_id: str) -> bool:
        pid = self._provider_of[backend_id]
        return self._has_concurrency_capacity(backend_id) and self._provider_rpm_ready(
            pid, self._clock()
        )

    def _admit(self, ticket: AdmissionTicket) -> None:
        pid = self._provider_of[ticket.backend_id]
        ticket.state = AdmissionState.ADMITTED
        ticket.admitted_at = time.perf_counter()
        self._active_total += 1
        self._active[ticket.backend_id] += 1
        self._active_by_provider[pid] += 1
        if self._provider_rpm_limits.get(pid) is not None:
            self._provider_timestamps[pid].append(self._clock())
        self._peak_active = max(self._peak_active, self._active_total)
        if ticket.future is not None and not ticket.future.done():
            ticket.future.set_result(None)
        self._notify()

    def _remove_queued(
        self, ticket: AdmissionTicket, state: AdmissionState
    ) -> bool:
        if ticket.state is not AdmissionState.QUEUED:
            return False
        try:
            self._queues[ticket.backend_id].remove(ticket)
        except ValueError:
            return False
        ticket.state = state
        self._queued_total -= 1
        if self._queued_total < 0:
            raise RuntimeError("admission queue accounting underflow")
        self._notify()
        return True

    def _drain(self) -> None:
        # Admit highest-priority (tie-broken by oldest ticket_id) eligible waiters.
        while self._active_total < self.config.max_in_flight:
            candidate: AdmissionTicket | None = None
            for backend_id, queue in self._queues.items():
                if not queue:
                    continue
                if not self._has_capacity(backend_id):
                    continue
                head = queue[0]
                if candidate is None or (
                    -head.priority,
                    head.ticket_id,
                ) < (-candidate.priority, candidate.ticket_id):
                    candidate = head
            if candidate is None:
                break
            queue = self._queues[candidate.backend_id]
            queue.popleft()
            self._queued_total -= 1
            if self._queued_total < 0:
                raise RuntimeError("admission queue accounting underflow")
            self._admit(candidate)
        self._schedule_rpm_drain()

    def _schedule_rpm_drain(self) -> None:
        if self._rpm_timer is not None:
            self._rpm_timer.cancel()
            self._rpm_timer = None
        if self._queued_total == 0:
            return
        now = self._clock()
        soonest: float | None = None
        for backend_id, queue in self._queues.items():
            if not queue or not self._has_concurrency_capacity(backend_id):
                continue
            delay = self._next_provider_ready_delay(self._provider_of[backend_id], now)
            if delay is not None and (soonest is None or delay < soonest):
                soonest = delay
        if soonest is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._rpm_timer = loop.call_later(soonest + 0.005, self._on_rpm_timer)

    def _on_rpm_timer(self) -> None:
        self._rpm_timer = None
        self._drain()
        self._notify()

    def _notify(self) -> None:
        if self._on_change is not None:
            self._on_change()

    # ------------------------------------------------------------------
    # introspection
    # ------------------------------------------------------------------
    def stats(self) -> AdmissionStats:
        return AdmissionStats(
            enabled=self.config.enabled,
            max_in_flight=self.config.max_in_flight,
            max_queue_size=self.config.max_queue_size,
            active_total=self._active_total,
            queued_total=self._queued_total,
            active_by_backend=dict(self._active),
            queued_by_backend={
                backend_id: len(queue) for backend_id, queue in self._queues.items()
            },
            peak_active=self._peak_active,
            peak_queued=self._peak_queued,
            active_by_provider=dict(self._active_by_provider),
        )

    @property
    def backend_ids(self) -> tuple[str, ...]:
        return self._backend_ids


async def acquire_with_disconnect(
    controller: AdmissionController,
    request,
    backend_id: str,
    poll_interval_s: float = 0.05,
    deadline_at: float | None = None,
    *,
    priority: int = 0,
) -> AdmissionTicket:
    """Acquire capacity while watching for a client disconnect."""
    task = asyncio.create_task(
        controller.acquire(backend_id, deadline_at=deadline_at, priority=priority),
        name=f"admission-{backend_id}",
    )
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=poll_interval_s)
            if task in done:
                return task.result()
            try:
                disconnected = await request.is_disconnected()
            except Exception:
                disconnected = True
            if disconnected:
                await _discard_task(task, controller)
                raise ClientDisconnected(
                    backend_id, "client disconnected while waiting for capacity"
                )
    except asyncio.CancelledError:
        await _discard_task(task, controller)
        raise


async def _discard_task(task: asyncio.Task, controller: AdmissionController) -> None:
    """Cancel an admission task and return capacity if it was already admitted."""
    task.cancel()
    try:
        ticket = await task
    except (asyncio.CancelledError, AdmissionError):
        return
    except Exception:
        return
    controller.release(ticket, AdmissionState.CANCELLED)
