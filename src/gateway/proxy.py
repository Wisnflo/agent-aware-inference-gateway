"""HTTP/SSE proxying with bounded admission, deadlines and safe failover.

Execution phases tracked per attempt:

* NOT_DISPATCHED - no upstream request has been sent;
* AWAITING_HEADERS - request bytes may have been sent, response headers not seen;
* HEADERS_RECEIVED - upstream answered; no retry from here on;
* STREAMING - bytes already forwarded to the client; never retry.

Only ``ConnectError`` / ``ConnectTimeout`` before any request bytes are known
to have been sent are retried.  A read timeout, protocol error, upstream 5xx or
mid-stream failure is treated as an unknown execution outcome and is never
retried automatically.

Deadlines are monotonic absolute timestamps.  The total request deadline is
fixed at arrival and is never reset by queueing, retries or failover.  The
execution deadline is fixed at first admission and is also never reset.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import suppress
from dataclasses import dataclass

import httpx
from starlette.requests import ClientDisconnect as StarletteClientDisconnect
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse

from .admission import (
    AdmissionController,
    AdmissionDeadlineExceeded,
    AdmissionDraining,
    AdmissionRejected,
    AdmissionState,
    AdmissionTicket,
    AdmissionTimedOut,
    ClientDisconnected,
    acquire_with_disconnect,
)
from .backends import Backend, BackendPool
from .circuit import BackendCircuitTracker
from .config import GatewayConfig
from .metrics import Metrics
from .middleware import REQUEST_ID_HEADER
from .models import (
    ROUTE_ANTHROPIC_MESSAGES,
    ROUTE_CHAT_COMPLETIONS,
    ROUTE_IMAGES_GENERATIONS,
    UsageObservation,
    extract_usage_observation,
)
from .prefix import extract_prompt
from .router import (
    NoHealthyBackend,
    Router,
    RoutingDecision,
    filter_eligible_ids,
    session_fingerprint,
)
from .sse import SSEEventDecoder, first_content

logger = logging.getLogger("gateway.proxy")

HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}
# Gateway-internal headers; they must not leak into upstream logs.
INTERNAL_HEADERS = {
    "x-session-id",
    "x-agent-run-id",
    "x-agent-step",
    "x-agent-priority",
}
PASS_RESPONSE_HEADERS = {"content-type", "cache-control", "etag", "last-modified"}

RETRY_AFTER_SECONDS = 1
NO_BACKEND = Backend(id="none", base_url="")


def _error(
    status: int,
    kind: str,
    message: str,
    *,
    error_extra: dict | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    payload: dict = {"error": {"type": kind, "message": message}}
    if error_extra:
        payload["error"].update(error_extra)
    return JSONResponse(payload, status_code=status, headers=headers)


class _AttemptTimeout(Exception):
    """The execution/total deadline expired while waiting for upstream data."""


class _ClientGone(Exception):
    """The client disconnected while the gateway awaited upstream data."""


class _BodyTooLarge(Exception):
    """The request body exceeded the configured byte cap."""


@dataclass(frozen=True)
class _ParsedBodyMeta:
    logical_model: str | None = None
    stream: bool = False
    has_vision: bool = False
    required_capabilities: frozenset[str] = frozenset({"text"})
    prompt_text: str = ""
    message_count: int = 0


def _inspect_body(route: str, body: bytes) -> _ParsedBodyMeta:
    """Extract model, stream flag, multimodal capabilities, turn depth, and safe text prompt."""
    if route == ROUTE_IMAGES_GENERATIONS:
        model = None
        if body:
            try:
                data = json.loads(body)
                if isinstance(data, dict) and isinstance(data.get("model"), str):
                    model = data["model"].strip() or None
            except (ValueError, RecursionError, UnicodeDecodeError):
                pass
        return _ParsedBodyMeta(
            logical_model=model,
            stream=False,
            has_vision=False,
            required_capabilities=frozenset({"image_generation"}),
            prompt_text="",
            message_count=0,
        )

    model = None
    stream = False
    has_vision = False
    message_count = 0
    if body:
        try:
            data = json.loads(body)
        except (ValueError, RecursionError, UnicodeDecodeError):
            data = None
        if isinstance(data, dict):
            raw_model = data.get("model")
            if isinstance(raw_model, str) and raw_model.strip():
                model = raw_model.strip()
            stream = bool(data.get("stream") is True)
            messages = data.get("messages")
            if isinstance(messages, list):
                message_count = len(messages)
                for msg in messages:
                    if not isinstance(msg, dict):
                        continue
                    content = msg.get("content")
                    if isinstance(content, list):
                        for item in content:
                            if not isinstance(item, dict):
                                continue
                            item_type = item.get("type")
                            if (
                                item_type in ("image_url", "input_image", "image")
                                or "image_url" in item
                            ):
                                has_vision = True
                                break
                    if has_vision:
                        break

    required_caps = frozenset({"vision"}) if has_vision else frozenset({"text"})
    prompt_text = extract_prompt(route, body)
    return _ParsedBodyMeta(
        logical_model=model,
        stream=stream,
        has_vision=has_vision,
        required_capabilities=required_caps,
        prompt_text=prompt_text,
        message_count=message_count,
    )


def _prepare_upstream_body(
    route: str, body: bytes, backend: Backend, *, stream: bool
) -> bytes:
    """Rewrite upstream model name or inject stream_options only when configured."""
    needs_model = backend.upstream_model is not None
    needs_include_usage = (
        backend.inject_stream_include_usage
        and stream
        and route == ROUTE_CHAT_COMPLETIONS
    )
    if not needs_model and not needs_include_usage:
        return body
    try:
        data = json.loads(body)
    except (ValueError, RecursionError, UnicodeDecodeError):
        return body
    if not isinstance(data, dict):
        return body
    changed = False
    if needs_model and data.get("model") != backend.upstream_model:
        data["model"] = backend.upstream_model
        changed = True
    if needs_include_usage:
        existing = data.get("stream_options")
        if isinstance(existing, dict):
            if existing.get("include_usage") is not True:
                data["stream_options"] = {**existing, "include_usage": True}
                changed = True
        else:
            data["stream_options"] = {"include_usage": True}
            changed = True
    if not changed:
        return body
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _extract_priority(
    request: Request,
    *,
    message_count: int = 0,
    infer_from_messages: bool = False,
) -> int:
    """Resolve scheduling priority from explicit Agent headers or implicit turn depth."""
    raw_prio = request.headers.get("x-agent-priority")
    if raw_prio is not None:
        try:
            return int(raw_prio)
        except ValueError:
            pass
    raw_step = request.headers.get("x-agent-step")
    if raw_step is not None:
        try:
            return max(0, int(raw_step))
        except ValueError:
            pass
    if infer_from_messages and message_count >= 4:
        # Zero-invasion Agent progress inference for clients like Claude Code
        # that do not send custom X-Agent-Step headers.
        return min(32, message_count // 2)
    return 0


def _parse_rate_limit_headers(headers) -> tuple[int | None, float | None]:
    remaining: int | None = None
    for key in (
        "x-ratelimit-api_key-remaining-requests",
        "x-ratelimit-remaining-requests",
    ):
        raw = headers.get(key)
        if raw is not None:
            try:
                remaining = int(raw)
                break
            except ValueError:
                pass
    retry_after: float | None = None
    raw_ra = headers.get("retry-after")
    if raw_ra is not None:
        try:
            retry_after = float(raw_ra)
        except ValueError:
            retry_after = None
    return remaining, retry_after


@dataclass
class _StreamState:
    events: int = 0
    first_content_seen: bool = False
    disconnected: bool = False
    failed: bool = False
    timed_out: bool = False
    deadline_kind: str = "execution_timeout"
    response_status: int | None = None
    finalized: bool = False
    merged_usage: UsageObservation | None = None
    usage_recorded: bool = False
    prompt: str | None = None
    prefix_tokens: object = None


def _merge_usage(
    prev: UsageObservation | None, nxt: UsageObservation
) -> UsageObservation:
    """Merge repeated/split SSE usage events into one per-stream observation."""
    if prev is None:
        return nxt
    cached = nxt.cached_tokens if nxt.cached_tokens is not None else prev.cached_tokens
    fresh = (
        nxt.fresh_prompt_tokens
        if nxt.fresh_prompt_tokens is not None
        else prev.fresh_prompt_tokens
    )
    prompt = nxt.prompt_tokens if nxt.prompt_tokens is not None else prev.prompt_tokens
    completion = (
        nxt.completion_tokens
        if nxt.completion_tokens is not None
        else prev.completion_tokens
    )
    cost = nxt.cost if nxt.cost is not None else prev.cost
    mode = (
        nxt.cache_evidence_mode
        if nxt.cached_tokens is not None
        else prev.cache_evidence_mode
    )
    source = nxt.source_field if nxt.source_field is not None else prev.source_field
    return UsageObservation(
        prompt_tokens=prompt,
        completion_tokens=completion,
        cached_tokens=cached,
        fresh_prompt_tokens=fresh,
        cost=cost,
        cache_evidence_mode=mode,
        source_field=source,
    )


def _exception_is_timeout(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, BaseExceptionGroup):
        return bool(exc.exceptions) and all(
            _exception_is_timeout(child) for child in exc.exceptions
        )
    return False


class _FinalizingStreamingResponse(StreamingResponse):
    """StreamingResponse with an idempotent finalizer and stream deadline.

    Starlette cancels the body iterator when the client disconnects; the
    generator's state records that.  The response-level ``finally`` also covers
    a body iterator that never starts.  The deadline wraps the whole response
    send loop, so a slow client cannot extend execution beyond the budget.
    """

    def __init__(
        self,
        content,
        finalize,
        *,
        deadline_at: float,
        timeout_kind: str,
        state: _StreamState,
        **kwargs,
    ) -> None:
        super().__init__(content, **kwargs)
        self._finalize = finalize
        self._deadline_at = deadline_at
        self._timeout_kind = timeout_kind
        self._state = state

    async def __call__(self, scope, receive, send) -> None:
        try:
            remaining = self._deadline_at - time.perf_counter()
            if remaining <= 0:
                self._state.timed_out = True
                self._state.deadline_kind = self._timeout_kind
                # Headers have not been committed yet, so a real timeout status
                # is still possible.  The finalizer releases capacity and closes
                # the upstream response.
                self._state.response_status = 504
                with suppress(TimeoutError):
                    async with asyncio.timeout(0.05):
                        await _error(
                            504,
                            self._timeout_kind,
                            "execution deadline expired before streaming",
                        )(scope, receive, send)
                return
            try:
                async with asyncio.timeout(remaining):
                    await super().__call__(scope, receive, send)
            except TimeoutError:
                self._state.timed_out = True
                self._state.deadline_kind = self._timeout_kind
            except BaseExceptionGroup as group:
                if _exception_is_timeout(group):
                    self._state.timed_out = True
                    self._state.deadline_kind = self._timeout_kind
                else:
                    raise
        finally:
            await self._finalize()


class _DeadlineResponse(Response):
    """Keep the absolute budget and completion metrics around JSON send."""

    def __init__(
        self, *args, deadline_at: float, timeout_kind: str, on_finish, **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)
        self._deadline_at = deadline_at
        self._timeout_kind = timeout_kind
        self._on_finish = on_finish

    async def __call__(self, scope, receive, send) -> None:
        status = self.status_code
        reason = "completed"
        committed = False

        async def tracked_send(message) -> None:
            nonlocal committed
            if message["type"] == "http.response.start":
                # Once passed to the server, do not attempt replacement headers.
                committed = True
            await send(message)

        try:
            remaining = self._deadline_at - time.perf_counter()
            if remaining <= 0:
                status, reason = 504, "deadline"
                # The application can hand off an already-expired response.
                # Report a real 504 if writable, with bounded error-send grace.
                async with asyncio.timeout(0.05):
                    await _error(
                        504, self._timeout_kind, "deadline expired before sending"
                    )(scope, receive, send)
            else:
                async with asyncio.timeout(remaining):
                    await super().__call__(scope, receive, tracked_send)
        except TimeoutError:
            # Once headers are committed, no replacement body/status is safe.
            reason = "deadline"
            if not committed:
                status = 504
        except (asyncio.CancelledError, OSError):
            reason = "client_disconnect"
            if not committed:
                status = 499
            raise
        except Exception:
            reason = "error"
            if not committed:
                status = 500
            raise
        finally:
            self._on_finish(status, reason)


async def _complete_cleanup(coro) -> None:
    """Finish owned cleanup even if its waiter is cancelled again."""
    task = asyncio.create_task(coro)
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    task.result()
    if cancelled:
        raise asyncio.CancelledError


class Proxy:
    def __init__(
        self,
        config: GatewayConfig,
        pool: BackendPool,
        router: Router,
        metrics: Metrics,
        admission: AdmissionController,
        tokenizer=None,
        circuit: BackendCircuitTracker | None = None,
    ) -> None:
        self.config = config
        self.pool = pool
        self.router = router
        self.metrics = metrics
        self.admission = admission
        self.tokenizer = tokenizer
        self.circuit = circuit or BackendCircuitTracker()
        self.accepting = True

    def _route_body_cap(self, route: str) -> int:
        if self.config.hybrid_topology and route in (
            ROUTE_CHAT_COMPLETIONS,
            ROUTE_IMAGES_GENERATIONS,
            ROUTE_ANTHROPIC_MESSAGES,
        ):
            return self.config.max_multimodal_body_bytes
        return self.config.max_request_body_bytes

    async def handle(self, request: Request, route: str) -> Response:
        if not self.accepting:
            return _error(
                503,
                "shutting_down",
                "gateway is shutting down and accepts no new requests",
                headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
            )
        started = time.perf_counter()
        request_deadline = started + self.config.deadline.request_timeout_ms / 1000.0
        session_id = request.headers.get("x-session-id")
        read_limit = self._route_body_cap(route)

        declared = request.headers.get("content-length")
        if declared is not None:
            try:
                declared_bytes = int(declared)
            except ValueError:
                declared_bytes = None
            if declared_bytes is not None and declared_bytes > read_limit:
                self.metrics.request_body_rejected.labels(route).inc()
                return _error(
                    413,
                    "request_too_large",
                    f"request body exceeds {read_limit} bytes",
                )

        try:
            async with asyncio.timeout(
                max(0.000001, request_deadline - time.perf_counter())
            ):
                body = await self._read_body_limited(request, read_limit)
        except _BodyTooLarge:
            self.metrics.request_body_rejected.labels(route).inc()
            return _error(
                413,
                "request_too_large",
                f"request body exceeds {read_limit} bytes",
            )
        except TimeoutError:
            return self._no_backend_timeout(route, started, "request_deadline")
        except StarletteClientDisconnect:
            self._finish(route, NO_BACKEND, 499, started, None)
            return Response(status_code=499)

        meta = _inspect_body(route, body)
        if (
            route not in (ROUTE_IMAGES_GENERATIONS, ROUTE_ANTHROPIC_MESSAGES)
            and not meta.has_vision
            and len(body) > self.config.max_request_body_bytes
        ):
            self.metrics.request_body_rejected.labels(route).inc()
            return _error(
                413,
                "request_too_large",
                f"request body exceeds {self.config.max_request_body_bytes} bytes",
            )

        prompt = meta.prompt_text
        prefix_tokens = None
        if (
            self.tokenizer is not None
            and prompt
            and not meta.has_vision
            and route != ROUTE_IMAGES_GENERATIONS
            and getattr(self.router, "strategy", None)
            in ("prefix_affinity", "kv_cache_aware")
        ):
            prefix_tokens = await self.tokenizer.tokenize(
                prompt,
                remaining_s=max(0.0, request_deadline - time.perf_counter()),
            )

        healthy = self.circuit.available_ids(self.pool.healthy_ids())
        saturated = self._rpm_saturated_ids()
        eligible_ids, used_model_fallback = filter_eligible_ids(
            self.pool.backends,
            healthy,
            route=route,
            logical_model=meta.logical_model,
            required_capabilities=meta.required_capabilities,
            fallback_map=self.config.fallback_map,
            hybrid_topology=self.config.hybrid_topology,
            saturated_ids=saturated,
        )
        try:
            decision = self.router.decide(
                session_id,
                eligible_ids,
                prompt=prompt,
                loads=self._backend_loads(),
                prefix_tokens=prefix_tokens,
            )
            if decision.backend.draining:
                # A concurrent admin drain may have excluded the backend after
                # this routing decision was formed; re-route once.
                retry_healthy = healthy - {decision.backend.id}
                eligible_ids, used_model_fallback = filter_eligible_ids(
                    self.pool.backends,
                    retry_healthy,
                    route=route,
                    logical_model=meta.logical_model,
                    required_capabilities=meta.required_capabilities,
                    fallback_map=self.config.fallback_map,
                    hybrid_topology=self.config.hybrid_topology,
                    saturated_ids=saturated,
                )
                decision = self.router.decide(
                    session_id,
                    eligible_ids,
                    prompt=prompt,
                    loads=self._backend_loads(),
                    prefix_tokens=prefix_tokens,
                )
        except NoHealthyBackend:
            self.metrics.requests_total.labels(route, "503", NO_BACKEND.id).inc()
            self.metrics.request_duration.labels(route, NO_BACKEND.id).observe(
                time.perf_counter() - started
            )
            logger.warning(
                "proxy no healthy backend route=%s model=%s",
                route,
                meta.logical_model or "-",
            )
            return _error(
                503,
                "no_healthy_backend",
                "no healthy backend is available",
                headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
            )

        backend = decision.backend
        strategy = getattr(self.router, "strategy", "unknown")
        if used_model_fallback and meta.logical_model:
            self.metrics.model_fallbacks.labels(meta.logical_model, backend.id).inc()
        if decision.load_overflow:
            self.metrics.prefix_decisions.labels(strategy, "overflow").inc()
        elif decision.prefix_match_tokens:
            self.metrics.prefix_decisions.labels(
                strategy, "verified" if decision.cache_verified else "hit"
            ).inc()
            self.metrics.prefix_match_tokens.labels(backend.id).observe(
                decision.prefix_match_tokens
            )
        elif decision.prefix_match_chars:
            self.metrics.prefix_decisions.labels(
                strategy, "verified" if decision.cache_verified else "hit"
            ).inc()
            self.metrics.prefix_match_chars.labels(backend.id).observe(
                decision.prefix_match_chars
            )
        elif strategy in ("prefix_affinity", "kv_cache_aware") and backend.prefix_cache_enabled:
            self.metrics.prefix_decisions.labels(strategy, "fallback").inc()
        if decision.failover:
            self.metrics.routing_failovers.labels(
                decision.preferred_backend_id, backend.id
            ).inc()
            logger.warning(
                "proxy routing failover route=%s preferred=%s selected=%s session=%s",
                route,
                decision.preferred_backend_id,
                backend.id,
                session_fingerprint(session_id),
            )
        logger.info(
            "proxy start route=%s backend=%s session=%s",
            route,
            backend.id,
            session_fingerprint(session_id),
        )

        priority = _extract_priority(
            request,
            message_count=meta.message_count,
            infer_from_messages=self.config.hybrid_topology,
        )
        try:
            if priority:
                ticket = await self._acquire(
                    request, route, backend, request_deadline, priority=priority
                )
            else:
                ticket = await self._acquire(
                    request, route, backend, request_deadline
                )
        except AdmissionDraining:
            self.metrics.admission_rejected.labels(backend.id).inc()
            self.sync_capacity_metrics()
            return _error(
                503,
                "backend_draining",
                f"backend {backend.id} is draining",
                headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
            )
        except AdmissionRejected:
            self.metrics.admission_rejected.labels(backend.id).inc()
            self.sync_capacity_metrics()
            return self._reject(
                route, backend, started, "queue_full", "admission queue is full"
            )
        except AdmissionTimedOut:
            self.metrics.admission_timed_out.labels(backend.id).inc()
            self.sync_capacity_metrics()
            return self._reject(
                route,
                backend,
                started,
                "queue_timeout",
                "admission queue wait timed out",
            )
        except AdmissionDeadlineExceeded:
            self.metrics.execution_timeouts.labels(backend.id, "request_deadline").inc()
            self.sync_capacity_metrics()
            self._finish(route, backend, 504, started, None)
            return _error(
                504,
                "request_deadline",
                "request deadline expired while waiting for capacity",
            )
        except ClientDisconnected:
            self.metrics.admission_cancelled.labels(backend.id).inc()
            self.metrics.client_cancelled.labels(route, "queued").inc()
            self.sync_capacity_metrics()
            self._finish(route, backend, 499, started, None)
            logger.info(
                "proxy client disconnected while queued route=%s backend=%s",
                route,
                backend.id,
            )
            return Response(status_code=499)
        except asyncio.CancelledError:
            self.metrics.admission_cancelled.labels(backend.id).inc()
            self.sync_capacity_metrics()
            raise

        admitted_at = (
            ticket.admitted_at if ticket.admitted_at is not None else time.perf_counter()
        )
        exec_budget_ms = (
            backend.execution_timeout_ms
            if backend.execution_timeout_ms is not None
            else self.config.deadline.execution_timeout_ms
        )
        execution_deadline = min(
            request_deadline,
            admitted_at + exec_budget_ms / 1000.0,
        )
        if admitted_at >= request_deadline:
            return self._timeout_with_ticket(
                route,
                backend,
                ticket,
                started,
                "request_deadline",
                "request deadline expired before execution",
            )

        return await self._execute(
            request=request,
            route=route,
            session_id=session_id,
            body=body,
            meta=meta,
            priority=priority,
            started=started,
            request_deadline=request_deadline,
            execution_deadline=execution_deadline,
            decision=decision,
            ticket=ticket,
            prompt=prompt,
            prefix_tokens=prefix_tokens,
        )

    async def get_models(self, request: Request) -> Response:
        """Serve ``GET /v1/models`` (synthesized for hybrid, forwarded for legacy)."""
        if not self.accepting:
            return _error(503, "shutting_down", "gateway is shutting down")
        started = time.perf_counter()
        route = "v1_models"
        if self.config.hybrid_topology:
            seen: dict[str, dict] = {}
            for backend in self.pool.backends:
                if backend.logical_model not in seen:
                    seen[backend.logical_model] = {
                        "id": backend.logical_model,
                        "object": "model",
                        "owned_by": backend.provider_id,
                        "tier": backend.tier,
                        "capabilities": sorted(backend.capabilities),
                        "routes": sorted(backend.supported_routes),
                    }
            self._finish(route, NO_BACKEND, 200, started, None)
            return JSONResponse({"object": "list", "data": list(seen.values())})

        deadline = started + self.config.deadline.request_timeout_ms / 1000.0
        try:
            decision = self.router.decide(None, self.pool.healthy_ids())
        except NoHealthyBackend:
            self.metrics.requests_total.labels(route, "503", NO_BACKEND.id).inc()
            return _error(503, "no_healthy_backend", "no healthy backend is available")
        backend = decision.backend
        if backend.client is None:
            return _error(503, "no_healthy_backend", "backend client is not started")
        try:
            async with asyncio.timeout(max(0.000001, deadline - time.perf_counter())):
                models_path = "/models" if backend.base_url.endswith("/v1") else "/v1/models"
                response = await backend.client.get(
                    models_path,
                    headers={REQUEST_ID_HEADER: getattr(request.state, "request_id", "")},
                )
                raw = await response.aread()
        except TimeoutError:
            self._finish(route, backend, 504, started, None)
            return _error(504, "request_deadline", "request deadline expired")
        except httpx.HTTPError as exc:
            self.pool.mark_failure(backend.id, type(exc).__name__)
            self.metrics.upstream_errors.labels(backend.id, "stream").inc()
            self._finish(route, backend, 502, started, None)
            return _error(
                502, "upstream_error", f"backend {backend.id}: {type(exc).__name__}"
            )
        self._finish(route, backend, response.status_code, started, None)
        media_type = response.headers.get("content-type", "application/json").split(
            ";", 1
        )[0]
        return Response(
            content=raw,
            status_code=response.status_code,
            media_type=media_type,
            headers={"x-gateway-backend": backend.id},
        )

    async def _execute(
        self,
        *,
        request: Request,
        route: str,
        session_id: str | None,
        body: bytes,
        meta: _ParsedBodyMeta,
        priority: int = 0,
        started: float,
        request_deadline: float,
        execution_deadline: float,
        decision: RoutingDecision,
        ticket: AdmissionTicket,
        prompt: str | None,
        prefix_tokens=None,
    ) -> Response:
        upstream = None
        handed_off = False
        backend = decision.backend
        try:
            attempt = 0
            max_attempts = 1 + self.config.retry.max_retries
            retry_from: str | None = None

            while True:
                remaining = execution_deadline - time.perf_counter()
                if remaining <= 0:
                    return self._timeout_with_ticket(
                        route,
                        backend,
                        ticket,
                        started,
                        self._deadline_kind(request_deadline, execution_deadline),
                        "execution deadline expired before dispatch",
                    )

                try:
                    attempt_headers = self._upstream_headers(request, backend)
                    attempt_body = _prepare_upstream_body(
                        route, body, backend, stream=meta.stream
                    )
                    upstream_request = backend.client.build_request(
                        "POST",
                        self._upstream_path(request, route, backend),
                        content=attempt_body,
                        headers=attempt_headers,
                    )
                except Exception:
                    self._release(ticket, route, backend, AdmissionState.FAILED)
                    raise

                try:
                    upstream, upstream_started = await self._send_with_disconnect(
                        request, backend, upstream_request, remaining
                    )
                    break
                except _ClientGone:
                    self.metrics.client_cancelled.labels(route, "connecting").inc()
                    self._release(ticket, route, backend, AdmissionState.CANCELLED)
                    self._finish(route, backend, 499, started, None)
                    logger.info(
                        "proxy client disconnected before headers route=%s backend=%s",
                        route,
                        backend.id,
                    )
                    return Response(status_code=499)
                except _AttemptTimeout:
                    kind = self._deadline_kind(request_deadline, execution_deadline)
                    return self._timeout_with_ticket(
                        route,
                        backend,
                        ticket,
                        started,
                        kind,
                        "execution deadline expired before upstream headers",
                    )
                except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                    self.pool.mark_failure(backend.id, type(exc).__name__)
                    self.metrics.upstream_errors.labels(backend.id, "connect").inc()
                    self.metrics.upstream_disconnects.labels(
                        backend.id, "connect"
                    ).inc()
                    self._release(ticket, route, backend, AdmissionState.FAILED)
                    if retry_from is not None:
                        self.metrics.retry_results.labels(
                            retry_from, backend.id, "failed"
                        ).inc()
                    logger.warning(
                        "proxy connect failure route=%s backend=%s error=%s attempt=%d",
                        route,
                        backend.id,
                        type(exc).__name__,
                        attempt + 1,
                    )
                    if (
                        attempt + 1 >= max_attempts
                        or time.perf_counter() >= execution_deadline
                    ):
                        self._finish(route, backend, 502, started, None)
                        return _error(
                            502,
                            "upstream_connect_error",
                            f"backend {backend.id}: {type(exc).__name__}",
                        )

                    attempt += 1
                    self.metrics.retries.labels(backend.id, "connect").inc()
                    failed_backend = backend
                    healthy = self.pool.healthy_ids() - {failed_backend.id}
                    retry_eligible, _ = filter_eligible_ids(
                        self.pool.backends,
                        healthy,
                        route=route,
                        logical_model=meta.logical_model,
                        required_capabilities=meta.required_capabilities,
                        fallback_map=self.config.fallback_map,
                        hybrid_topology=self.config.hybrid_topology,
                        saturated_ids=self._rpm_saturated_ids(),
                    )
                    try:
                        next_decision = self.router.decide(
                            session_id,
                            retry_eligible,
                            prompt=prompt,
                            loads=self._backend_loads(),
                            prefix_tokens=prefix_tokens,
                        )
                    except NoHealthyBackend:
                        self.metrics.retry_results.labels(
                            failed_backend.id, "none", "no_backend"
                        ).inc()
                        self._finish(route, failed_backend, 502, started, None)
                        return _error(
                            502,
                            "upstream_connect_error",
                            "no healthy backend remains after connect failure",
                        )

                    next_backend = next_decision.backend
                    if (
                        next_decision.prefix_match_chars
                        or next_decision.prefix_match_tokens
                    ):
                        self.metrics.retry_prefix_preserved.labels(
                            getattr(self.router, "strategy", "unknown")
                        ).inc()
                    try:
                        if priority:
                            next_ticket = await self._acquire(
                                request,
                                route,
                                next_backend,
                                execution_deadline,
                                priority=priority,
                            )
                        else:
                            next_ticket = await self._acquire(
                                request, route, next_backend, execution_deadline
                            )
                    except AdmissionDraining:
                        self.metrics.retry_results.labels(
                            failed_backend.id, next_backend.id, "draining"
                        ).inc()
                        self.metrics.admission_rejected.labels(next_backend.id).inc()
                        self.sync_capacity_metrics()
                        return _error(
                            503,
                            "backend_draining",
                            f"backend {next_backend.id} is draining",
                            headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
                        )
                    except AdmissionRejected:
                        self.metrics.retry_results.labels(
                            failed_backend.id, next_backend.id, "rejected"
                        ).inc()
                        self.metrics.admission_rejected.labels(next_backend.id).inc()
                        self.sync_capacity_metrics()
                        return self._reject(
                            route,
                            next_backend,
                            started,
                            "queue_full",
                            "admission queue is full on retry target",
                        )
                    except AdmissionTimedOut:
                        self.metrics.retry_results.labels(
                            failed_backend.id, next_backend.id, "timed_out"
                        ).inc()
                        self.metrics.admission_timed_out.labels(next_backend.id).inc()
                        self.sync_capacity_metrics()
                        return self._reject(
                            route,
                            next_backend,
                            started,
                            "queue_timeout",
                            "admission queue wait timed out on retry target",
                        )
                    except AdmissionDeadlineExceeded:
                        kind = self._deadline_kind(request_deadline, execution_deadline)
                        self.metrics.retry_results.labels(
                            failed_backend.id, next_backend.id, "deadline"
                        ).inc()
                        self.metrics.execution_timeouts.labels(
                            next_backend.id, kind
                        ).inc()
                        self._finish(route, next_backend, 504, started, None)
                        return _error(
                            504,
                            kind,
                            "deadline expired while waiting for retry capacity",
                        )
                    except ClientDisconnected:
                        self.metrics.retry_results.labels(
                            failed_backend.id, next_backend.id, "cancelled"
                        ).inc()
                        self.metrics.client_cancelled.labels(route, "queued").inc()
                        self.metrics.admission_cancelled.labels(next_backend.id).inc()
                        self.sync_capacity_metrics()
                        self._finish(route, next_backend, 499, started, None)
                        return Response(status_code=499)

                    logger.info(
                        "proxy retry route=%s from=%s to=%s attempt=%d",
                        route,
                        failed_backend.id,
                        next_backend.id,
                        attempt,
                    )
                    retry_from = failed_backend.id
                    backend = next_backend
                    ticket = next_ticket
                    decision = next_decision
                    continue
                except httpx.HTTPError as exc:
                    # The request may have been received; do not retry.
                    self.pool.mark_failure(backend.id, type(exc).__name__)
                    self.metrics.upstream_errors.labels(backend.id, "stream").inc()
                    self.metrics.upstream_disconnects.labels(
                        backend.id, "connect"
                    ).inc()
                    self._release(ticket, route, backend, AdmissionState.FAILED)
                    self._finish(route, backend, 502, started, None)
                    logger.warning(
                        "proxy upstream protocol failure route=%s backend=%s error=%s",
                        route,
                        backend.id,
                        type(exc).__name__,
                    )
                    return _error(
                        502,
                        "upstream_error",
                        f"backend {backend.id}: {type(exc).__name__}",
                    )
                except asyncio.CancelledError:
                    self._release(ticket, route, backend, AdmissionState.CANCELLED)
                    raise

            if retry_from is not None:
                self.metrics.retry_results.labels(
                    retry_from,
                    backend.id,
                    "success" if upstream.status_code < 500 else "http_error",
                ).inc()
                retry_from = None

            self._observe_rate_limit(backend, upstream)
            # Record the prefix only after upstream headers prove the attempt
            # reached a prefix-cache-enabled backend.
            if backend.prefix_cache_enabled:
                self.router.record_prompt(prompt, backend.id, prefix_tokens)
            if upstream.status_code < 500:
                # Dynamic health also learns from successful business traffic;
                # a single 5xx remains request-specific and is not a health signal.
                self.pool.mark_business_success(backend.id)
                self.circuit.record_success(backend.id)

            content_type = upstream.headers.get("content-type", "")
            if upstream.status_code >= 500:
                # A business 5xx is request-specific; it is not a health failure.
                self.metrics.upstream_errors.labels(backend.id, "http_status").inc()
                self.circuit.record_error(backend.id)

            if "text/event-stream" in content_type.lower():
                state = _StreamState()
                timeout_kind = self._deadline_kind(request_deadline, execution_deadline)

                async def finalize() -> None:
                    await self._finalize_stream(
                        state,
                        upstream,
                        ticket,
                        backend,
                        route,
                        started,
                        upstream_started,
                    )

                response = _FinalizingStreamingResponse(
                    self._stream(
                        upstream,
                        backend,
                        route,
                        started,
                        state,
                        prompt,
                        prefix_tokens,
                    ),
                    finalize,
                    deadline_at=execution_deadline,
                    timeout_kind=timeout_kind,
                    state=state,
                    status_code=upstream.status_code,
                    headers=self._response_headers(upstream, backend, ticket),
                )
                handed_off = True
                return response

            exit_state = AdmissionState.FAILED
            try:
                raw = await self._read_with_disconnect(
                    request, upstream, execution_deadline - time.perf_counter()
                )
                self._observe_json_usage(
                    backend, raw, content_type, prompt, prefix_tokens
                )
                self.metrics.upstream_duration.labels(route, backend.id).observe(
                    time.perf_counter() - upstream_started
                )
                response_headers = self._response_headers(upstream, backend, ticket)
                exit_state = AdmissionState.FINISHED
            except _AttemptTimeout:
                exit_state = AdmissionState.TIMED_OUT
                return self._timeout_with_ticket(
                    route,
                    backend,
                    ticket,
                    started,
                    self._deadline_kind(request_deadline, execution_deadline),
                    "execution deadline expired while reading the body",
                )
            except httpx.HTTPError as exc:
                self.pool.mark_failure(backend.id, type(exc).__name__)
                self.metrics.upstream_errors.labels(backend.id, "stream").inc()
                self.metrics.upstream_disconnects.labels(backend.id, "body").inc()
                self._finish(route, backend, 502, started, None)
                return _error(
                    502, "upstream_error", f"backend {backend.id}: {type(exc).__name__}"
                )
            except _ClientGone:
                exit_state = AdmissionState.CANCELLED
                self.metrics.client_cancelled.labels(route, "body").inc()
                self._finish(route, backend, 499, started, None)
                return Response(status_code=499)
            except asyncio.CancelledError:
                exit_state = AdmissionState.CANCELLED
                self.metrics.client_cancelled.labels(route, "body").inc()
                raise
            finally:
                # Capacity never depends on the success of statistics or close I/O.
                self._release(ticket, route, backend, exit_state)

            timeout_kind = self._deadline_kind(request_deadline, execution_deadline)

            def finish_send(status: int, reason: str) -> None:
                if reason == "deadline":
                    self.metrics.execution_timeouts.labels(
                        backend.id, timeout_kind
                    ).inc()
                elif reason == "client_disconnect":
                    self.metrics.client_cancelled.labels(route, "sending").inc()
                self._finish(route, backend, status, started, None)

            return _DeadlineResponse(
                content=raw,
                status_code=upstream.status_code,
                headers=response_headers,
                deadline_at=execution_deadline,
                timeout_kind=timeout_kind,
                on_finish=finish_send,
            )
        finally:
            if not handed_off:
                try:
                    self._release(ticket, route, backend, AdmissionState.FAILED)
                finally:
                    if upstream is not None:
                        await self._aclose(upstream)

    async def _read_body_limited(self, request: Request, limit: int) -> bytes:
        """Read a request body without buffering more than the configured cap."""
        chunks: list[bytes] = []
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > limit:
                raise _BodyTooLarge
            chunks.append(chunk)
        return b"".join(chunks)

    def _observe_rate_limit(self, backend: Backend, upstream: httpx.Response) -> None:
        remaining, retry_after = _parse_rate_limit_headers(upstream.headers)
        if upstream.status_code == 429:
            self.metrics.upstream_rate_limited.labels(backend.provider_id).inc()
            self.admission.record_provider_rate_limit(
                backend.provider_id,
                remaining_requests=0,
                retry_after_s=retry_after if retry_after is not None else 5.0,
            )
        elif remaining == 0:
            self.metrics.upstream_rate_limited.labels(backend.provider_id).inc()
            self.admission.record_provider_rate_limit(
                backend.provider_id,
                remaining_requests=0,
                retry_after_s=retry_after,
            )

    async def _acquire(
        self,
        request: Request,
        route: str,
        backend: Backend,
        request_deadline: float,
        *,
        priority: int = 0,
    ) -> AdmissionTicket:
        if time.perf_counter() >= request_deadline:
            raise AdmissionDeadlineExceeded(
                backend.id, "request deadline expired before admission"
            )
        ticket = self.admission.try_acquire(backend.id, priority=priority)
        if ticket is None:
            if self.admission.is_provider_rate_limited(backend.id):
                self.metrics.rpm_paced.labels(backend.provider_id).inc()
            ticket = await acquire_with_disconnect(
                self.admission,
                request,
                backend.id,
                deadline_at=request_deadline,
                priority=priority,
            )
        try:
            self.metrics.admission_admitted.labels(backend.id).inc()
            self.metrics.queue_wait.labels(backend.id).observe(
                ticket.queue_wait_s or 0.0
            )
            self.sync_capacity_metrics()
        except BaseException:
            self.admission.release(ticket, AdmissionState.FAILED)
            raise
        return ticket

    async def _send_with_disconnect(
        self,
        request: Request,
        backend: Backend,
        upstream_request: httpx.Request,
        remaining: float,
    ) -> tuple[httpx.Response, float]:
        send_task = asyncio.create_task(
            backend.client.send(upstream_request, stream=True),
            name=f"upstream-send-{backend.id}",
        )
        upstream_started = time.perf_counter()
        transferred = False
        try:
            async with asyncio.timeout(remaining):
                while True:
                    done, _ = await asyncio.wait({send_task}, timeout=0.05)
                    if done:
                        response = send_task.result()
                        transferred = True
                        return response, upstream_started
                    if await request.is_disconnected():
                        raise _ClientGone()
        except TimeoutError:
            raise _AttemptTimeout() from None
        finally:
            if not transferred:
                await _complete_cleanup(self._discard_send(send_task))

    async def _discard_send(self, task: asyncio.Task) -> None:
        task.cancel()
        try:
            response = await task
        except (asyncio.CancelledError, Exception):
            return
        # cancel() is a no-op once the task has returned headers. Its result
        # still belongs to us until explicitly transferred to the caller.
        await self._aclose(response)

    async def _read_with_disconnect(
        self, request: Request, upstream: httpx.Response, remaining: float
    ) -> bytes:
        task = asyncio.create_task(upstream.aread(), name="upstream-json-body")
        try:
            async with asyncio.timeout(max(0, remaining)):
                while True:
                    done, _ = await asyncio.wait({task}, timeout=0.05)
                    if done:
                        return task.result()
                    if await request.is_disconnected():
                        raise _ClientGone()
        except TimeoutError:
            raise _AttemptTimeout() from None
        finally:
            await _complete_cleanup(self._discard_read(task))

    @staticmethod
    async def _discard_read(task: asyncio.Task) -> None:
        task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await task

    def _timeout_with_ticket(
        self,
        route: str,
        backend: Backend,
        ticket: AdmissionTicket,
        started: float,
        kind: str,
        message: str,
    ) -> JSONResponse:
        self.metrics.execution_timeouts.labels(backend.id, kind).inc()
        self._release(ticket, route, backend, AdmissionState.TIMED_OUT)
        self._finish(route, backend, 504, started, None)
        logger.warning(
            "proxy deadline exceeded route=%s backend=%s kind=%s",
            route,
            backend.id,
            kind,
        )
        return _error(504, kind, message)

    def _no_backend_timeout(
        self, route: str, started: float, kind: str
    ) -> JSONResponse:
        self.metrics.execution_timeouts.labels(NO_BACKEND.id, kind).inc()
        self.metrics.requests_total.labels(route, "504", NO_BACKEND.id).inc()
        self.metrics.request_duration.labels(route, NO_BACKEND.id).observe(
            time.perf_counter() - started
        )
        return _error(504, kind, "request deadline expired while reading the request")

    def _reject(
        self,
        route: str,
        backend: Backend,
        started: float,
        kind: str,
        message: str,
    ) -> JSONResponse:
        self._finish(route, backend, 429, started, None)
        logger.info(
            "proxy admission rejected route=%s backend=%s kind=%s",
            route,
            backend.id,
            kind,
        )
        return _error(
            429,
            kind,
            message,
            error_extra={"retry_after_ms": RETRY_AFTER_SECONDS * 1000},
            headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
        )

    def _release(
        self,
        ticket: AdmissionTicket,
        route: str,
        backend: Backend,
        state: AdmissionState,
    ) -> None:
        if ticket.state is not AdmissionState.ADMITTED:
            return
        execution_s = time.perf_counter() - (ticket.admitted_at or time.perf_counter())
        if not self.admission.release(ticket, state):
            return
        self.metrics.backend_execution.labels(route, backend.id).observe(
            max(0.0, execution_s)
        )
        self.sync_capacity_metrics()

    def _finish(
        self,
        route: str,
        backend: Backend,
        status: int,
        started: float,
        upstream_started: float | None,
    ) -> None:
        now = time.perf_counter()
        self.metrics.requests_total.labels(route, str(status), backend.id).inc()
        self.metrics.request_duration.labels(route, backend.id).observe(now - started)
        if upstream_started is not None:
            self.metrics.upstream_duration.labels(route, backend.id).observe(
                now - upstream_started
            )
        logger.info(
            "proxy done route=%s backend=%s status=%s duration_ms=%.2f",
            route,
            backend.id,
            status,
            (now - started) * 1000.0,
        )

    async def _stream(
        self,
        upstream: httpx.Response,
        backend: Backend,
        route: str,
        started: float,
        state: _StreamState,
        prompt: str | None = None,
        prefix_tokens=None,
    ):
        state.prompt = prompt
        state.prefix_tokens = prefix_tokens
        decoder = SSEEventDecoder()
        try:
            async for chunk in upstream.aiter_raw():
                for event in decoder.feed(chunk):
                    state.events += 1
                    state.first_content_seen = self._observe_event(
                        event,
                        backend,
                        started,
                        state.first_content_seen,
                        state,
                    )
                yield chunk
            for event in decoder.flush():
                state.events += 1
                state.first_content_seen = self._observe_event(
                    event,
                    backend,
                    started,
                    state.first_content_seen,
                    state,
                )
        except asyncio.CancelledError:
            state.disconnected = True
            raise
        except (httpx.HTTPError, OSError) as exc:
            state.failed = True
            self.pool.mark_failure(backend.id, type(exc).__name__)
            self.metrics.upstream_errors.labels(backend.id, "stream").inc()
            self.metrics.upstream_disconnects.labels(backend.id, "stream").inc()
            logger.warning(
                "proxy stream error route=%s backend=%s error=%s",
                route,
                backend.id,
                type(exc).__name__,
            )
        except Exception:
            state.failed = True
            raise
        finally:
            if state.merged_usage is not None and not state.usage_recorded:
                state.usage_recorded = True
                self._record_usage_observation(
                    backend, state.merged_usage, state.prompt, state.prefix_tokens
                )

    async def _finalize_stream(
        self,
        state: _StreamState,
        upstream: httpx.Response,
        ticket: AdmissionTicket,
        backend: Backend,
        route: str,
        started: float,
        upstream_started: float | None,
    ) -> None:
        if state.finalized:
            return
        state.finalized = True
        exit_state = (
            AdmissionState.TIMED_OUT
            if state.timed_out
            else AdmissionState.CANCELLED
            if state.disconnected
            else AdmissionState.FAILED
            if state.failed
            else AdmissionState.FINISHED
        )
        try:
            self._release(ticket, route, backend, exit_state)
        finally:
            await self._aclose(upstream)
        if state.merged_usage is not None and not state.usage_recorded:
            state.usage_recorded = True
            self._record_usage_observation(
                backend, state.merged_usage, state.prompt, state.prefix_tokens
            )
        if state.events:
            self.metrics.sse_events.labels(backend.id).inc(state.events)
        if state.timed_out:
            self.metrics.execution_timeouts.labels(
                backend.id, state.deadline_kind
            ).inc()
            self.metrics.stream_terminations.labels(backend.id, "deadline").inc()
        elif state.disconnected:
            self.metrics.client_disconnects.labels(route).inc()
            self.metrics.client_cancelled.labels(route, "streaming").inc()
            self.metrics.stream_terminations.labels(
                backend.id, "client_disconnect"
            ).inc()
        elif state.failed:
            self.metrics.stream_terminations.labels(backend.id, "upstream_error").inc()
        else:
            self.metrics.stream_terminations.labels(backend.id, "completed").inc()
        self._finish(
            route,
            backend,
            state.response_status or upstream.status_code,
            started,
            upstream_started,
        )
        if state.timed_out:
            logger.warning(
                "proxy stream deadline route=%s backend=%s kind=%s",
                route,
                backend.id,
                state.deadline_kind,
            )
        elif state.disconnected:
            logger.info(
                "proxy client disconnected route=%s backend=%s", route, backend.id
            )

    def _observe_event(
        self,
        event,
        backend: Backend,
        started: float,
        first_content_seen: bool,
        state: _StreamState,
    ) -> bool:
        obj = event.json()
        if obj is None:
            return first_content_seen
        if not first_content_seen and first_content(obj) is not None:
            ttft_s = time.perf_counter() - started
            self.metrics.ttft.labels(backend.id).observe(ttft_s)
            self.circuit.record_ttft(backend.id, ttft_s * 1000.0)
            first_content_seen = True
        obs = extract_usage_observation(
            obj, cache_evidence_mode=backend.cache_evidence_mode
        )
        if obs is not None:
            state.merged_usage = _merge_usage(state.merged_usage, obs)
        return first_content_seen

    def _observe_json_usage(
        self,
        backend: Backend,
        raw: bytes,
        content_type: str,
        prompt: str | None = None,
        prefix_tokens=None,
    ) -> None:
        if "json" not in content_type.lower():
            return
        try:
            obj = json.loads(raw)
        except (ValueError, RecursionError, UnicodeDecodeError):
            return
        obs = extract_usage_observation(
            obj, cache_evidence_mode=backend.cache_evidence_mode
        )
        if obs is not None:
            self._record_usage_observation(backend, obs, prompt, prefix_tokens)

    def _record_usage_observation(
        self,
        backend: Backend,
        obs: UsageObservation,
        prompt: str | None = None,
        prefix_tokens=None,
    ) -> None:
        try:
            cached = obs.cached_tokens or 0
            fresh = obs.fresh_prompt_tokens or 0
            if cached or fresh:
                self.metrics.observe_usage(backend.id, cached, fresh)
            if obs.cost is not None:
                self.metrics.observe_cost(backend.id, obs.cost)
            if obs.cached_tokens is not None:
                self.metrics.cache_evidence.labels(
                    backend.id, "hit" if obs.cached_tokens > 0 else "miss"
                ).inc()
                if backend.prefix_cache_enabled:
                    self.router.record_cache_result(
                        prompt, backend.id, obs.cached_tokens, prefix_tokens
                    )
        except Exception:
            # Upstream usage is optional telemetry, never response control.
            logger.exception("cannot observe upstream usage backend=%s", backend.id)

    async def _aclose(self, upstream: httpx.Response) -> None:
        async def close() -> None:
            with suppress(Exception):
                await upstream.aclose()

        await _complete_cleanup(close())

    @staticmethod
    def _deadline_kind(request_deadline: float, execution_deadline: float) -> str:
        return (
            "request_deadline"
            if request_deadline <= execution_deadline
            else "execution_timeout"
        )

    def _rpm_saturated_ids(self) -> set[str]:
        threshold_ms = self.config.rpm_overflow_wait_ms
        if threshold_ms <= 0 or not self.config.hybrid_topology:
            return set()
        return {
            backend.id
            for backend in self.pool.backends
            if self.admission.estimated_provider_wait_s(backend.id) * 1000.0
            > threshold_ms
        }

    def _backend_loads(self) -> dict[str, int]:
        stats = self.admission.stats()
        return {
            backend_id: stats.active_by_backend.get(backend_id, 0)
            + stats.queued_by_backend.get(backend_id, 0)
            for backend_id in self.admission.backend_ids
        }

    def sync_capacity_metrics(self) -> None:
        stats = self.admission.stats()
        self.metrics.active_requests.set(stats.active_total)
        self.metrics.queue_depth.set(stats.queued_total)
        for backend_id in self.admission.backend_ids:
            self.metrics.in_flight.labels(backend_id).set(
                stats.active_by_backend.get(backend_id, 0)
            )
            self.metrics.queue_depth_backend.labels(backend_id).set(
                stats.queued_by_backend.get(backend_id, 0)
            )
        self.metrics.peak_in_flight.set(stats.peak_active)
        self.metrics.peak_queue_depth.set(stats.peak_queued)

    def _upstream_headers(
        self, request: Request, backend: Backend | None = None
    ) -> dict[str, str]:
        strip_auth = backend is not None and bool(backend.auth_env_var)
        headers: dict[str, str] = {}
        for key, value in request.headers.items():
            lowered = key.lower()
            if lowered in HOP_BY_HOP or lowered in INTERNAL_HEADERS:
                continue
            if strip_auth and lowered in ("authorization", "x-api-key"):
                continue
            headers[key] = value
        # Keep SSE bytes opaque: no compression and no automatic decoding.
        headers["accept-encoding"] = "identity"
        request_id = getattr(request.state, "request_id", None)
        if request_id:
            headers[REQUEST_ID_HEADER] = request_id
        return headers

    def _upstream_path(
        self, request: Request, route: str, backend: Backend | None = None
    ) -> str:
        query = request.scope.get("query_string", b"").decode("ascii")
        if backend is not None:
            return backend.upstream_path_for(route, query)
        path = {
            "completion": "/completion",
            "chat_completions": "/v1/chat/completions",
            "v1_completions": "/v1/completions",
            "v1_embeddings": "/v1/embeddings",
            "images_generations": "/v1/images/generations",
            "anthropic_messages": "/v1/messages",
        }[route]
        if query:
            path = f"{path}?{query}"
        return path

    def _response_headers(
        self, upstream: httpx.Response, backend: Backend, ticket: AdmissionTicket
    ) -> dict[str, str]:
        headers = {
            key: value
            for key, value in upstream.headers.items()
            if key.lower() in PASS_RESPONSE_HEADERS
        }
        headers["x-gateway-backend"] = backend.id
        if ticket.queue_wait_s is not None:
            headers["x-gateway-queue-ms"] = f"{ticket.queue_wait_s * 1000.0:.1f}"
        return headers
