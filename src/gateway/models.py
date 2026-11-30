"""Canonical v0.3+ domain contracts for providers, targets, requests and telemetry.

These types form the stable boundary shared by configuration, admission,
routing, proxying, and observability across v0.3–v0.5 iterations:

* ``UpstreamProviderConfig`` models a physical upstream endpoint and its
  shared concurrency/rate quota (for example, a cloud OpenAI-compatible API
  serving many models under a shared 20-request limit).
* ``ModelTargetConfig`` models a routable logical model bound to a provider,
  carrying explicit route/capability isolation and bulkhead sub-limits.
* ``RequestContext`` carries request features into routing and admission, with
  reserved Agent-level fields for v0.4 priority/budget scheduling.
* ``UsageObservation`` normalizes prompt/cache/cost telemetry across
  ``llama.cpp`` and OpenAI-compatible providers without fabricating cache hits.
* ``TargetRuntimeState`` exposes a unified runtime snapshot for scorers,
  circuit breakers (v0.4), and engine ``/metrics`` scrapers (v0.5).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

PROTOCOL_LLAMA_CPP = "llama_cpp"
PROTOCOL_OPENAI_COMPAT = "openai_compat"
PROTOCOL_VLLM_SGLANG = "vllm_sglang"
PROTOCOLS = (PROTOCOL_LLAMA_CPP, PROTOCOL_OPENAI_COMPAT, PROTOCOL_VLLM_SGLANG)

HEALTH_MODE_ACTIVE = "active_http"
HEALTH_MODE_PASSIVE = "passive_only"
HEALTH_MODES = (HEALTH_MODE_ACTIVE, HEALTH_MODE_PASSIVE)

CACHE_EVIDENCE_EXPLICIT = "explicit"
CACHE_EVIDENCE_NONE = "none"
CACHE_EVIDENCE_MODES = (CACHE_EVIDENCE_EXPLICIT, CACHE_EVIDENCE_NONE)

ROUTE_COMPLETION = "completion"
ROUTE_CHAT_COMPLETIONS = "chat_completions"
ROUTE_V1_COMPLETIONS = "v1_completions"
ROUTE_V1_EMBEDDINGS = "v1_embeddings"
ROUTE_IMAGES_GENERATIONS = "images_generations"
ROUTE_ANTHROPIC_MESSAGES = "anthropic_messages"
ALL_ROUTES = (
    ROUTE_COMPLETION,
    ROUTE_CHAT_COMPLETIONS,
    ROUTE_V1_COMPLETIONS,
    ROUTE_V1_EMBEDDINGS,
    ROUTE_IMAGES_GENERATIONS,
    ROUTE_ANTHROPIC_MESSAGES,
)
DEFAULT_TEXT_ROUTES = frozenset(
    {
        ROUTE_COMPLETION,
        ROUTE_CHAT_COMPLETIONS,
        ROUTE_V1_COMPLETIONS,
        ROUTE_V1_EMBEDDINGS,
        ROUTE_ANTHROPIC_MESSAGES,
    }
)
DEFAULT_OPENAI_TEXT_ROUTES = frozenset(
    {
        ROUTE_CHAT_COMPLETIONS,
        ROUTE_V1_COMPLETIONS,
        ROUTE_V1_EMBEDDINGS,
        ROUTE_ANTHROPIC_MESSAGES,
    }
)

TIERS = ("local", "fast", "chat", "reasoning", "ocr", "image_gen")


def _validate_id(value: str, label: str) -> None:
    if not isinstance(value, str) or not value or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    if any(ch.isspace() for ch in value):
        raise ValueError(f"{label} must not contain whitespace: {value!r}")


def _validate_http_url(url: str, label: str) -> None:
    if not isinstance(url, str):
        raise ValueError(f"{label} must be a string")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"{label} must start with http:// or https://: {url!r}")
    if not parsed.hostname:
        raise ValueError(f"{label} has no host: {url!r}")
    if parsed.query or parsed.fragment:
        raise ValueError(f"{label} must not contain query or fragment: {url!r}")


@dataclass(frozen=True)
class UpstreamProviderConfig:
    """Physical upstream endpoint owning connection pools and shared quota."""

    id: str
    url: str
    protocol: str = PROTOCOL_LLAMA_CPP
    auth_env_var: str | None = None
    max_in_flight: int | None = None
    rpm_limit: int | None = None
    health_mode: str = HEALTH_MODE_ACTIVE
    health_path: str = "/health"
    inject_stream_include_usage: bool = False
    cache_evidence_mode: str = CACHE_EVIDENCE_EXPLICIT

    def __post_init__(self) -> None:
        _validate_id(self.id, "provider id")
        _validate_http_url(self.url, f"provider {self.id!r} url")
        if self.protocol not in PROTOCOLS:
            raise ValueError(
                f"provider {self.id!r} unknown protocol {self.protocol!r}; "
                f"expected one of {', '.join(PROTOCOLS)}"
            )
        if self.auth_env_var is not None:
            _validate_id(self.auth_env_var, f"provider {self.id!r} auth_env_var")
        if self.max_in_flight is not None:
            if isinstance(self.max_in_flight, bool) or not isinstance(
                self.max_in_flight, int
            ) or self.max_in_flight < 1:
                raise ValueError(
                    f"provider {self.id!r} max_in_flight must be a positive integer"
                )
        if self.rpm_limit is not None:
            if isinstance(self.rpm_limit, bool) or not isinstance(
                self.rpm_limit, int
            ) or self.rpm_limit < 1:
                raise ValueError(
                    f"provider {self.id!r} rpm_limit must be a positive integer"
                )
        if self.health_mode not in HEALTH_MODES:
            raise ValueError(
                f"provider {self.id!r} unknown health_mode {self.health_mode!r}"
            )
        if not isinstance(self.health_path, str) or not self.health_path.startswith("/"):
            raise ValueError(
                f"provider {self.id!r} health_path must start with '/'"
            )
        if not isinstance(self.inject_stream_include_usage, bool):
            raise ValueError(
                f"provider {self.id!r} inject_stream_include_usage must be a boolean"
            )
        if self.cache_evidence_mode not in CACHE_EVIDENCE_MODES:
            raise ValueError(
                f"provider {self.id!r} unknown cache_evidence_mode "
                f"{self.cache_evidence_mode!r}"
            )

    @property
    def base_url(self) -> str:
        return self.url.rstrip("/")

    def upstream_path_for(self, route: str, query_string: str = "") -> str:
        """Build the upstream request path without duplicating ``/v1``."""
        raw_path = {
            ROUTE_COMPLETION: "/completion",
            ROUTE_CHAT_COMPLETIONS: "/v1/chat/completions",
            ROUTE_V1_COMPLETIONS: "/v1/completions",
            ROUTE_V1_EMBEDDINGS: "/v1/embeddings",
            ROUTE_IMAGES_GENERATIONS: "/v1/images/generations",
            ROUTE_ANTHROPIC_MESSAGES: "/v1/messages",
        }[route]
        if self.base_url.endswith("/v1") and raw_path.startswith("/v1/"):
            raw_path = raw_path[3:]
        if query_string:
            return f"{raw_path}?{query_string}"
        return raw_path


@dataclass(frozen=True)
class ModelTargetConfig:
    """Routable logical model target bound to an ``UpstreamProviderConfig``."""

    id: str
    logical_model: str
    provider_id: str
    upstream_model: str | None = None
    tier: str = "chat"
    supported_routes: frozenset[str] = DEFAULT_TEXT_ROUTES
    capabilities: frozenset[str] = frozenset({"text"})
    prefix_cache_enabled: bool = True
    max_in_flight: int | None = None
    execution_timeout_ms: int | None = None
    weight: float = 1.0

    def __post_init__(self) -> None:
        _validate_id(self.id, "target id")
        _validate_id(self.logical_model, f"target {self.id!r} logical_model")
        _validate_id(self.provider_id, f"target {self.id!r} provider_id")
        if self.upstream_model is not None:
            _validate_id(self.upstream_model, f"target {self.id!r} upstream_model")
        if self.tier not in TIERS:
            raise ValueError(
                f"target {self.id!r} unknown tier {self.tier!r}; "
                f"expected one of {', '.join(TIERS)}"
            )
        if not self.supported_routes:
            raise ValueError(
                f"target {self.id!r} supported_routes must not be empty"
            )
        unknown_routes = set(self.supported_routes) - set(ALL_ROUTES)
        if unknown_routes:
            raise ValueError(
                f"target {self.id!r} unknown routes: {', '.join(sorted(unknown_routes))}"
            )
        if not self.capabilities:
            raise ValueError(f"target {self.id!r} capabilities must not be empty")
        if not isinstance(self.prefix_cache_enabled, bool):
            raise ValueError(
                f"target {self.id!r} prefix_cache_enabled must be a boolean"
            )
        if self.max_in_flight is not None:
            if isinstance(self.max_in_flight, bool) or not isinstance(
                self.max_in_flight, int
            ) or self.max_in_flight < 1:
                raise ValueError(
                    f"target {self.id!r} max_in_flight must be a positive integer"
                )
        if self.execution_timeout_ms is not None:
            if isinstance(self.execution_timeout_ms, bool) or not isinstance(
                self.execution_timeout_ms, int
            ) or self.execution_timeout_ms < 1:
                raise ValueError(
                    f"target {self.id!r} execution_timeout_ms must be a positive integer"
                )
        if isinstance(self.weight, bool) or not isinstance(
            self.weight, (int, float)
        ) or self.weight <= 0:
            raise ValueError(f"target {self.id!r} weight must be positive")


@dataclass(frozen=True)
class RequestContext:
    """Immutable request features passed through routing, admission and proxy."""

    request_id: str
    route: str
    logical_model: str | None = None
    session_id: str | None = None
    prompt_text: str = ""
    prefix_tokens: tuple[int, ...] | None = None
    stream: bool = False
    has_vision_input: bool = False
    required_capabilities: frozenset[str] = frozenset({"text"})
    # Reserved for v0.4 Agent-aware priority & budget scheduling.
    agent_run_id: str | None = None
    agent_step: int | None = None
    priority: int = 0
    estimated_prompt_tokens: int = 0


@dataclass(frozen=True)
class UsageObservation:
    """Normalized prompt/completion/cache/cost telemetry from any provider."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    fresh_prompt_tokens: int | None = None
    cost: float | None = None
    cache_evidence_mode: str = CACHE_EVIDENCE_NONE
    source_field: str | None = None


@dataclass
class TargetRuntimeState:
    """Unified runtime snapshot per routable target (v0.3–v0.5)."""

    target_id: str
    provider_id: str
    healthy: bool | None = None
    draining: bool = False
    active: int = 0
    queued: int = 0
    provider_active: int = 0
    provider_max_in_flight: int = 0
    provider_remaining_requests: int | None = None
    # Reserved for v0.4 circuit breaker & latency-aware scoring.
    ewma_ttft_ms: float | None = None
    error_rate: float = 0.0
    circuit_state: str = "closed"
    cooldown_until: float = 0.0
    # Reserved for v0.5 vLLM/SGLang /metrics scraping.
    engine_running_requests: int | None = None
    engine_kv_cache_usage: float | None = None


def _as_non_neg_int(value: Any) -> int | None:
    if type(value) is int and value >= 0:
        return value
    return None


def _as_non_neg_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and value >= 0:
        return float(value)
    return None


def extract_usage_observation(
    payload: object,
    *,
    cache_evidence_mode: str = CACHE_EVIDENCE_EXPLICIT,
) -> UsageObservation | None:
    """Normalize llama.cpp ``timings`` or OpenAI-compatible ``usage`` blocks."""
    if not isinstance(payload, dict):
        return None

    timings = payload.get("timings")
    if isinstance(timings, dict):
        cached = _as_non_neg_int(timings.get("cache_n"))
        fresh = _as_non_neg_int(timings.get("prompt_n"))
        predicted = _as_non_neg_int(timings.get("predicted_n"))
        if cached is not None and fresh is not None:
            return UsageObservation(
                prompt_tokens=cached + fresh,
                completion_tokens=predicted,
                cached_tokens=cached if cache_evidence_mode == CACHE_EVIDENCE_EXPLICIT else None,
                fresh_prompt_tokens=fresh,
                cost=None,
                cache_evidence_mode=(
                    CACHE_EVIDENCE_EXPLICIT
                    if cache_evidence_mode == CACHE_EVIDENCE_EXPLICIT
                    else CACHE_EVIDENCE_NONE
                ),
                source_field="timings.cache_n",
            )

    usage = payload.get("usage")
    if not isinstance(usage, dict):
        # Anthropic SSE ``message_start`` embeds usage inside ``message.usage``.
        msg = payload.get("message")
        if isinstance(msg, dict) and isinstance(msg.get("usage"), dict):
            usage = msg["usage"]
    if not isinstance(usage, dict):
        return None

    raw_prompt = _as_non_neg_int(usage.get("prompt_tokens"))
    raw_input = _as_non_neg_int(usage.get("input_tokens"))
    cache_creation = _as_non_neg_int(usage.get("cache_creation_input_tokens"))
    anthropic_cache_read = _as_non_neg_int(usage.get("cache_read_input_tokens"))
    is_anthropic_usage = raw_prompt is None and (
        raw_input is not None
        or anthropic_cache_read is not None
        or cache_creation is not None
    )
    prompt_tokens = raw_prompt if raw_prompt is not None else raw_input
    completion_tokens = _as_non_neg_int(usage.get("completion_tokens"))
    if completion_tokens is None:
        completion_tokens = _as_non_neg_int(usage.get("output_tokens"))
    cost = _as_non_neg_float(usage.get("cost"))

    cached_tokens: int | None = None
    source_field: str | None = None
    if cache_evidence_mode == CACHE_EVIDENCE_EXPLICIT:
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict):
            val = _as_non_neg_int(details.get("cached_tokens"))
            if val is not None:
                cached_tokens = val
                source_field = "usage.prompt_tokens_details.cached_tokens"
        if cached_tokens is None:
            val = _as_non_neg_int(usage.get("prompt_cache_hit_tokens"))
            if val is not None:
                cached_tokens = val
                source_field = "usage.prompt_cache_hit_tokens"
        if cached_tokens is None and anthropic_cache_read is not None:
            cached_tokens = anthropic_cache_read
            source_field = "usage.cache_read_input_tokens"

    if (
        prompt_tokens is None
        and completion_tokens is None
        and cached_tokens is None
        and cache_creation is None
        and cost is None
    ):
        return None

    fresh_prompt: int | None = None
    if is_anthropic_usage:
        # Anthropic reports uncached input_tokens separately from cache_read
        # and cache_creation tokens; combine them for accurate total prompt.
        uncached = (raw_input or 0) + (cache_creation or 0)
        read_cached = cached_tokens or 0
        if raw_input is not None or cache_creation is not None or cached_tokens is not None:
            fresh_prompt = uncached
            prompt_tokens = uncached + read_cached
    elif prompt_tokens is not None and cached_tokens is not None:
        fresh_prompt = max(0, prompt_tokens - cached_tokens)
    elif prompt_tokens is not None:
        fresh_prompt = prompt_tokens

    effective_mode = (
        CACHE_EVIDENCE_EXPLICIT if cached_tokens is not None else CACHE_EVIDENCE_NONE
    )
    return UsageObservation(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        fresh_prompt_tokens=fresh_prompt,
        cost=cost,
        cache_evidence_mode=effective_mode,
        source_field=source_field,
    )
