"""Gateway configuration loading and validation.

Configuration is a TOML file.  Validation happens eagerly at startup so a
misconfigured pool fails before the server accepts traffic.

Supports both:
* Legacy single-pool ``[[backends]]`` (v0.1/v0.2), normalized automatically into
  1:1 ``UpstreamProviderConfig`` + ``ModelTargetConfig`` entries.
* Hybrid v0.3+ ``[[providers]]`` + ``[[targets]]`` + ``[routing.fallbacks]``,
  supporting shared provider concurrency caps, model-aware routing, and
  multimodal/specialized capability isolation.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse

from .models import (
    CACHE_EVIDENCE_EXPLICIT,
    DEFAULT_OPENAI_TEXT_ROUTES,
    DEFAULT_TEXT_ROUTES,
    HEALTH_MODE_ACTIVE,
    HEALTH_MODE_PASSIVE,
    PROTOCOL_LLAMA_CPP,
    PROTOCOL_OPENAI_COMPAT,
    ROUTE_IMAGES_GENERATIONS,
    ModelTargetConfig,
    UpstreamProviderConfig,
)

ROUND_ROBIN = "round_robin"
SESSION_AFFINITY = "session_affinity"
PREFIX_AFFINITY = "prefix_affinity"
KV_CACHE_AWARE = "kv_cache_aware"
STRATEGIES = (
    ROUND_ROBIN,
    SESSION_AFFINITY,
    PREFIX_AFFINITY,
    KV_CACHE_AWARE,
)


class ConfigError(ValueError):
    """Raised when the configuration file is missing or invalid."""


@dataclass(frozen=True)
class BackendConfig:
    id: str
    url: str

    def __post_init__(self) -> None:
        if not self.id or not self.id.strip():
            raise ConfigError("backend id must be a non-empty string")
        if any(ch.isspace() for ch in self.id):
            raise ConfigError(f"backend id must not contain whitespace: {self.id!r}")
        parsed = urlparse(self.url)
        if parsed.scheme not in ("http", "https"):
            raise ConfigError(
                f"backend {self.id!r} url must start with http:// or https://: {self.url!r}"
            )
        if not parsed.hostname:
            raise ConfigError(f"backend {self.id!r} url has no host: {self.url!r}")
        if parsed.query or parsed.fragment:
            raise ConfigError(
                f"backend {self.id!r} url must not contain query or fragment: {self.url!r}"
            )

    @property
    def base_url(self) -> str:
        return self.url.rstrip("/")


@dataclass(frozen=True)
class AdmissionConfig:
    """Bounded admission settings.

    ``per_backend`` is a tuple of ``(backend_id, limit)`` pairs rather than a
    dict so the frozen dataclass stays hashable and deterministic.
    """

    enabled: bool = True
    max_in_flight: int = 64
    max_queue_size: int = 128
    queue_timeout_ms: int = 2000
    per_backend: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ConfigError("admission.enabled must be a boolean")
        for key in ("max_in_flight", "max_queue_size", "queue_timeout_ms"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ConfigError(f"admission.{key} must be an integer")
        if self.max_in_flight < 1:
            raise ConfigError("admission.max_in_flight must be at least 1")
        if self.max_queue_size < 0:
            raise ConfigError("admission.max_queue_size must not be negative")
        if self.queue_timeout_ms < 0:
            raise ConfigError("admission.queue_timeout_ms must not be negative")
        seen: set[str] = set()
        for backend_id, limit in self.per_backend:
            if not backend_id:
                raise ConfigError("admission.per_backend keys must be non-empty")
            if backend_id in seen:
                raise ConfigError(
                    f"duplicate admission.per_backend entry: {backend_id!r}"
                )
            seen.add(backend_id)
            if isinstance(limit, bool) or not isinstance(limit, int):
                raise ConfigError(
                    f"admission.per_backend.{backend_id} must be an integer"
                )
            if limit < 1:
                raise ConfigError(
                    f"admission.per_backend.{backend_id} must be at least 1"
                )

    def limit_for(self, backend_id: str) -> int:
        for candidate, limit in self.per_backend:
            if candidate == backend_id:
                return limit
        return self.max_in_flight

    @property
    def per_backend_map(self) -> dict[str, int]:
        return dict(self.per_backend)


@dataclass(frozen=True)
class PrefixConfig:
    """Prefix hash trie settings.

    Chunks are character slices, not model tokens.  This is an approximation of
    llama.cpp's tokenizer-based prefix cache; cache-hit feedback is recorded
    separately and never inferred from a text match alone.

    ``ttl_seconds`` expires prefix/backend associations that have not been
    observed for that long.  ``0`` disables time-based expiry; the node bound
    and LRU eviction still apply.
    """

    chunk_chars: int = 128
    min_match_chars: int = 128
    max_nodes: int = 100_000
    ttl_seconds: float = 900.0
    tokenizer_url: str | None = None
    min_match_tokens: int = 16
    token_block_size: int = 16
    tokenizer_timeout_s: float = 1.0
    tokenizer_cache_entries: int = 4096
    load_overflow_threshold: int = 0

    def __post_init__(self) -> None:
        for key in ("chunk_chars", "min_match_chars", "max_nodes", "token_block_size"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ConfigError(f"prefix.{key} must be an integer")
            if value < 1:
                raise ConfigError(f"prefix.{key} must be at least 1")
        if isinstance(self.load_overflow_threshold, bool) or not isinstance(
            self.load_overflow_threshold, int
        ):
            raise ConfigError("prefix.load_overflow_threshold must be an integer")
        if self.load_overflow_threshold < 0:
            raise ConfigError("prefix.load_overflow_threshold must not be negative")
        ttl = self.ttl_seconds
        if isinstance(ttl, bool) or not isinstance(ttl, (int, float)):
            raise ConfigError("prefix.ttl_seconds must be a number")
        if ttl < 0:
            raise ConfigError("prefix.ttl_seconds must not be negative")
        if self.tokenizer_url is not None:
            parsed = urlparse(self.tokenizer_url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                raise ConfigError(
                    "prefix.tokenizer_url must be an http(s) URL with a host"
                )
            if parsed.query or parsed.fragment:
                raise ConfigError(
                    "prefix.tokenizer_url must not contain query or fragment"
                )
            for key in ("min_match_tokens", "tokenizer_cache_entries"):
                value = getattr(self, key)
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ConfigError(f"prefix.{key} must be an integer")
                if value < 1:
                    raise ConfigError(f"prefix.{key} must be at least 1")
            timeout = self.tokenizer_timeout_s
            if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
                raise ConfigError("prefix.tokenizer_timeout_s must be a number")
            if timeout <= 0:
                raise ConfigError("prefix.tokenizer_timeout_s must be positive")


@dataclass(frozen=True)
class DeadlineConfig:
    """Request-level budgets, all measured on the monotonic clock.

    ``request_timeout_ms`` covers arrival -> response end, including routing,
    queue wait, retries and streaming.  ``execution_timeout_ms`` bounds the
    time from first admission to request end; it never extends the total.
    """

    request_timeout_ms: int = 60000
    execution_timeout_ms: int = 30000

    def __post_init__(self) -> None:
        for key in ("request_timeout_ms", "execution_timeout_ms"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ConfigError(f"deadline.{key} must be an integer")
            if value < 1:
                raise ConfigError(f"deadline.{key} must be at least 1")


@dataclass(frozen=True)
class RetryConfig:
    """Only pre-dispatch connection failures are retried."""

    max_retries: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.max_retries, bool) or not isinstance(self.max_retries, int):
            raise ConfigError("retry.max_retries must be an integer")
        if self.max_retries < 0:
            raise ConfigError("retry.max_retries must not be negative")


@dataclass(frozen=True)
class HealthConfig:
    failure_threshold: int = 2
    success_threshold: int = 2
    timeout_s: float = 2.0

    def __post_init__(self) -> None:
        for key in ("failure_threshold", "success_threshold"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ConfigError(f"health.{key} must be an integer")
            if value < 1:
                raise ConfigError(f"health.{key} must be at least 1")
        if isinstance(self.timeout_s, bool) or not isinstance(
            self.timeout_s, (int, float)
        ):
            raise ConfigError("health.timeout_s must be a number")
        if self.timeout_s <= 0:
            raise ConfigError("health.timeout_s must be positive")


@dataclass(frozen=True)
class AdminConfig:
    """Admin endpoint policy.

    The token is optional for localhost-only operation.  When set, every admin
    request must carry ``Authorization: Bearer <token>``.  Prefer the
    ``GATEWAY_ADMIN_TOKEN`` environment variable over storing it in TOML.
    """

    token: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.token is not None:
            if not isinstance(self.token, str) or not self.token:
                raise ConfigError("admin.token must be a non-empty string when set")


@dataclass(frozen=True)
class GatewayConfig:
    backends: tuple[BackendConfig, ...] = ()
    host: str = "127.0.0.1"
    port: int = 18080
    strategy: str = SESSION_AFFINITY
    health_interval_s: float = 5.0
    upstream_timeout_s: float = 300.0
    upstream_connect_timeout_s: float = 5.0
    max_connections_per_backend: int = 64
    max_keepalive_connections: int = 16
    max_request_body_bytes: int = 1_048_576
    max_multimodal_body_bytes: int = 10_485_760
    drain_timeout_s: float = 30.0
    shutdown_timeout_s: float = 10.0
    admission: AdmissionConfig = field(default_factory=AdmissionConfig)
    prefix: PrefixConfig = field(default_factory=PrefixConfig)
    deadline: DeadlineConfig = field(default_factory=DeadlineConfig)
    retry: RetryConfig = field(default_factory=RetryConfig)
    health: HealthConfig = field(default_factory=HealthConfig)
    admin: AdminConfig = field(default_factory=AdminConfig)
    providers: tuple[UpstreamProviderConfig, ...] = ()
    targets: tuple[ModelTargetConfig, ...] = ()
    fallbacks: tuple[tuple[str, tuple[str, ...]], ...] = ()
    rpm_overflow_wait_ms: int = 3000
    hybrid_topology: bool = False

    def __post_init__(self) -> None:
        if not self.backends and not (self.providers or self.targets):
            raise ConfigError("at least one backend must be configured")

        if self.providers or self.targets:
            if not self.providers or not self.targets:
                raise ConfigError(
                    "both [[providers]] and [[targets]] must be configured together"
                )
            provider_seen: dict[str, UpstreamProviderConfig] = {}
            for provider in self.providers:
                if provider.id in provider_seen:
                    raise ConfigError(f"duplicate provider id: {provider.id!r}")
                provider_seen[provider.id] = provider
                if (
                    provider.max_in_flight is not None
                    and provider.max_in_flight > self.admission.max_in_flight
                ):
                    raise ConfigError(
                        f"provider {provider.id!r} max_in_flight={provider.max_in_flight} "
                        f"exceeds admission.max_in_flight={self.admission.max_in_flight}"
                    )
            target_seen: set[str] = set()
            logical_models: set[str] = set()
            synthesized_backends: list[BackendConfig] = []
            for target in self.targets:
                if target.id in target_seen:
                    raise ConfigError(f"duplicate target id: {target.id!r}")
                if target.provider_id not in provider_seen:
                    raise ConfigError(
                        f"target {target.id!r} references unknown provider: "
                        f"{target.provider_id!r}"
                    )
                provider = provider_seen[target.provider_id]
                provider_cap = (
                    provider.max_in_flight
                    if provider.max_in_flight is not None
                    else self.admission.max_in_flight
                )
                if target.max_in_flight is not None and target.max_in_flight > provider_cap:
                    raise ConfigError(
                        f"target {target.id!r} max_in_flight={target.max_in_flight} "
                        f"exceeds provider {provider.id!r} cap={provider_cap}"
                    )
                target_seen.add(target.id)
                logical_models.add(target.logical_model)
                synthesized_backends.append(BackendConfig(id=target.id, url=provider.url))
            if not self.backends:
                object.__setattr__(self, "backends", tuple(synthesized_backends))
            object.__setattr__(self, "hybrid_topology", True)
            for source_model, fallback_chain in self.fallbacks:
                if source_model not in logical_models:
                    raise ConfigError(
                        f"routing.fallbacks references unknown source model: {source_model!r}"
                    )
                for dest_model in fallback_chain:
                    if dest_model not in logical_models:
                        raise ConfigError(
                            f"routing.fallbacks.{source_model} references unknown "
                            f"target model: {dest_model!r}"
                        )
                    if dest_model == source_model:
                        raise ConfigError(
                            f"routing.fallbacks.{source_model} must not reference itself"
                        )
        else:
            seen_legacy: set[str] = set()
            norm_providers: list[UpstreamProviderConfig] = []
            norm_targets: list[ModelTargetConfig] = []
            for backend in self.backends:
                if backend.id in seen_legacy:
                    raise ConfigError(f"duplicate backend id: {backend.id!r}")
                seen_legacy.add(backend.id)
                limit = self.admission.limit_for(backend.id)
                norm_providers.append(
                    UpstreamProviderConfig(
                        id=backend.id,
                        url=backend.url,
                        protocol=PROTOCOL_LLAMA_CPP,
                        max_in_flight=min(limit, self.admission.max_in_flight),
                        health_mode=HEALTH_MODE_ACTIVE,
                        cache_evidence_mode=CACHE_EVIDENCE_EXPLICIT,
                    )
                )
                norm_targets.append(
                    ModelTargetConfig(
                        id=backend.id,
                        logical_model="default",
                        provider_id=backend.id,
                        tier="local",
                        supported_routes=DEFAULT_TEXT_ROUTES,
                        capabilities=frozenset({"text", "tools"}),
                        prefix_cache_enabled=True,
                        max_in_flight=min(limit, self.admission.max_in_flight),
                    )
                )
            object.__setattr__(self, "providers", tuple(norm_providers))
            object.__setattr__(self, "targets", tuple(norm_targets))

        seen: set[str] = set()
        for backend in self.backends:
            if backend.id in seen:
                raise ConfigError(f"duplicate backend id: {backend.id!r}")
            seen.add(backend.id)
        if self.strategy not in STRATEGIES:
            raise ConfigError(
                f"unknown strategy {self.strategy!r}; expected one of {', '.join(STRATEGIES)}"
            )
        if isinstance(self.port, bool) or not isinstance(self.port, int):
            raise ConfigError("server port must be an integer")
        if not 1 <= self.port <= 65535:
            raise ConfigError(f"server port out of range: {self.port}")
        if self.health_interval_s <= 0:
            raise ConfigError("health_interval_s must be positive")
        if self.upstream_timeout_s <= 0:
            raise ConfigError("upstream_timeout_s must be positive")
        if self.upstream_connect_timeout_s <= 0:
            raise ConfigError("upstream_connect_timeout_s must be positive")
        if (
            isinstance(self.max_connections_per_backend, bool)
            or not isinstance(self.max_connections_per_backend, int)
            or self.max_connections_per_backend <= 0
        ):
            raise ConfigError("max_connections_per_backend must be a positive integer")
        if (
            isinstance(self.max_keepalive_connections, bool)
            or not isinstance(self.max_keepalive_connections, int)
            or self.max_keepalive_connections < 0
        ):
            raise ConfigError("max_keepalive_connections must be a non-negative integer")
        if self.max_keepalive_connections > self.max_connections_per_backend:
            raise ConfigError(
                "max_keepalive_connections must not exceed max_connections_per_backend"
            )
        if (
            isinstance(self.max_request_body_bytes, bool)
            or not isinstance(self.max_request_body_bytes, int)
            or self.max_request_body_bytes < 1
        ):
            raise ConfigError("max_request_body_bytes must be a positive integer")
        if (
            isinstance(self.max_multimodal_body_bytes, bool)
            or not isinstance(self.max_multimodal_body_bytes, int)
            or self.max_multimodal_body_bytes < self.max_request_body_bytes
        ):
            raise ConfigError(
                "max_multimodal_body_bytes must be an integer >= max_request_body_bytes"
            )
        if (
            isinstance(self.rpm_overflow_wait_ms, bool)
            or not isinstance(self.rpm_overflow_wait_ms, int)
            or self.rpm_overflow_wait_ms < 0
        ):
            raise ConfigError(
                "routing.rpm_overflow_wait_ms must be a non-negative integer"
            )
        for key in ("drain_timeout_s", "shutdown_timeout_s"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigError(f"server.{key} must be a number")
            if value <= 0:
                raise ConfigError(f"server.{key} must be positive")
        for backend_id, limit in self.admission.per_backend:
            if backend_id not in seen:
                raise ConfigError(
                    f"admission.per_backend references unknown backend: {backend_id!r}"
                )
            if limit > self.admission.max_in_flight:
                raise ConfigError(
                    f"admission.per_backend.{backend_id}={limit} exceeds "
                    f"admission.max_in_flight={self.admission.max_in_flight}"
                )

    @property
    def provider_map(self) -> dict[str, UpstreamProviderConfig]:
        return {p.id: p for p in self.providers}

    @property
    def target_map(self) -> dict[str, ModelTargetConfig]:
        return {t.id: t for t in self.targets}

    @property
    def provider_by_target(self) -> dict[str, str]:
        return {t.id: t.provider_id for t in self.targets}

    @property
    def provider_limits(self) -> dict[str, int]:
        return {
            p.id: (
                p.max_in_flight
                if p.max_in_flight is not None
                else self.admission.max_in_flight
            )
            for p in self.providers
        }

    @property
    def provider_rpm_limits(self) -> dict[str, int]:
        return {
            p.id: p.rpm_limit
            for p in self.providers
            if p.rpm_limit is not None
        }

    @property
    def target_limits(self) -> dict[str, int]:
        p_limits = self.provider_limits
        return {
            t.id: (
                t.max_in_flight
                if t.max_in_flight is not None
                else min(self.admission.limit_for(t.id), p_limits[t.provider_id])
            )
            for t in self.targets
        }

    @property
    def fallback_map(self) -> dict[str, tuple[str, ...]]:
        return dict(self.fallbacks)


def _default_routes_for_target(protocol: str, tier: str) -> frozenset[str]:
    if tier == "image_gen":
        return frozenset({ROUTE_IMAGES_GENERATIONS})
    if protocol == PROTOCOL_OPENAI_COMPAT:
        return DEFAULT_OPENAI_TEXT_ROUTES
    return DEFAULT_TEXT_ROUTES


def _default_capabilities_for_tier(tier: str) -> frozenset[str]:
    if tier == "image_gen":
        return frozenset({"image_generation"})
    if tier == "ocr":
        return frozenset({"vision", "ocr"})
    if tier == "reasoning":
        return frozenset({"text", "reasoning", "tools"})
    return frozenset({"text", "tools"})


def _parse_providers_and_targets(
    raw_providers: Any, raw_targets: Any
) -> tuple[tuple[UpstreamProviderConfig, ...], tuple[ModelTargetConfig, ...]]:
    if not isinstance(raw_providers, list) or not raw_providers:
        raise ConfigError("at least one [[providers]] entry is required")
    if not isinstance(raw_targets, list) or not raw_targets:
        raise ConfigError("at least one [[targets]] entry is required")

    providers: list[UpstreamProviderConfig] = []
    allowed_provider_keys = {
        "id",
        "url",
        "protocol",
        "auth_env_var",
        "max_in_flight",
        "rpm_limit",
        "health_mode",
        "health_path",
        "inject_stream_include_usage",
        "cache_evidence_mode",
    }
    provider_protocols: dict[str, str] = {}
    for index, item in enumerate(raw_providers):
        if not isinstance(item, Mapping):
            raise ConfigError(f"providers[{index}] must be a table")
        unknown = set(item) - allowed_provider_keys
        if unknown:
            raise ConfigError(
                f"providers[{index}] unknown keys: {', '.join(sorted(unknown))}"
            )
        try:
            pid = item["id"]
            url = item["url"]
        except KeyError as exc:
            raise ConfigError(f"providers[{index}] is missing {exc.args[0]!r}") from None
        protocol = item.get("protocol", PROTOCOL_LLAMA_CPP)
        default_health = (
            HEALTH_MODE_PASSIVE
            if protocol == PROTOCOL_OPENAI_COMPAT
            else HEALTH_MODE_ACTIVE
        )
        try:
            provider = UpstreamProviderConfig(
                id=pid,
                url=url,
                protocol=protocol,
                auth_env_var=item.get("auth_env_var"),
                max_in_flight=item.get("max_in_flight"),
                rpm_limit=item.get("rpm_limit"),
                health_mode=item.get("health_mode", default_health),
                health_path=item.get("health_path", "/health"),
                inject_stream_include_usage=item.get(
                    "inject_stream_include_usage", False
                ),
                cache_evidence_mode=item.get(
                    "cache_evidence_mode", CACHE_EVIDENCE_EXPLICIT
                ),
            )
        except ValueError as exc:
            raise ConfigError(str(exc)) from None
        providers.append(provider)
        provider_protocols[provider.id] = provider.protocol

    targets: list[ModelTargetConfig] = []
    allowed_target_keys = {
        "id",
        "logical_model",
        "provider_id",
        "upstream_model",
        "tier",
        "supported_routes",
        "capabilities",
        "prefix_cache_enabled",
        "max_in_flight",
        "execution_timeout_ms",
        "weight",
    }
    for index, item in enumerate(raw_targets):
        if not isinstance(item, Mapping):
            raise ConfigError(f"targets[{index}] must be a table")
        unknown = set(item) - allowed_target_keys
        if unknown:
            raise ConfigError(
                f"targets[{index}] unknown keys: {', '.join(sorted(unknown))}"
            )
        try:
            tid = item["id"]
            logical_model = item["logical_model"]
            provider_id = item["provider_id"]
        except KeyError as exc:
            raise ConfigError(f"targets[{index}] is missing {exc.args[0]!r}") from None
        tier = item.get("tier", "chat")
        protocol = provider_protocols.get(provider_id, PROTOCOL_LLAMA_CPP)
        raw_routes = item.get("supported_routes")
        if raw_routes is None:
            routes = _default_routes_for_target(protocol, tier)
        else:
            if not isinstance(raw_routes, list) or not all(
                isinstance(r, str) for r in raw_routes
            ):
                raise ConfigError(
                    f"targets[{index}].supported_routes must be a list of strings"
                )
            routes = frozenset(raw_routes)
        raw_caps = item.get("capabilities")
        if raw_caps is None:
            caps = _default_capabilities_for_tier(tier)
        else:
            if not isinstance(raw_caps, list) or not all(
                isinstance(c, str) and c for c in raw_caps
            ):
                raise ConfigError(
                    f"targets[{index}].capabilities must be a list of non-empty strings"
                )
            caps = frozenset(raw_caps)
        default_prefix_enabled = tier not in ("image_gen", "ocr")
        try:
            targets.append(
                ModelTargetConfig(
                    id=tid,
                    logical_model=logical_model,
                    provider_id=provider_id,
                    upstream_model=item.get("upstream_model"),
                    tier=tier,
                    supported_routes=routes,
                    capabilities=caps,
                    prefix_cache_enabled=item.get(
                        "prefix_cache_enabled", default_prefix_enabled
                    ),
                    max_in_flight=item.get("max_in_flight"),
                    execution_timeout_ms=item.get("execution_timeout_ms"),
                    weight=item.get("weight", 1.0),
                )
            )
        except ValueError as exc:
            raise ConfigError(str(exc)) from None

    return tuple(providers), tuple(targets)


def config_from_mapping(data: Mapping[str, Any]) -> GatewayConfig:
    """Build a validated config from a mapping (the parsed TOML document)."""
    if not isinstance(data, Mapping):
        raise ConfigError("configuration root must be a table")

    server = data.get("server", {})
    if not isinstance(server, Mapping):
        raise ConfigError("[server] must be a table")

    has_legacy = "backends" in data and data.get("backends") is not None
    has_hybrid = ("providers" in data and data.get("providers") is not None) or (
        "targets" in data and data.get("targets") is not None
    )
    if has_legacy and has_hybrid:
        raise ConfigError(
            "cannot mix legacy [[backends]] with [[providers]]/[[targets]]"
        )

    backends: list[BackendConfig] = []
    providers: tuple[UpstreamProviderConfig, ...] = ()
    targets: tuple[ModelTargetConfig, ...] = ()
    if has_hybrid:
        providers, targets = _parse_providers_and_targets(
            data.get("providers"), data.get("targets")
        )
    else:
        raw_backends = data.get("backends")
        if not isinstance(raw_backends, list) or not raw_backends:
            raise ConfigError("at least one [[backends]] entry is required")
        for index, item in enumerate(raw_backends):
            if not isinstance(item, Mapping):
                raise ConfigError(f"backends[{index}] must be a table")
            try:
                backends.append(BackendConfig(id=item["id"], url=item["url"]))
            except KeyError as exc:
                raise ConfigError(
                    f"backends[{index}] is missing {exc.args[0]!r}"
                ) from None

    def number(table: Mapping[str, Any], key: str, default: Any) -> Any:
        value = table.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"server.{key} must be a number")
        return value

    admission_data = data.get("admission", {})
    if not isinstance(admission_data, Mapping):
        raise ConfigError("[admission] must be a table")
    allowed_admission = {
        "enabled",
        "max_in_flight",
        "max_queue_size",
        "queue_timeout_ms",
        "per_backend",
    }
    unknown_admission = set(admission_data) - allowed_admission
    if unknown_admission:
        raise ConfigError(
            "unknown admission keys: " + ", ".join(sorted(unknown_admission))
        )

    def integer(table: Mapping[str, Any], key: str, default: int, prefix: str) -> int:
        value = table.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{prefix}.{key} must be an integer")
        return value

    def float_number(
        table: Mapping[str, Any], key: str, default: float, prefix: str
    ) -> float:
        value = table.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{prefix}.{key} must be a number")
        return float(value)

    def server_integer(key: str, default: int) -> int:
        return integer(server, key, default, "server")

    enabled = admission_data.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ConfigError("admission.enabled must be a boolean")

    raw_per_backend = admission_data.get("per_backend", {})
    if not isinstance(raw_per_backend, Mapping):
        raise ConfigError("[admission.per_backend] must be a table")
    per_backend: list[tuple[str, int]] = []
    for backend_id, limit in raw_per_backend.items():
        if not isinstance(backend_id, str) or not backend_id:
            raise ConfigError("admission.per_backend keys must be non-empty strings")
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ConfigError(
                f"admission.per_backend.{backend_id} must be an integer"
            )
        per_backend.append((backend_id, limit))

    admission = AdmissionConfig(
        enabled=enabled,
        max_in_flight=integer(admission_data, "max_in_flight", 64, "admission"),
        max_queue_size=integer(admission_data, "max_queue_size", 128, "admission"),
        queue_timeout_ms=integer(
            admission_data, "queue_timeout_ms", 2000, "admission"
        ),
        per_backend=tuple(sorted(per_backend)),
    )

    prefix_data = data.get("prefix", {})
    if not isinstance(prefix_data, Mapping):
        raise ConfigError("[prefix] must be a table")
    unknown_prefix = set(prefix_data) - {
        "chunk_chars",
        "min_match_chars",
        "max_nodes",
        "ttl_seconds",
        "tokenizer_url",
        "min_match_tokens",
        "token_block_size",
        "tokenizer_timeout_s",
        "tokenizer_cache_entries",
        "load_overflow_threshold",
    }
    if unknown_prefix:
        raise ConfigError(
            "unknown prefix keys: " + ", ".join(sorted(unknown_prefix))
        )
    tokenizer_url = prefix_data.get("tokenizer_url")
    if tokenizer_url is not None and not isinstance(tokenizer_url, str):
        raise ConfigError("prefix.tokenizer_url must be a string")
    prefix = PrefixConfig(
        chunk_chars=integer(prefix_data, "chunk_chars", 128, "prefix"),
        min_match_chars=integer(
            prefix_data, "min_match_chars", 128, "prefix"
        ),
        max_nodes=integer(prefix_data, "max_nodes", 100000, "prefix"),
        ttl_seconds=float_number(prefix_data, "ttl_seconds", 900.0, "prefix"),
        tokenizer_url=tokenizer_url or None,
        min_match_tokens=integer(
            prefix_data, "min_match_tokens", 16, "prefix"
        ),
        token_block_size=integer(
            prefix_data, "token_block_size", 16, "prefix"
        ),
        tokenizer_timeout_s=float_number(
            prefix_data, "tokenizer_timeout_s", 1.0, "prefix"
        ),
        tokenizer_cache_entries=integer(
            prefix_data, "tokenizer_cache_entries", 4096, "prefix"
        ),
        load_overflow_threshold=integer(
            prefix_data, "load_overflow_threshold", 0, "prefix"
        ),
    )

    deadline_data = data.get("deadline", {})
    if not isinstance(deadline_data, Mapping):
        raise ConfigError("[deadline] must be a table")
    unknown_deadline = set(deadline_data) - {
        "request_timeout_ms",
        "execution_timeout_ms",
    }
    if unknown_deadline:
        raise ConfigError(
            "unknown deadline keys: " + ", ".join(sorted(unknown_deadline))
        )
    deadline = DeadlineConfig(
        request_timeout_ms=integer(
            deadline_data, "request_timeout_ms", 60000, "deadline"
        ),
        execution_timeout_ms=integer(
            deadline_data, "execution_timeout_ms", 30000, "deadline"
        ),
    )

    retry_data = data.get("retry", {})
    if not isinstance(retry_data, Mapping):
        raise ConfigError("[retry] must be a table")
    unknown_retry = set(retry_data) - {"max_retries"}
    if unknown_retry:
        raise ConfigError("unknown retry keys: " + ", ".join(sorted(unknown_retry)))
    retry = RetryConfig(
        max_retries=integer(retry_data, "max_retries", 1, "retry")
    )

    health_data = data.get("health", {})
    if not isinstance(health_data, Mapping):
        raise ConfigError("[health] must be a table")
    unknown_health = set(health_data) - {
        "failure_threshold",
        "success_threshold",
        "timeout_s",
    }
    if unknown_health:
        raise ConfigError("unknown health keys: " + ", ".join(sorted(unknown_health)))
    health = HealthConfig(
        failure_threshold=integer(
            health_data, "failure_threshold", 2, "health"
        ),
        success_threshold=integer(health_data, "success_threshold", 2, "health"),
        timeout_s=float_number(health_data, "timeout_s", 2.0, "health"),
    )

    admin_data = data.get("admin", {})
    if not isinstance(admin_data, Mapping):
        raise ConfigError("[admin] must be a table")
    unknown_admin = set(admin_data) - {"token"}
    if unknown_admin:
        raise ConfigError("unknown admin keys: " + ", ".join(sorted(unknown_admin)))
    token = admin_data.get("token")
    if token is not None and not isinstance(token, str):
        raise ConfigError("admin.token must be a string")
    if token == "":
        token = None
    admin = AdminConfig(token=token)

    routing_data = data.get("routing", {})
    if not isinstance(routing_data, Mapping):
        raise ConfigError("[routing] must be a table")
    unknown_routing = set(routing_data) - {"fallbacks", "rpm_overflow_wait_ms"}
    if unknown_routing:
        raise ConfigError(
            "unknown routing keys: " + ", ".join(sorted(unknown_routing))
        )
    rpm_overflow_wait_ms = integer(
        routing_data, "rpm_overflow_wait_ms", 3000, "routing"
    )
    raw_fallbacks = routing_data.get("fallbacks", {})
    if not isinstance(raw_fallbacks, Mapping):
        raise ConfigError("[routing.fallbacks] must be a table")
    fallbacks: list[tuple[str, tuple[str, ...]]] = []
    for source_model, chain in sorted(raw_fallbacks.items()):
        if not isinstance(source_model, str) or not source_model:
            raise ConfigError("routing.fallbacks keys must be non-empty strings")
        if not isinstance(chain, list) or not chain or not all(
            isinstance(item, str) and item for item in chain
        ):
            raise ConfigError(
                f"routing.fallbacks.{source_model} must be a non-empty list of model names"
            )
        fallbacks.append((source_model, tuple(chain)))

    max_body = server_integer("max_request_body_bytes", 1_048_576)
    max_mm_body = server_integer("max_multimodal_body_bytes", max(10_485_760, max_body))

    return GatewayConfig(
        backends=tuple(backends),
        host=str(server.get("host", "127.0.0.1")),
        port=server_integer("port", 18080),
        strategy=str(server.get("strategy", SESSION_AFFINITY)),
        health_interval_s=float(number(server, "health_interval_s", 5.0)),
        upstream_timeout_s=float(number(server, "upstream_timeout_s", 300.0)),
        upstream_connect_timeout_s=float(number(server, "upstream_connect_timeout_s", 5.0)),
        max_connections_per_backend=server_integer("max_connections_per_backend", 64),
        max_keepalive_connections=server_integer("max_keepalive_connections", 16),
        max_request_body_bytes=max_body,
        max_multimodal_body_bytes=max_mm_body,
        drain_timeout_s=float_number(server, "drain_timeout_s", 30.0, "server"),
        shutdown_timeout_s=float_number(
            server, "shutdown_timeout_s", 10.0, "server"
        ),
        admission=admission,
        prefix=prefix,
        deadline=deadline,
        retry=retry,
        health=health,
        admin=admin,
        providers=providers,
        targets=targets,
        fallbacks=tuple(fallbacks),
        rpm_overflow_wait_ms=rpm_overflow_wait_ms,
    )


def load_config(path: str | Path) -> GatewayConfig:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {path}: {exc}") from exc
    return config_from_mapping(data)
