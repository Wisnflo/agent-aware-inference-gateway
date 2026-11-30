"""Prometheus metrics with explicit, low-cardinality definitions.

Every label set is bounded:

* ``route`` is one of the configured proxy routes, never a raw URL.
* ``backend`` is a configured backend/target id.
* ``status`` is an HTTP status code.
* No session id, prompt text, header value or client address is ever a label.
"""
from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

CONTENT_TYPE_LATEST = "text/plain; version=0.0.4; charset=utf-8"

DEFAULT_BUCKETS = (
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
)
QUEUE_BUCKETS = (
    0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0,
)


class Metrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        self.requests_total = Counter(
            "gateway_requests_total",
            "Proxy requests that reached a routing decision, by final status.",
            ["route", "status", "backend"],
            registry=self.registry,
        )
        self.request_duration = Histogram(
            "gateway_request_duration_seconds",
            "Wall time from gateway receiving the request to the response ending.",
            ["route", "backend"],
            buckets=DEFAULT_BUCKETS,
            registry=self.registry,
        )
        self.upstream_duration = Histogram(
            "gateway_upstream_duration_seconds",
            "Wall time from sending upstream to the upstream response being fully read.",
            ["route", "backend"],
            buckets=DEFAULT_BUCKETS,
            registry=self.registry,
        )
        self.ttft = Histogram(
            "gateway_ttft_seconds",
            "Time from gateway receiving a streaming request to the first content event.",
            ["backend"],
            buckets=DEFAULT_BUCKETS,
            registry=self.registry,
        )
        self.in_flight = Gauge(
            "gateway_in_flight",
            "Admitted requests currently holding execution capacity, by backend.",
            ["backend"],
            registry=self.registry,
        )
        self.active_requests = Gauge(
            "gateway_active_requests",
            "Admitted requests currently holding execution capacity (global).",
            registry=self.registry,
        )
        self.queue_depth = Gauge(
            "gateway_queue_depth",
            "Requests currently waiting in admission queues (global).",
            registry=self.registry,
        )
        self.queue_depth_backend = Gauge(
            "gateway_queue_depth_backend",
            "Requests currently waiting in the admission queue for each backend.",
            ["backend"],
            registry=self.registry,
        )
        self.peak_in_flight = Gauge(
            "gateway_admission_peak_in_flight",
            "Highest observed admitted-request count since process start.",
            registry=self.registry,
        )
        self.peak_queue_depth = Gauge(
            "gateway_admission_peak_queue_depth",
            "Highest observed admission queue depth since process start.",
            registry=self.registry,
        )
        self.admission_admitted = Counter(
            "gateway_admission_admitted_total",
            "Requests granted execution capacity (immediately or after waiting).",
            ["backend"],
            registry=self.registry,
        )
        self.admission_rejected = Counter(
            "gateway_admission_rejected_total",
            "Requests rejected because the bounded admission queue was full.",
            ["backend"],
            registry=self.registry,
        )
        self.admission_timed_out = Counter(
            "gateway_admission_timed_out_total",
            "Requests that exceeded queue_timeout_ms while waiting for capacity.",
            ["backend"],
            registry=self.registry,
        )
        self.admission_cancelled = Counter(
            "gateway_admission_cancelled_total",
            "Waiting requests cancelled or abandoned by the client before admission.",
            ["backend"],
            registry=self.registry,
        )
        self.queue_wait = Histogram(
            "gateway_queue_wait_seconds",
            "Time from request arrival to admission; 0 for immediate admission.",
            ["backend"],
            buckets=QUEUE_BUCKETS,
            registry=self.registry,
        )
        self.backend_execution = Histogram(
            "gateway_backend_execution_seconds",
            "Time from admission to request end (excludes queue wait).",
            ["route", "backend"],
            buckets=DEFAULT_BUCKETS,
            registry=self.registry,
        )
        self.backend_health = Gauge(
            "gateway_backend_health",
            "1 when the last health probe succeeded, 0 when it failed.",
            ["backend"],
            registry=self.registry,
        )
        self.upstream_errors = Counter(
            "gateway_upstream_errors_total",
            "Upstream failures by class (connect, timeout, http_status, stream).",
            ["backend", "kind"],
            registry=self.registry,
        )
        self.client_disconnects = Counter(
            "gateway_client_disconnects_total",
            "Streaming responses cancelled because the client went away.",
            ["route"],
            registry=self.registry,
        )
        self.client_cancelled = Counter(
            "gateway_client_cancelled_total",
            "Requests cancelled by the client, by lifecycle stage.",
            ["route", "stage"],
            registry=self.registry,
        )
        self.execution_timeouts = Counter(
            "gateway_execution_timeouts_total",
            "Requests that hit an execution or total deadline before completing.",
            ["backend", "kind"],
            registry=self.registry,
        )
        self.upstream_disconnects = Counter(
            "gateway_upstream_disconnects_total",
            "Upstream disconnects or protocol errors, by stage.",
            ["backend", "stage"],
            registry=self.registry,
        )
        self.stream_terminations = Counter(
            "gateway_stream_terminations_total",
            "Why an SSE stream ended (completed, client_disconnect, upstream_error, deadline).",
            ["backend", "reason"],
            registry=self.registry,
        )
        self.health_checks = Counter(
            "gateway_health_checks_total",
            "Health probe outcomes.",
            ["backend", "result"],
            registry=self.registry,
        )
        self.backend_removed = Counter(
            "gateway_backend_removed_total",
            "Backends removed from routing by the health state machine.",
            ["backend"],
            registry=self.registry,
        )
        self.backend_restored = Counter(
            "gateway_backend_restored_total",
            "Backends restored to routing after consecutive successful probes.",
            ["backend"],
            registry=self.registry,
        )
        self.routing_failovers = Counter(
            "gateway_routing_failovers_total",
            "Requests routed away from an unhealthy preferred backend.",
            ["from_backend", "to_backend"],
            registry=self.registry,
        )
        self.retries = Counter(
            "gateway_retries_total",
            "Retries started after a safe pre-dispatch connection failure.",
            ["backend", "reason"],
            registry=self.registry,
        )
        self.retry_results = Counter(
            "gateway_retry_results_total",
            "Outcome of a retry attempt on the replacement backend.",
            ["from_backend", "to_backend", "result"],
            registry=self.registry,
        )
        self.sse_events = Counter(
            "gateway_sse_events_total",
            "Complete SSE events observed while streaming.",
            ["backend"],
            registry=self.registry,
        )
        self.prompt_tokens_cached = Counter(
            "gateway_prompt_tokens_cached_total",
            "Prompt tokens reported as cache hits in upstream timings or usage.",
            ["backend"],
            registry=self.registry,
        )
        self.prompt_tokens_fresh = Counter(
            "gateway_prompt_tokens_fresh_total",
            "Prompt tokens that required fresh prefill in upstream timings or usage.",
            ["backend"],
            registry=self.registry,
        )
        self.prefix_decisions = Counter(
            "gateway_prefix_routing_total",
            "Prefix routing decisions by strategy and result.",
            ["strategy", "result"],
            registry=self.registry,
        )
        self.prefix_match_chars = Histogram(
            "gateway_prefix_match_chars",
            "Matched textual prefix length for prefix-aware decisions.",
            ["backend"],
            buckets=(32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536),
            registry=self.registry,
        )
        self.prefix_match_tokens = Histogram(
            "gateway_prefix_match_tokens",
            "Matched model-token prefix length for tokenizer-aware decisions.",
            ["backend"],
            buckets=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192),
            registry=self.registry,
        )
        self.cache_evidence = Counter(
            "gateway_cache_evidence_total",
            "Observed upstream cache feedback by backend and result.",
            ["backend", "result"],
            registry=self.registry,
        )
        self.prefix_trie_nodes = Gauge(
            "gateway_prefix_trie_nodes",
            "Current prefix trie node count.",
            registry=self.registry,
        )
        self.prefix_verified_entries = Gauge(
            "gateway_prefix_verified_entries",
            "Current fresh prefix/backend associations verified by cache_n > 0.",
            registry=self.registry,
        )
        self.prefix_evictions = Counter(
            "gateway_prefix_evictions_total",
            "Prefix trie evictions by reason (ttl, lru, reset).",
            ["reason"],
            registry=self.registry,
        )
        self.prefix_registry_updates = Counter(
            "gateway_prefix_registry_updates_total",
            "Runtime router registry updates by action.",
            ["action"],
            registry=self.registry,
        )
        self.retry_prefix_preserved = Counter(
            "gateway_retry_prefix_preserved_total",
            "Retries whose replacement backend matched the request prefix.",
            ["strategy"],
            registry=self.registry,
        )
        self.request_body_rejected = Counter(
            "gateway_request_body_rejected_total",
            "Requests rejected before admission because the body exceeded the limit.",
            ["route"],
            registry=self.registry,
        )
        self.backend_draining = Gauge(
            "gateway_backend_draining",
            "1 when a backend is draining and receives no new work.",
            ["backend"],
            registry=self.registry,
        )
        self.admin_requests = Counter(
            "gateway_admin_requests_total",
            "Admin endpoint requests by action and result.",
            ["action", "result"],
            registry=self.registry,
        )
        self.admin_auth_failures = Counter(
            "gateway_admin_auth_failures_total",
            "Admin requests rejected by the bearer-token check.",
            registry=self.registry,
        )
        self.prompt_tokens = Counter(
            "gateway_prompt_tokens_total",
            "Prompt tokens seen in upstream timings or usage (cache hits plus fresh prefill).",
            ["backend"],
            registry=self.registry,
        )
        self.upstream_cost = Counter(
            "gateway_upstream_cost_total",
            "Observed upstream usage.cost reported by OpenAI-compatible providers.",
            ["backend"],
            registry=self.registry,
        )
        self.model_fallbacks = Counter(
            "gateway_model_fallbacks_total",
            "Requests routed to a fallback logical model target.",
            ["from_model", "to_backend"],
            registry=self.registry,
        )
        self.upstream_rate_limited = Counter(
            "gateway_upstream_rate_limited_total",
            "Upstream HTTP 429 or zero-remaining rate-limit signals observed per provider.",
            ["provider"],
            registry=self.registry,
        )
        self.rpm_paced = Counter(
            "gateway_admission_rpm_paced_total",
            "Requests queued by the provider RPM pacer instead of hitting upstream 429.",
            ["provider"],
            registry=self.registry,
        )

    def observe_usage(self, backend_id: str, cached: int, fresh: int) -> None:
        if cached:
            self.prompt_tokens_cached.labels(backend_id).inc(cached)
        if fresh:
            self.prompt_tokens_fresh.labels(backend_id).inc(fresh)
        if cached or fresh:
            self.prompt_tokens.labels(backend_id).inc(cached + fresh)

    def observe_cost(self, backend_id: str, cost: float) -> None:
        if cost > 0:
            self.upstream_cost.labels(backend_id).inc(cost)

    def sync_prefix_stats(self, stats) -> None:
        """Mirror trie gauges into Prometheus metrics.

        Eviction counters are incremented by the trie callback; only point-in-
        time state is synced here so a scrape cannot double-count them.
        """
        self.prefix_trie_nodes.set(stats.nodes)
        self.prefix_verified_entries.set(stats.verified_entries)

    def render(self) -> bytes:
        return generate_latest(self.registry)
