"""Read-only capability probe for OpenAI-compatible cloud or local providers.

Runs a small, bounded set of requests against a provider endpoint to measure:
1. Whether ``GET /models`` lists the configured models.
2. What ``usage`` and prompt-cache hit fields are returned in non-streaming mode.
3. Whether ``stream_options={"include_usage": true}`` is accepted in SSE mode
   and whether the terminal chunk carries usage/cache telemetry.
4. Whether repeating a ~2K-token shared prefix twice triggers explicit cache
   hits (``cached_tokens > 0``) or measurable TTFT reduction.
5. Rate-limit headers (``retry-after``, ``x-ratelimit-*``) and optional short
   concurrency burst behavior when ``--concurrency-burst > 0`` is specified.

The API key is read strictly from an environment variable and is never printed
or written to the output report.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import httpx

from gateway.sse import SSEEventDecoder, first_content

RATE_LIMIT_HEADER_PREFIXES = ("retry-after", "x-ratelimit-", "ratelimit-")


@dataclass(frozen=True)
class CacheUsageInfo:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    source_field: str | None = None
    raw_usage_keys: tuple[str, ...] = ()


@dataclass
class NonStreamProbeResult:
    ok: bool
    status_code: int | None = None
    latency_ms: float | None = None
    usage: CacheUsageInfo = field(default_factory=CacheUsageInfo)
    rate_limit_headers: dict[str, str] = field(default_factory=dict)
    error: str | None = None


@dataclass
class StreamProbeResult:
    ok: bool
    status_code: int | None = None
    accepts_include_usage: bool = False
    stream_usage_seen: bool = False
    done_marker_seen: bool = False
    ttft_ms: float | None = None
    total_ms: float | None = None
    usage: CacheUsageInfo = field(default_factory=CacheUsageInfo)
    rate_limit_headers: dict[str, str] = field(default_factory=dict)
    error: str | None = None


@dataclass
class PrefixPairProbeResult:
    ok: bool
    prefix_approx_tokens: int
    first_ttft_ms: float | None = None
    second_ttft_ms: float | None = None
    first_cached_tokens: int | None = None
    second_cached_tokens: int | None = None
    explicit_cache_hit: bool = False
    ttft_speedup_ratio: float | None = None
    error: str | None = None


@dataclass
class ModelProbeReport:
    model: str
    listed_in_models_endpoint: bool | None
    non_stream: NonStreamProbeResult
    stream: StreamProbeResult
    prefix_pair: PrefixPairProbeResult


@dataclass
class ConcurrencyBurstReport:
    burst_size: int
    model: str
    status_counts: dict[str, int]
    errors: int
    rate_limit_headers_sample: dict[str, str]


@dataclass
class ProviderProbeReport:
    base_url: str
    probed_at_unix: float
    models_endpoint_ok: bool
    models_endpoint_status: int | None
    models_endpoint_count: int | None
    models: list[ModelProbeReport]
    recommended_config: dict[str, Any]
    concurrency_burst: ConcurrencyBurstReport | None = None


def _as_non_neg_int(value: Any) -> int | None:
    if type(value) is int and value >= 0:
        return value
    return None


def extract_cache_usage(payload: Any) -> CacheUsageInfo:
    """Extract prompt/completion/cached token counts from OpenAI or llama.cpp payloads."""
    if not isinstance(payload, dict):
        return CacheUsageInfo()

    timings = payload.get("timings")
    if isinstance(timings, dict):
        cache_n = _as_non_neg_int(timings.get("cache_n"))
        prompt_n = _as_non_neg_int(timings.get("prompt_n"))
        predicted_n = _as_non_neg_int(timings.get("predicted_n"))
        if cache_n is not None or prompt_n is not None:
            total_prompt = (
                (cache_n or 0) + (prompt_n or 0)
                if (cache_n is not None and prompt_n is not None)
                else prompt_n
            )
            return CacheUsageInfo(
                prompt_tokens=total_prompt,
                completion_tokens=predicted_n,
                cached_tokens=cache_n,
                source_field="timings.cache_n" if cache_n is not None else None,
                raw_usage_keys=tuple(sorted(timings.keys())),
            )

    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return CacheUsageInfo()

    prompt_tokens = _as_non_neg_int(usage.get("prompt_tokens"))
    if prompt_tokens is None:
        prompt_tokens = _as_non_neg_int(usage.get("input_tokens"))
    completion_tokens = _as_non_neg_int(usage.get("completion_tokens"))
    if completion_tokens is None:
        completion_tokens = _as_non_neg_int(usage.get("output_tokens"))

    cached_tokens: int | None = None
    source_field: str | None = None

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

    if cached_tokens is None:
        val = _as_non_neg_int(usage.get("cache_read_input_tokens"))
        if val is not None:
            cached_tokens = val
            source_field = "usage.cache_read_input_tokens"

    return CacheUsageInfo(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        source_field=source_field,
        raw_usage_keys=tuple(sorted(usage.keys())),
    )


def extract_rate_limit_headers(headers: Mapping[str, str]) -> dict[str, str]:
    found: dict[str, str] = {}
    for key, value in headers.items():
        lowered = key.lower()
        if any(lowered.startswith(prefix) for prefix in RATE_LIMIT_HEADER_PREFIXES):
            found[lowered] = value
    return found


def build_shared_prefix(target_approx_tokens: int = 2048) -> str:
    """Build a deterministic long system prompt (~2K tokens) to trigger prefix caching."""
    unit = (
        "You are a deterministic systems engineering assistant operating inside an "
        "automated evaluation harness. Follow all formatting rules strictly, keep "
        "answers concise, preserve numeric precision, and never invent tool outputs. "
    )
    # Rough approximation: ~4 chars per token in English prose.
    target_chars = max(512, target_approx_tokens * 4)
    repeats = (target_chars // len(unit)) + 1
    segments = [f"[Rule-{idx:03d}] {unit}" for idx in range(repeats)]
    text = "\n".join(segments)
    return text[:target_chars]


async def probe_models_endpoint(
    client: httpx.AsyncClient,
) -> tuple[bool, int | None, set[str] | None]:
    try:
        resp = await client.get("/models")
    except httpx.HTTPError:
        return False, None, None
    if resp.status_code != 200:
        return False, resp.status_code, None
    try:
        data = resp.json()
    except ValueError:
        return False, resp.status_code, None
    items = data.get("data") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return True, resp.status_code, set()
    ids = {
        item["id"]
        for item in items
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    }
    return True, resp.status_code, ids


async def probe_non_stream(
    client: httpx.AsyncClient, model: str
) -> NonStreamProbeResult:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with the single word OK."}],
        "max_tokens": 16,
        "temperature": 0,
        "stream": False,
    }
    started = time.perf_counter()
    try:
        resp = await client.post("/chat/completions", json=payload)
    except httpx.HTTPError as exc:
        return NonStreamProbeResult(ok=False, error=f"{type(exc).__name__}: {exc}")
    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
    rl_headers = extract_rate_limit_headers(resp.headers)
    if resp.status_code != 200:
        return NonStreamProbeResult(
            ok=False,
            status_code=resp.status_code,
            latency_ms=latency_ms,
            rate_limit_headers=rl_headers,
            error=resp.text[:240],
        )
    try:
        body = resp.json()
    except ValueError as exc:
        return NonStreamProbeResult(
            ok=False,
            status_code=resp.status_code,
            latency_ms=latency_ms,
            rate_limit_headers=rl_headers,
            error=f"invalid_json: {exc}",
        )
    return NonStreamProbeResult(
        ok=True,
        status_code=resp.status_code,
        latency_ms=latency_ms,
        usage=extract_cache_usage(body),
        rate_limit_headers=rl_headers,
    )


async def _run_single_stream(
    client: httpx.AsyncClient,
    payload: dict[str, Any],
) -> tuple[bool, int | None, bool, float | None, float | None, CacheUsageInfo, dict[str, str], str | None]:
    started = time.perf_counter()
    ttft_ms: float | None = None
    done_seen = False
    usage_info = CacheUsageInfo()
    decoder = SSEEventDecoder()
    try:
        async with client.stream("POST", "/chat/completions", json=payload) as resp:
            rl_headers = extract_rate_limit_headers(resp.headers)
            if resp.status_code != 200:
                raw_err = (await resp.aread()).decode("utf-8", errors="replace")[:240]
                return (
                    False,
                    resp.status_code,
                    False,
                    None,
                    round((time.perf_counter() - started) * 1000.0, 2),
                    usage_info,
                    rl_headers,
                    raw_err,
                )
            async for chunk in resp.aiter_raw():
                for event in decoder.feed(chunk):
                    if event.data.strip() == "[DONE]":
                        done_seen = True
                        continue
                    obj = event.json()
                    if obj is None:
                        continue
                    if ttft_ms is None and first_content(obj) is not None:
                        ttft_ms = round((time.perf_counter() - started) * 1000.0, 2)
                    candidate = extract_cache_usage(obj)
                    if candidate.prompt_tokens is not None or candidate.cached_tokens is not None:
                        usage_info = candidate
            for event in decoder.flush():
                if event.data.strip() == "[DONE]":
                    done_seen = True
                    continue
                obj = event.json()
                if obj is None:
                    continue
                if ttft_ms is None and first_content(obj) is not None:
                    ttft_ms = round((time.perf_counter() - started) * 1000.0, 2)
                candidate = extract_cache_usage(obj)
                if candidate.prompt_tokens is not None or candidate.cached_tokens is not None:
                    usage_info = candidate
            total_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return True, resp.status_code, done_seen, ttft_ms, total_ms, usage_info, rl_headers, None
    except httpx.HTTPError as exc:
        return (
            False,
            None,
            False,
            ttft_ms,
            round((time.perf_counter() - started) * 1000.0, 2),
            usage_info,
            {},
            f"{type(exc).__name__}: {exc}",
        )


async def probe_stream(client: httpx.AsyncClient, model: str) -> StreamProbeResult:
    base_payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Count from 1 to 3."}],
        "max_tokens": 24,
        "temperature": 0,
        "stream": True,
    }
    with_opt = {**base_payload, "stream_options": {"include_usage": True}}
    ok, status, done, ttft, total, usage, rl_headers, err = await _run_single_stream(
        client, with_opt
    )
    if ok:
        has_usage = usage.prompt_tokens is not None or usage.cached_tokens is not None
        return StreamProbeResult(
            ok=True,
            status_code=status,
            accepts_include_usage=True,
            stream_usage_seen=has_usage,
            done_marker_seen=done,
            ttft_ms=ttft,
            total_ms=total,
            usage=usage,
            rate_limit_headers=rl_headers,
        )

    # Some OpenAI-compatible gateways reject stream_options with 400/422.
    if status in (400, 422):
        ok2, status2, done2, ttft2, total2, usage2, rl2, err2 = await _run_single_stream(
            client, base_payload
        )
        has_usage2 = usage2.prompt_tokens is not None or usage2.cached_tokens is not None
        return StreamProbeResult(
            ok=ok2,
            status_code=status2,
            accepts_include_usage=False,
            stream_usage_seen=has_usage2,
            done_marker_seen=done2,
            ttft_ms=ttft2,
            total_ms=total2,
            usage=usage2,
            rate_limit_headers=rl2,
            error=err2,
        )

    return StreamProbeResult(
        ok=False,
        status_code=status,
        accepts_include_usage=False,
        stream_usage_seen=False,
        done_marker_seen=done,
        ttft_ms=ttft,
        total_ms=total,
        usage=usage,
        rate_limit_headers=rl_headers,
        error=err,
    )


async def probe_prefix_pair(
    client: httpx.AsyncClient,
    model: str,
    *,
    include_usage_opt: bool,
    approx_tokens: int = 2048,
) -> PrefixPairProbeResult:
    shared_prefix = build_shared_prefix(approx_tokens)

    def make_payload(suffix: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": shared_prefix},
                {"role": "user", "content": suffix},
            ],
            "max_tokens": 12,
            "temperature": 0,
            "stream": True,
        }
        if include_usage_opt:
            payload["stream_options"] = {"include_usage": True}
        return payload

    ok1, _, _, ttft1, _, usage1, _, err1 = await _run_single_stream(
        client, make_payload("Probe turn 1: reply with A.")
    )
    if not ok1:
        return PrefixPairProbeResult(
            ok=False,
            prefix_approx_tokens=approx_tokens,
            error=f"call_1_failed: {err1}",
        )

    ok2, _, _, ttft2, _, usage2, _, err2 = await _run_single_stream(
        client, make_payload("Probe turn 2: reply with B.")
    )
    if not ok2:
        return PrefixPairProbeResult(
            ok=False,
            prefix_approx_tokens=approx_tokens,
            first_ttft_ms=ttft1,
            first_cached_tokens=usage1.cached_tokens,
            error=f"call_2_failed: {err2}",
        )

    speedup: float | None = None
    if ttft1 is not None and ttft2 is not None and ttft2 > 0:
        speedup = round(ttft1 / ttft2, 2)

    explicit_hit = (usage2.cached_tokens or 0) > 0
    return PrefixPairProbeResult(
        ok=True,
        prefix_approx_tokens=approx_tokens,
        first_ttft_ms=ttft1,
        second_ttft_ms=ttft2,
        first_cached_tokens=usage1.cached_tokens,
        second_cached_tokens=usage2.cached_tokens,
        explicit_cache_hit=explicit_hit,
        ttft_speedup_ratio=speedup,
    )


async def probe_concurrency_burst(
    client: httpx.AsyncClient,
    model: str,
    burst_size: int,
) -> ConcurrencyBurstReport:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Say hi."}],
        "max_tokens": 4,
        "temperature": 0,
        "stream": False,
    }

    async def one():
        try:
            resp = await client.post("/chat/completions", json=payload)
            return resp.status_code, extract_rate_limit_headers(resp.headers)
        except httpx.HTTPError:
            return None, {}

    results = await asyncio.gather(*(one() for _ in range(burst_size)))
    status_counts: dict[str, int] = {}
    errors = 0
    sample_headers: dict[str, str] = {}
    for status, headers in results:
        if status is None:
            errors += 1
        else:
            key = str(status)
            status_counts[key] = status_counts.get(key, 0) + 1
        if headers and not sample_headers:
            sample_headers = headers
    return ConcurrencyBurstReport(
        burst_size=burst_size,
        model=model,
        status_counts=status_counts,
        errors=errors,
        rate_limit_headers_sample=sample_headers,
    )


def summarize_recommendations(
    models_endpoint_ok: bool,
    reports: Sequence[ModelProbeReport],
) -> dict[str, Any]:
    any_accepts_include_usage = any(r.stream.accepts_include_usage for r in reports)
    all_accept_include_usage = bool(reports) and all(
        r.stream.accepts_include_usage for r in reports if r.stream.ok
    )
    detected_fields = sorted(
        {
            field_name
            for r in reports
            for field_name in (r.non_stream.usage.source_field, r.stream.usage.source_field)
            if field_name
        }
    )
    any_explicit_cache_hit = any(r.prefix_pair.explicit_cache_hit for r in reports)
    return {
        "supports_models_endpoint": models_endpoint_ok,
        "inject_stream_include_usage": bool(
            any_accepts_include_usage and all_accept_include_usage
        ),
        "cache_evidence_mode": "explicit" if detected_fields else "none",
        "detected_cache_fields": detected_fields,
        "observed_explicit_prefix_cache_hit": any_explicit_cache_hit,
    }


async def run_provider_probe(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    models: Sequence[str],
    prefix_approx_tokens: int = 2048,
    concurrency_burst: int = 0,
) -> ProviderProbeReport:
    models_ok, models_status, listed_ids = await probe_models_endpoint(client)
    model_reports: list[ModelProbeReport] = []
    for model in models:
        non_stream = await probe_non_stream(client, model)
        stream = await probe_stream(client, model)
        prefix_pair = await probe_prefix_pair(
            client,
            model,
            include_usage_opt=stream.accepts_include_usage,
            approx_tokens=prefix_approx_tokens,
        )
        listed = None if listed_ids is None else (model in listed_ids)
        model_reports.append(
            ModelProbeReport(
                model=model,
                listed_in_models_endpoint=listed,
                non_stream=non_stream,
                stream=stream,
                prefix_pair=prefix_pair,
            )
        )

    burst_report = None
    if concurrency_burst > 0 and models:
        burst_report = await probe_concurrency_burst(client, models[0], concurrency_burst)

    recommendations = summarize_recommendations(models_ok, model_reports)
    return ProviderProbeReport(
        base_url=base_url,
        probed_at_unix=round(time.time(), 3),
        models_endpoint_ok=models_ok,
        models_endpoint_status=models_status,
        models_endpoint_count=None if listed_ids is None else len(listed_ids),
        models=model_reports,
        recommended_config=recommendations,
        concurrency_burst=burst_report,
    )


def _print_summary(report: ProviderProbeReport) -> None:
    print(f"Provider: {report.base_url}")
    print(
        f"/models: ok={report.models_endpoint_ok} "
        f"status={report.models_endpoint_status} count={report.models_endpoint_count}"
    )
    print("-" * 88)
    print(
        f"{'Model':28} {'NonStream':10} {'StreamOpt':10} {'CacheField':20} "
        f"{'Hit1->Hit2':12} {'TTFT1->2(ms)':16}"
    )
    for item in report.models:
        ns_ok = f"{item.non_stream.status_code}" if item.non_stream.ok else "ERR"
        st_opt = (
            "yes"
            if item.stream.accepts_include_usage
            else ("no-opt" if item.stream.ok else "ERR")
        )
        field_name = (
            item.stream.usage.source_field
            or item.non_stream.usage.source_field
            or "none"
        )
        short_field = field_name.split(".")[-1]
        hit_pair = (
            f"{item.prefix_pair.first_cached_tokens}->{item.prefix_pair.second_cached_tokens}"
            if item.prefix_pair.ok
            else "ERR"
        )
        ttft_pair = (
            f"{item.prefix_pair.first_ttft_ms}->{item.prefix_pair.second_ttft_ms}"
            if item.prefix_pair.ok
            else "ERR"
        )
        print(
            f"{item.model[:28]:28} {ns_ok:10} {st_opt:10} {short_field[:20]:20} "
            f"{hit_pair[:12]:12} {ttft_pair[:16]:16}"
        )
    print("-" * 88)
    print("Recommended provider config:", json.dumps(report.recommended_config))
    if report.concurrency_burst is not None:
        print("Concurrency burst:", json.dumps(asdict(report.concurrency_burst)))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Probe an OpenAI-compatible provider's usage, streaming, and prefix-caching capabilities."
    )
    parser.add_argument(
        "--base-url",
        required=True,
        help="Provider base URL including /v1 (e.g. https://api.example.com/v1).",
    )
    parser.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="Environment variable name holding the Bearer token (default: OPENAI_API_KEY).",
    )
    parser.add_argument(
        "--models",
        required=True,
        help="Comma-separated list of model names to probe (e.g. qwen3.8-chat,deepseek-flash-2).",
    )
    parser.add_argument(
        "--prefix-tokens",
        type=int,
        default=2048,
        help="Approximate shared prefix size in tokens for the cache-pair probe (default: 2048).",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=60.0,
        help="Per-request timeout in seconds (default: 60.0).",
    )
    parser.add_argument(
        "--concurrency-burst",
        type=int,
        default=0,
        help="Optional short burst concurrency count on the first model to observe 429 headers (default: 0 = disabled).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to write machine-readable JSON report.",
    )
    args = parser.parse_args(argv)

    api_key = os.environ.get(args.api_key_env, "").strip()
    headers: dict[str, str] = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if not models:
        print("error: --models must contain at least one model name", file=sys.stderr)
        return 2

    async def _run() -> ProviderProbeReport:
        async with httpx.AsyncClient(
            base_url=args.base_url.rstrip("/"),
            headers=headers,
            timeout=httpx.Timeout(args.timeout_s),
        ) as client:
            return await run_provider_probe(
                client,
                base_url=args.base_url.rstrip("/"),
                models=models,
                prefix_approx_tokens=args.prefix_tokens,
                concurrency_burst=args.concurrency_burst,
            )

    report = asyncio.run(_run())
    _print_summary(report)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(asdict(report), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote report to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
