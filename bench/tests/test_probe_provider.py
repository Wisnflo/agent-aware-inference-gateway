"""Unit tests for the OpenAI-compatible provider capability probe."""

from __future__ import annotations

import json

import httpx
import pytest

from bench.probe_provider import (
    extract_cache_usage,
    extract_rate_limit_headers,
    run_provider_probe,
)


class _ChunkStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk


@pytest.mark.parametrize(
    "payload,expected_cached,expected_field",
    [
        (
            {
                "usage": {
                    "prompt_tokens": 1200,
                    "completion_tokens": 10,
                    "prompt_tokens_details": {"cached_tokens": 1024},
                }
            },
            1024,
            "usage.prompt_tokens_details.cached_tokens",
        ),
        (
            {
                "usage": {
                    "prompt_tokens": 900,
                    "completion_tokens": 8,
                    "prompt_cache_hit_tokens": 512,
                }
            },
            512,
            "usage.prompt_cache_hit_tokens",
        ),
        (
            {
                "usage": {
                    "input_tokens": 800,
                    "output_tokens": 12,
                    "cache_read_input_tokens": 640,
                }
            },
            640,
            "usage.cache_read_input_tokens",
        ),
        (
            {"timings": {"cache_n": 256, "prompt_n": 64, "predicted_n": 16}},
            256,
            "timings.cache_n",
        ),
        (
            {"usage": {"prompt_tokens": 100, "completion_tokens": 5}},
            None,
            None,
        ),
    ],
)
def test_extract_cache_usage_variants(payload, expected_cached, expected_field):
    info = extract_cache_usage(payload)
    assert info.cached_tokens == expected_cached
    assert info.source_field == expected_field


def test_extract_rate_limit_headers_filters_relevant_keys():
    headers = {
        "Content-Type": "application/json",
        "Retry-After": "3",
        "X-RateLimit-Remaining-Requests": "19",
        "X-Custom": "ignored",
    }
    assert extract_rate_limit_headers(headers) == {
        "retry-after": "3",
        "x-ratelimit-remaining-requests": "19",
    }


async def test_probe_detects_explicit_cache_hit_and_stream_usage():
    prefix_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal prefix_calls
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen3.8-chat"}]})
        body = json.loads(request.content)
        if not body.get("stream"):
            return httpx.Response(
                200,
                headers={"x-ratelimit-remaining-requests": "19"},
                json={
                    "usage": {
                        "prompt_tokens": 12,
                        "completion_tokens": 1,
                        "prompt_tokens_details": {"cached_tokens": 0},
                    }
                },
            )
        is_prefix = len(body["messages"]) == 2
        cached = 0
        if is_prefix:
            prefix_calls += 1
            cached = 0 if prefix_calls == 1 else 1920
        chunks = [
            b'data: {"choices":[{"delta":{"content":"OK"}}]}\n\n',
            (
                'data: {"choices":[],"usage":{"prompt_tokens":2048,"completion_tokens":2,'
                f'"prompt_tokens_details":{{"cached_tokens":{cached}}}'
                "}}\n\n"
            ).encode("utf-8"),
            b"data: [DONE]\n\n",
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_ChunkStream(chunks),
        )

    async with httpx.AsyncClient(
        base_url="https://mock.api/v1",
        transport=httpx.MockTransport(handler),
    ) as client:
        report = await run_provider_probe(
            client,
            base_url="https://mock.api/v1",
            models=["qwen3.8-chat"],
            prefix_approx_tokens=512,
        )

    assert report.models_endpoint_ok is True
    assert report.models_endpoint_count == 1
    m = report.models[0]
    assert m.listed_in_models_endpoint is True
    assert m.non_stream.ok is True
    assert m.stream.accepts_include_usage is True
    assert m.stream.stream_usage_seen is True
    assert m.stream.done_marker_seen is True
    assert m.prefix_pair.explicit_cache_hit is True
    assert m.prefix_pair.first_cached_tokens == 0
    assert m.prefix_pair.second_cached_tokens == 1920
    assert report.recommended_config == {
        "supports_models_endpoint": True,
        "inject_stream_include_usage": True,
        "cache_evidence_mode": "explicit",
        "detected_cache_fields": ["usage.prompt_tokens_details.cached_tokens"],
        "observed_explicit_prefix_cache_hit": True,
    }


async def test_probe_falls_back_when_stream_options_rejected_and_no_cache_field():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(404, text="not found")
        body = json.loads(request.content)
        if not body.get("stream"):
            return httpx.Response(
                200,
                json={"usage": {"prompt_tokens": 10, "completion_tokens": 2}},
            )
        if "stream_options" in body:
            return httpx.Response(400, text="unknown field: stream_options")
        chunks = [
            b'data: {"choices":[{"delta":{"content":"1 2 3"}}]}\n\n',
            b"data: [DONE]\n\n",
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_ChunkStream(chunks),
        )

    async with httpx.AsyncClient(
        base_url="https://mock.api/v1",
        transport=httpx.MockTransport(handler),
    ) as client:
        report = await run_provider_probe(
            client,
            base_url="https://mock.api/v1",
            models=["deepseek-flash-2"],
            prefix_approx_tokens=512,
        )

    m = report.models[0]
    assert report.models_endpoint_ok is False
    assert m.stream.ok is True
    assert m.stream.accepts_include_usage is False
    assert m.prefix_pair.ok is True
    assert m.prefix_pair.explicit_cache_hit is False
    assert report.recommended_config == {
        "supports_models_endpoint": False,
        "inject_stream_include_usage": False,
        "cache_evidence_mode": "none",
        "detected_cache_fields": [],
        "observed_explicit_prefix_cache_hit": False,
    }
