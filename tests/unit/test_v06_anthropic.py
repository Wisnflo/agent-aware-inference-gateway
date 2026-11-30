"""Unit & ASGI integration tests for v0.6 native Anthropic /v1/messages & Claude Code support."""

from __future__ import annotations

import json

import httpx
import pytest
from starlette.requests import Request

from gateway.config import config_from_mapping
from gateway.models import (
    CACHE_EVIDENCE_EXPLICIT,
    PROTOCOL_OPENAI_COMPAT,
    ROUTE_ANTHROPIC_MESSAGES,
    UpstreamProviderConfig,
    extract_usage_observation,
)
from gateway.prefix import extract_prompt
from gateway.proxy import _extract_priority, _inspect_body
from gateway.server import create_app
from gateway.sse import first_content


class _ChunkStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk


def test_anthropic_upstream_path_dedup():
    with_v1 = UpstreamProviderConfig(
        id="cloud-v1",
        url="http://localhost:19000/v1",
        protocol=PROTOCOL_OPENAI_COMPAT,
    )
    assert with_v1.upstream_path_for(ROUTE_ANTHROPIC_MESSAGES) == "/messages"

    without_v1 = UpstreamProviderConfig(
        id="cloud-root",
        url="http://localhost:19000",
        protocol=PROTOCOL_OPENAI_COMPAT,
    )
    assert without_v1.upstream_path_for(ROUTE_ANTHROPIC_MESSAGES) == "/v1/messages"


def test_anthropic_sse_first_content_and_usage_observation():
    assert (
        first_content(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "thinking_delta", "thinking": "Let me inspect..."},
            }
        )
        == "Let me inspect..."
    )
    assert (
        first_content(
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "text_delta", "text": "Hello"},
            }
        )
        == "Hello"
    )
    assert (
        first_content(
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": "{\"path\":"},
            }
        )
        == "{\"path\":"
    )
    assert (
        first_content(
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "tool_use", "id": "toolu_1", "name": "Read"},
            }
        )
        == "<tool_call>"
    )

    msg_start = {
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "usage": {
                "input_tokens": 200,
                "cache_creation_input_tokens": 100,
                "cache_read_input_tokens": 1700,
                "output_tokens": 0,
            },
        },
    }
    obs = extract_usage_observation(msg_start)
    assert obs is not None
    assert obs.cached_tokens == 1700
    assert obs.fresh_prompt_tokens == 300
    assert obs.prompt_tokens == 2000
    assert obs.cache_evidence_mode == CACHE_EVIDENCE_EXPLICIT
    assert obs.source_field == "usage.cache_read_input_tokens"


def test_anthropic_extract_prompt_handles_system_blocks_tools_and_skips_images():
    body = json.dumps(
        {
            "model": "qwen3.8-chat",
            "system": [
                {"type": "text", "text": "You are Claude Code."},
                {"type": "text", "text": "Always run tests."},
            ],
            "tools": [{"name": "Read", "input_schema": {"type": "object"}}],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Inspect gateway"},
                        {
                            "type": "image",
                            "source": {"type": "base64", "data": "AAAA_SECRET_BASE64"},
                        },
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "Read", "input": {"p": "a.py"}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t1", "content": "print(1)"}
                    ],
                },
            ],
        }
    ).encode("utf-8")

    prompt = extract_prompt(ROUTE_ANTHROPIC_MESSAGES, body)
    assert "You are Claude Code." in prompt
    assert "tools:" in prompt
    assert "tool_use(Read)" in prompt
    assert "print(1)" in prompt
    assert "AAAA_SECRET_BASE64" not in prompt

    meta = _inspect_body(ROUTE_ANTHROPIC_MESSAGES, body)
    assert meta.has_vision is True
    assert meta.message_count == 3


def test_implicit_priority_from_message_count():
    req = Request({"type": "http", "headers": []})
    assert _extract_priority(req, message_count=2, infer_from_messages=True) == 0
    assert _extract_priority(req, message_count=10, infer_from_messages=True) == 5
    assert _extract_priority(req, message_count=10, infer_from_messages=False) == 0

    req_explicit = Request({"type": "http", "headers": [(b"x-agent-step", b"9")]})
    assert _extract_priority(req_explicit, message_count=4, infer_from_messages=True) == 9


async def test_v1_messages_streaming_passthrough_headers_ttft_and_cache():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["anthropic_version"] = request.headers.get("anthropic-version")
        captured["anthropic_beta"] = request.headers.get("anthropic-beta")
        captured["authorization"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content)
        chunks = [
            (
                b"event: message_start\n"
                b'data: {"type":"message_start","message":{"id":"msg_1","usage":'
                b'{"input_tokens":150,"cache_creation_input_tokens":50,"cache_read_input_tokens":1800}}}\n\n'
            ),
            (
                b"event: content_block_delta\n"
                b'data: {"type":"content_block_delta","index":0,'
                b'"delta":{"type":"thinking_delta","thinking":"Checking..."}}\n\n'
            ),
            (
                b"event: content_block_delta\n"
                b'data: {"type":"content_block_delta","index":1,'
                b'"delta":{"type":"text_delta","text":"Done."}}\n\n'
            ),
            (
                b"event: message_delta\n"
                b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
                b'"usage":{"output_tokens":12}}\n\n'
            ),
            b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_ChunkStream(chunks),
        )

    cfg = config_from_mapping(
        {
            "server": {"strategy": "kv_cache_aware"},
            "providers": [
                {
                    "id": "cloud-main",
                    "protocol": "openai_compat",
                    "url": "http://localhost:19000",
                    "max_in_flight": 20,
                    "rpm_limit": 20,
                    "health_mode": "passive_only",
                    "inject_stream_include_usage": True,
                }
            ],
            "targets": [
                {
                    "id": "cloud:qwen3.8-chat",
                    "logical_model": "qwen3.8-chat",
                    "provider_id": "cloud-main",
                    "upstream_model": "qwen3.8-chat",
                    "tier": "chat",
                }
            ],
        }
    )
    app = create_app(cfg)
    backend = app.state.pool.get("cloud:qwen3.8-chat")
    backend.healthy = True

    async with httpx.AsyncClient(
        base_url="http://localhost:19000",
        transport=httpx.MockTransport(handler),
    ) as upstream_client:
        backend.client = upstream_client
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway",
        ) as client:
            payload = {
                "model": "qwen3.8-chat",
                "max_tokens": 128,
                "stream": True,
                "system": [{"type": "text", "text": "You are Claude Code."}],
                "messages": [{"role": "user", "content": "Fix bug"}],
            }
            resp = await client.post(
                "/v1/messages",
                headers={
                    "anthropic-version": "2023-06-01",
                    "anthropic-beta": "prompt-caching-2024-07-31",
                    "authorization": "Bearer passthrough-token",
                },
                json=payload,
            )
            assert resp.status_code == 200
            assert resp.headers["x-gateway-backend"] == "cloud:qwen3.8-chat"
            assert "message_stop" in resp.text

    assert captured["path"] == "/v1/messages"
    assert captured["anthropic_version"] == "2023-06-01"
    assert captured["anthropic_beta"] == "prompt-caching-2024-07-31"
    assert captured["authorization"] == "Bearer passthrough-token"
    # OpenAI stream_options must NOT be injected into Anthropic /v1/messages requests.
    assert "stream_options" not in captured["body"]

    metrics = app.state.metrics
    assert metrics.prompt_tokens_cached.labels("cloud:qwen3.8-chat")._value.get() == 1800
    assert metrics.prompt_tokens_fresh.labels("cloud:qwen3.8-chat")._value.get() == 200
    assert metrics.prompt_tokens.labels("cloud:qwen3.8-chat")._value.get() == 2000
    assert metrics.ttft.labels("cloud:qwen3.8-chat")._sum.get() > 0


async def test_v1_messages_deduplicates_repeated_sse_usage_chunks():
    """Upstream proxies may repeat usage on multiple SSE chunks; count once per stream."""

    def handler(request: httpx.Request) -> httpx.Response:
        chunks = [
            (
                b"event: message_start\n"
                b'data: {"type":"message_start","message":{"id":"msg_2","usage":'
                b'{"input_tokens":500,"cache_read_input_tokens":1500}}}\n\n'
            ),
            (
                b"event: content_block_delta\n"
                b'data: {"type":"content_block_delta","index":0,'
                b'"delta":{"type":"text_delta","text":"Hi"},'
                b'"usage":{"input_tokens":500,"cache_read_input_tokens":1500}}\n\n'
            ),
            (
                b"event: message_delta\n"
                b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
                b'"usage":{"input_tokens":500,"cache_read_input_tokens":1500,"output_tokens":5}}\n\n'
            ),
            b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_ChunkStream(chunks),
        )

    cfg = config_from_mapping(
        {
            "providers": [
                {
                    "id": "cloud-main",
                    "protocol": "openai_compat",
                    "url": "http://localhost:19000",
                    "health_mode": "passive_only",
                }
            ],
            "targets": [
                {
                    "id": "cloud:qwen3.8-chat",
                    "logical_model": "qwen3.8-chat",
                    "provider_id": "cloud-main",
                    "upstream_model": "qwen3.8-chat",
                }
            ],
        }
    )
    app = create_app(cfg)
    backend = app.state.pool.get("cloud:qwen3.8-chat")
    backend.healthy = True

    async with httpx.AsyncClient(
        base_url="http://localhost:19000",
        transport=httpx.MockTransport(handler),
    ) as upstream_client:
        backend.client = upstream_client
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway",
        ) as client:
            resp = await client.post(
                "/v1/messages",
                json={"model": "qwen3.8-chat", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
            )
            assert resp.status_code == 200

    metrics = app.state.metrics
    assert metrics.prompt_tokens_cached.labels("cloud:qwen3.8-chat")._value.get() == 1500
    assert metrics.prompt_tokens_fresh.labels("cloud:qwen3.8-chat")._value.get() == 500
    assert metrics.prompt_tokens.labels("cloud:qwen3.8-chat")._value.get() == 2000
