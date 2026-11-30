"""Unit tests for W1–W4 Agent workloads and 5-metric benchmark aggregation."""

from __future__ import annotations

import json

import httpx
import pytest

from bench.agent_workloads import (
    build_w1_multi_turn,
    build_w2_kv_thrashing,
    build_w3_bulkhead_chaos,
    build_w4_hybrid_cascade,
)
from bench.run_agent_bench import run_trajectories, summarize_benchmark


class _ChunkStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk


def test_workload_generators_shape_and_isolation():
    w1 = build_w1_multi_turn(model="cloud-chat", trajectories=3, turns_per_trajectory=4)
    assert len(w1) == 3
    assert all(len(t.turns) == 4 for t in w1)
    # Multi-turn history must strictly grow across turns.
    msg_counts = [len(turn.payload["messages"]) for turn in w1[0].turns]
    assert msg_counts == [2, 4, 6, 8]

    w2 = build_w2_kv_thrashing(agent_trajectories=2, noise_requests=2)
    assert sum(1 for t in w2 if t.kind == "agent") == 2
    assert sum(1 for t in w2 if t.kind == "noise") == 2

    w3 = build_w3_bulkhead_chaos(
        text_model="cloud-chat",
        heavy_model="qwen-image-2.1",
        heavy_route="/v1/images/generations",
        agent_trajectories=2,
        heavy_requests=2,
    )
    heavy = [t for t in w3 if t.kind == "heavy_interference"]
    assert len(heavy) == 2
    assert heavy[0].turns[0].route == "/v1/images/generations"
    assert heavy[0].turns[0].stream is False

    w4 = build_w4_hybrid_cascade(
        fast_model="local-fast", reasoning_model="cloud-reasoning", trajectories=2
    )
    assert [t.model for t in w4[0].turns] == [
        "local-fast",
        "local-fast",
        "cloud-reasoning",
        "local-fast",
    ]


async def test_run_trajectories_tracks_reasoning_ttft_cache_cost_and_failures():
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        body = json.loads(request.content)
        session = request.headers.get("x-session-id", "")
        # Simulate a 429 on trajectory 1 turn 1 so trajectory completion is partial.
        if session == "w1-agent-001" and len(body["messages"]) == 4:
            return httpx.Response(
                429,
                headers={"x-gateway-backend": "cloud:chat"},
                json={"error": {"type": "queue_full"}},
            )
        cached = 1024 if len(body["messages"]) > 2 else 0
        chunks = [
            b'data: {"choices":[{"delta":{"reasoning_content":"step"}}]}\n\n',
            (
                'data: {"choices":[],"usage":{"prompt_tokens":2048,"completion_tokens":8,'
                f'"cost":0.002,"prompt_tokens_details":{{"cached_tokens":{cached}}}'
                "}}\n\n"
            ).encode("utf-8"),
            b"data: [DONE]\n\n",
        ]
        return httpx.Response(
            200,
            headers={
                "content-type": "text/event-stream",
                "x-gateway-backend": "cloud:chat",
                "x-gateway-queue-ms": "1.5",
            },
            stream=_ChunkStream(chunks),
        )

    trajs = build_w1_multi_turn(model="cloud-chat", trajectories=2, turns_per_trajectory=2)
    async with httpx.AsyncClient(
        base_url="http://mock-gateway",
        transport=httpx.MockTransport(handler),
    ) as client:
        turns, traj_outcomes = await run_trajectories(
            client, trajs, concurrency=2, ttft_slo_ms=5000.0, total_slo_ms=10000.0
        )

    summary = summarize_benchmark(turns, traj_outcomes, role_filter="agent")
    assert summary["offered_turns"] == 4
    assert summary["completed_turns"] == 3
    assert summary["http_429_count"] == 1
    assert summary["trajectories_total"] == 2
    assert summary["trajectories_completed"] == 1
    assert summary["trajectory_completion_pct"] == 50.0
    assert summary["ttft_ms_p50"] is not None
    # 3 completed turns: 2048 * 3 = 6144 prompt tokens, 1024 cached on turn 2 of traj 0.
    assert summary["prompt_tokens_total"] == 6144
    assert summary["cached_tokens_total"] == 1024
    assert summary["effective_cached_token_ratio"] == pytest.approx(1024 / 6144, abs=1e-4)
    assert summary["observed_cost_total"] == pytest.approx(0.006)
    assert summary["queue_ms_p50"] == 1.5
