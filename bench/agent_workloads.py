"""Realistic multi-turn Agent workloads (W1–W4) for gateway quantification.

Unlike fixed-string repeat tests, these workloads model growing multi-turn
Agent trajectories with shared system/tool schemas, KV-eviction noise,
multimodal bulkhead interference, and local+cloud hybrid cascades.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

DEFAULT_SEED = 20261129

_DOMAIN_WORDS = (
    "telemetry latency cache prefix router admission queue bulkhead circuit "
    "breaker fallback trajectory scheduler token budget throughput goodput "
    "provider replica shard eviction prefill decode attention context window "
    "observability metric histogram percentile timeout deadline retry stream "
    "checkpoint artifact evaluation regression ablation benchmark workload"
).split()

_SAMPLE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "query_metrics",
            "description": "Query Prometheus time-series metrics for a target service and time window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "metric": {"type": "string"},
                    "backend": {"type": "string"},
                    "window_s": {"type": "integer"},
                },
                "required": ["metric", "window_s"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_logs",
            "description": "Fetch structured gateway logs filtered by request_id or error kind.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filter": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["filter"],
            },
        },
    },
]


@dataclass(frozen=True)
class AgentTurnSpec:
    """Single HTTP inference turn inside a trajectory."""

    turn_index: int
    role_tag: str  # "agent" | "noise" | "heavy_interference"
    route: str  # "/v1/chat/completions" | "/v1/images/generations"
    model: str
    payload: dict[str, Any]
    session_id: str | None = None
    stream: bool = True


@dataclass(frozen=True)
class AgentTrajectory:
    """Ordered sequence of turns representing one Agent run."""

    trajectory_id: str
    kind: str  # "agent" | "noise" | "heavy_interference"
    turns: tuple[AgentTurnSpec, ...] = field(default_factory=tuple)


def build_shared_system_prompt(approx_tokens: int = 1800) -> str:
    """Build a deterministic long system prompt (~1.8K–2K tokens) shared across Agents."""
    block = (
        "You are an autonomous site-reliability and inference-systems agent. "
        "Always inspect metrics before recommending configuration changes, cite exact "
        "percentiles, preserve strict JSON formatting when invoking tools, and stop "
        "immediately once the root cause and mitigation plan are verified. "
    )
    target_chars = max(512, approx_tokens * 4)
    repeats = (target_chars // len(block)) + 1
    lines = [f"[Policy-{idx:03d}] {block}" for idx in range(repeats)]
    return "\n".join(lines)[:target_chars]


def _make_tool_observation(rng: random.Random, turn_idx: int, approx_tokens: int = 220) -> str:
    word_count = max(32, int(approx_tokens * 0.75))
    body = " ".join(rng.choice(_DOMAIN_WORDS) for _ in range(word_count))
    return f"Tool observation turn {turn_idx}: {body}"


def build_w1_multi_turn(
    *,
    model: str = "cloud-chat",
    trajectories: int = 8,
    turns_per_trajectory: int = 4,
    system_approx_tokens: int = 1800,
    max_tokens: int = 24,
    seed: int = DEFAULT_SEED,
) -> list[AgentTrajectory]:
    """W1: Multi-turn growing Agent trajectories sharing a common system+tools prefix."""
    shared_system = build_shared_system_prompt(system_approx_tokens)
    result: list[AgentTrajectory] = []
    for idx in range(trajectories):
        rng = random.Random(seed + idx * 101)
        session_id = f"w1-agent-{idx:03d}"
        history: list[dict[str, Any]] = [{"role": "system", "content": shared_system}]
        turn_specs: list[AgentTurnSpec] = []
        for turn in range(turns_per_trajectory):
            if turn == 0:
                user_msg = (
                    f"Investigate tail-latency spike on cluster shard {idx}. "
                    "Summarize next diagnostic step in one short sentence."
                )
            else:
                obs = _make_tool_observation(rng, turn)
                history.append(
                    {
                        "role": "assistant",
                        "content": f"Checked step {turn - 1}; requesting telemetry batch {turn}.",
                    }
                )
                user_msg = f"{obs}\nProvide concise step-{turn} update."
            history.append({"role": "user", "content": user_msg})
            payload = {
                "model": model,
                "messages": list(history),
                "tools": _SAMPLE_TOOLS,
                "max_tokens": max_tokens,
                "temperature": 0,
                "stream": True,
            }
            turn_specs.append(
                AgentTurnSpec(
                    turn_index=turn,
                    role_tag="agent",
                    route="/v1/chat/completions",
                    model=model,
                    payload=payload,
                    session_id=session_id,
                    stream=True,
                )
            )
        result.append(
            AgentTrajectory(
                trajectory_id=session_id,
                kind="agent",
                turns=tuple(turn_specs),
            )
        )
    return result


def build_w2_kv_thrashing(
    *,
    model: str = "local-fast",
    agent_trajectories: int = 6,
    turns_per_trajectory: int = 4,
    noise_requests: int = 6,
    noise_approx_tokens: int = 2600,
    max_tokens: int = 20,
    seed: int = DEFAULT_SEED,
) -> list[AgentTrajectory]:
    """W2: Growing Agent trajectories interleaved with unique long-prompt KV evictors."""
    agents = build_w1_multi_turn(
        model=model,
        trajectories=agent_trajectories,
        turns_per_trajectory=turns_per_trajectory,
        system_approx_tokens=1500,
        max_tokens=max_tokens,
        seed=seed,
    )
    noise_list: list[AgentTrajectory] = []
    for idx in range(noise_requests):
        rng = random.Random(seed + 5000 + idx)
        word_count = max(128, int(noise_approx_tokens * 0.75))
        unique_text = " ".join(rng.choice(_DOMAIN_WORDS) for _ in range(word_count))
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": f"Unique KV-eviction stress payload #{idx}: {unique_text}\nReply OK.",
                }
            ],
            "max_tokens": 8,
            "temperature": 0,
            "stream": True,
        }
        noise_list.append(
            AgentTrajectory(
                trajectory_id=f"w2-noise-{idx:03d}",
                kind="noise",
                turns=(
                    AgentTurnSpec(
                        turn_index=0,
                        role_tag="noise",
                        route="/v1/chat/completions",
                        model=model,
                        payload=payload,
                        session_id=None,
                        stream=True,
                    ),
                ),
            )
        )
    # Interleave noise trajectories among Agent trajectories deterministically.
    combined: list[AgentTrajectory] = []
    max_len = max(len(agents), len(noise_list))
    for i in range(max_len):
        if i < len(agents):
            combined.append(agents[i])
        if i < len(noise_list):
            combined.append(noise_list[i])
    return combined


def build_w3_bulkhead_chaos(
    *,
    text_model: str = "cloud-chat",
    heavy_model: str = "cloud-reasoning",
    heavy_route: str = "/v1/chat/completions",
    agent_trajectories: int = 6,
    turns_per_trajectory: int = 3,
    heavy_requests: int = 4,
    max_tokens: int = 24,
    seed: int = DEFAULT_SEED,
) -> list[AgentTrajectory]:
    """W3: Text Agent trajectories sharing provider quota with heavy/specialized traffic."""
    agents = build_w1_multi_turn(
        model=text_model,
        trajectories=agent_trajectories,
        turns_per_trajectory=turns_per_trajectory,
        system_approx_tokens=1600,
        max_tokens=max_tokens,
        seed=seed,
    )
    heavy_list: list[AgentTrajectory] = []
    for idx in range(heavy_requests):
        if heavy_route == "/v1/images/generations":
            payload: dict[str, Any] = {
                "model": heavy_model,
                "prompt": f"Clean architectural diagram of distributed inference cluster #{idx}",
                "size": "512x512",
                "n": 1,
            }
            stream = False
        else:
            payload = {
                "model": heavy_model,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"Heavy reasoning interference task #{idx}: analyze 3 failure modes "
                            "of shared-quota inference gateways in detail."
                        ),
                    }
                ],
                "max_tokens": 96,
                "temperature": 0,
                "stream": True,
            }
            stream = True
        heavy_list.append(
            AgentTrajectory(
                trajectory_id=f"w3-heavy-{idx:03d}",
                kind="heavy_interference",
                turns=(
                    AgentTurnSpec(
                        turn_index=0,
                        role_tag="heavy_interference",
                        route=heavy_route,
                        model=heavy_model,
                        payload=payload,
                        session_id=f"w3-heavy-{idx:03d}",
                        stream=stream,
                    ),
                ),
            )
        )
    return heavy_list + agents


def build_w4_hybrid_cascade(
    *,
    fast_model: str = "local-fast",
    reasoning_model: str = "cloud-reasoning",
    trajectories: int = 6,
    max_tokens: int = 32,
    seed: int = DEFAULT_SEED,
) -> list[AgentTrajectory]:
    """W4: Multi-step Agent cascade routing simple steps to fast/local and planning to cloud."""
    shared_system = build_shared_system_prompt(1500)
    result: list[AgentTrajectory] = []
    for idx in range(trajectories):
        rng = random.Random(seed + 9000 + idx)
        session_id = f"w4-cascade-{idx:03d}"
        history: list[dict[str, Any]] = [{"role": "system", "content": shared_system}]
        step_plan = [
            (0, fast_model, "Extract the target service name and metric from the alert in 1 line."),
            (1, fast_model, _make_tool_observation(rng, 1) + "\nSummarize anomalies in 2 bullets."),
            (2, reasoning_model, _make_tool_observation(rng, 2) + "\nPropose root cause and safe rollback."),
            (3, fast_model, "Format the mitigation plan as a 3-item checklist."),
        ]
        turn_specs: list[AgentTurnSpec] = []
        for turn_idx, step_model, user_prompt in step_plan:
            if turn_idx > 0:
                history.append(
                    {"role": "assistant", "content": f"Completed step {turn_idx - 1} analysis."}
                )
            history.append({"role": "user", "content": user_prompt})
            turn_specs.append(
                AgentTurnSpec(
                    turn_index=turn_idx,
                    role_tag="agent",
                    route="/v1/chat/completions",
                    model=step_model,
                    payload={
                        "model": step_model,
                        "messages": list(history),
                        "tools": _SAMPLE_TOOLS,
                        "max_tokens": max_tokens,
                        "temperature": 0,
                        "stream": True,
                    },
                    session_id=session_id,
                    stream=True,
                )
            )
        result.append(
            AgentTrajectory(
                trajectory_id=session_id,
                kind="agent",
                turns=tuple(turn_specs),
            )
        )
    return result


AGENT_WORKLOADS = ("w1_multi_turn", "w2_kv_thrashing", "w3_bulkhead_chaos", "w4_hybrid_cascade")
