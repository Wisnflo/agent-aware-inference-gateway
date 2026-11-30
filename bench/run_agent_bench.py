"""Async runner and 5-metric aggregator for W1–W4 Agent gateway benchmarks.

Measures:
1. ``goodput_slo_pct`` (valid terminal SSE / HTTP 200 within TTFT & total SLO)
2. ``ttft_ms`` (p50 / p95 / p99, including reasoning_content and tool_calls)
3. ``effective_cached_token_ratio`` (sum(cached_tokens) / sum(prompt_tokens))
4. ``trajectory_duration_ms`` (p50 / p95 & full-trajectory completion rate)
5. ``cost_and_fallback_stats`` (observed usage.cost, 429/503/504, backend split)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import httpx

from bench.agent_workloads import (
    AGENT_WORKLOADS,
    AgentTrajectory,
    AgentTurnSpec,
    build_w1_multi_turn,
    build_w2_kv_thrashing,
    build_w3_bulkhead_chaos,
    build_w4_hybrid_cascade,
)
from gateway.models import extract_usage_observation
from gateway.sse import SSEEventDecoder, first_content


@dataclass
class TurnOutcome:
    trajectory_id: str
    trajectory_kind: str
    turn_index: int
    role_tag: str
    model: str
    route: str
    status_code: int | None
    completed: bool
    slo_met: bool
    ttft_ms: float | None
    total_ms: float
    queue_ms: float | None
    backend_id: str | None
    prompt_tokens: int | None
    cached_tokens: int | None
    cost: float | None
    error: str | None


@dataclass
class TrajectoryOutcome:
    trajectory_id: str
    kind: str
    turns_total: int
    turns_completed: int
    completed: bool
    duration_ms: float


def percentile(values: Sequence[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (p / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = min(len(ordered) - 1, low + 1)
    frac = rank - low
    return round(ordered[low] + (ordered[high] - ordered[low]) * frac, 2)


async def execute_turn(
    client: httpx.AsyncClient,
    trajectory: AgentTrajectory,
    turn: AgentTurnSpec,
    *,
    ttft_slo_ms: float,
    total_slo_ms: float,
) -> TurnOutcome:
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if turn.session_id:
        headers["X-Session-ID"] = turn.session_id
    if turn.role_tag == "agent":
        headers["X-Agent-Run-ID"] = trajectory.trajectory_id
        headers["X-Agent-Step"] = str(turn.turn_index + 1)

    started = time.perf_counter()
    ttft_ms: float | None = None
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    cost: float | None = None
    backend_id: str | None = None
    queue_ms: float | None = None
    status_code: int | None = None
    completed = False
    error: str | None = None

    try:
        if not turn.stream:
            resp = await client.post(turn.route, json=turn.payload, headers=headers)
            total_ms = round((time.perf_counter() - started) * 1000.0, 2)
            status_code = resp.status_code
            backend_id = resp.headers.get("x-gateway-backend")
            raw_q = resp.headers.get("x-gateway-queue-ms")
            if raw_q is not None:
                try:
                    queue_ms = float(raw_q)
                except ValueError:
                    queue_ms = None
            if status_code == 200:
                completed = True
                ttft_ms = total_ms
                try:
                    obs = extract_usage_observation(resp.json())
                    if obs is not None:
                        prompt_tokens = obs.prompt_tokens
                        cached_tokens = obs.cached_tokens
                        cost = obs.cost
                except ValueError:
                    pass
            else:
                error = f"http_{status_code}"
        else:
            decoder = SSEEventDecoder()
            terminal_seen = False
            async with client.stream(
                "POST", turn.route, json=turn.payload, headers=headers
            ) as resp:
                status_code = resp.status_code
                backend_id = resp.headers.get("x-gateway-backend")
                raw_q = resp.headers.get("x-gateway-queue-ms")
                if raw_q is not None:
                    try:
                        queue_ms = float(raw_q)
                    except ValueError:
                        queue_ms = None
                if status_code != 200:
                    await resp.aread()
                    error = f"http_{status_code}"
                else:
                    async for chunk in resp.aiter_raw():
                        for event in decoder.feed(chunk):
                            if event.data.strip() == "[DONE]":
                                terminal_seen = True
                                continue
                            obj = event.json()
                            if obj is None:
                                continue
                            if isinstance(obj, dict) and obj.get("stop") is True:
                                terminal_seen = True
                            if ttft_ms is None and first_content(obj) is not None:
                                ttft_ms = round(
                                    (time.perf_counter() - started) * 1000.0, 2
                                )
                            obs = extract_usage_observation(obj)
                            if obs is not None:
                                if obs.prompt_tokens is not None:
                                    prompt_tokens = obs.prompt_tokens
                                if obs.cached_tokens is not None:
                                    cached_tokens = obs.cached_tokens
                                if obs.cost is not None:
                                    cost = obs.cost
                    for event in decoder.flush():
                        if event.data.strip() == "[DONE]":
                            terminal_seen = True
                            continue
                        obj = event.json()
                        if obj is None:
                            continue
                        if isinstance(obj, dict) and obj.get("stop") is True:
                            terminal_seen = True
                        if ttft_ms is None and first_content(obj) is not None:
                            ttft_ms = round((time.perf_counter() - started) * 1000.0, 2)
                        obs = extract_usage_observation(obj)
                        if obs is not None:
                            if obs.prompt_tokens is not None:
                                prompt_tokens = obs.prompt_tokens
                            if obs.cached_tokens is not None:
                                cached_tokens = obs.cached_tokens
                            if obs.cost is not None:
                                cost = obs.cost
                    completed = terminal_seen
                    if not completed:
                        error = "incomplete_sse"
            total_ms = round((time.perf_counter() - started) * 1000.0, 2)
    except httpx.HTTPError as exc:
        total_ms = round((time.perf_counter() - started) * 1000.0, 2)
        error = f"transport_error:{type(exc).__name__}"

    slo_met = (
        completed
        and total_ms <= total_slo_ms
        and (ttft_ms is None or ttft_ms <= ttft_slo_ms)
    )
    return TurnOutcome(
        trajectory_id=trajectory.trajectory_id,
        trajectory_kind=trajectory.kind,
        turn_index=turn.turn_index,
        role_tag=turn.role_tag,
        model=turn.model,
        route=turn.route,
        status_code=status_code,
        completed=completed,
        slo_met=slo_met,
        ttft_ms=ttft_ms,
        total_ms=total_ms,
        queue_ms=queue_ms,
        backend_id=backend_id,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        cost=cost,
        error=error,
    )


async def run_trajectories(
    client: httpx.AsyncClient,
    trajectories: Sequence[AgentTrajectory],
    *,
    concurrency: int = 4,
    ttft_slo_ms: float = 3000.0,
    total_slo_ms: float = 15000.0,
) -> tuple[list[TurnOutcome], list[TrajectoryOutcome]]:
    sem = asyncio.Semaphore(max(1, concurrency))
    all_turns: list[TurnOutcome] = []
    all_trajs: list[TrajectoryOutcome] = []

    async def _run_one(traj: AgentTrajectory) -> None:
        async with sem:
            started = time.perf_counter()
            turns_completed = 0
            traj_ok = True
            for turn in traj.turns:
                outcome = await execute_turn(
                    client,
                    traj,
                    turn,
                    ttft_slo_ms=ttft_slo_ms,
                    total_slo_ms=total_slo_ms,
                )
                all_turns.append(outcome)
                if outcome.completed:
                    turns_completed += 1
                else:
                    traj_ok = False
                    break
            duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
            all_trajs.append(
                TrajectoryOutcome(
                    trajectory_id=traj.trajectory_id,
                    kind=traj.kind,
                    turns_total=len(traj.turns),
                    turns_completed=turns_completed,
                    completed=traj_ok and turns_completed == len(traj.turns),
                    duration_ms=duration_ms,
                )
            )

    await asyncio.gather(*(_run_one(traj) for traj in trajectories))
    return all_turns, all_trajs


def summarize_benchmark(
    turns: Sequence[TurnOutcome],
    trajectories: Sequence[TrajectoryOutcome],
    *,
    role_filter: str | None = None,
) -> dict[str, Any]:
    filtered_turns = [
        t for t in turns if role_filter is None or t.role_tag == role_filter
    ]
    filtered_trajs = [
        tr for tr in trajectories if role_filter is None or tr.kind == role_filter
    ]
    offered = len(filtered_turns)
    completed = sum(1 for t in filtered_turns if t.completed)
    slo_met = sum(1 for t in filtered_turns if t.slo_met)
    ttfts = [t.ttft_ms for t in filtered_turns if t.completed and t.ttft_ms is not None]
    totals = [t.total_ms for t in filtered_turns if t.completed]
    queues = [t.queue_ms for t in filtered_turns if t.queue_ms is not None]

    prompt_sum = sum(t.prompt_tokens for t in filtered_turns if t.prompt_tokens is not None)
    cached_sum = sum(t.cached_tokens for t in filtered_turns if t.cached_tokens is not None)
    has_cache_telemetry = any(t.cached_tokens is not None for t in filtered_turns)
    cached_ratio = (
        round(cached_sum / prompt_sum, 4)
        if (has_cache_telemetry and prompt_sum > 0)
        else None
    )

    cost_values = [t.cost for t in filtered_turns if t.cost is not None]
    total_cost = round(sum(cost_values), 6) if cost_values else None

    status_counts: dict[str, int] = {}
    backend_counts: dict[str, int] = {}
    for t in filtered_turns:
        s_key = str(t.status_code) if t.status_code is not None else "transport_error"
        status_counts[s_key] = status_counts.get(s_key, 0) + 1
        b_key = t.backend_id or "none"
        backend_counts[b_key] = backend_counts.get(b_key, 0) + 1

    completed_trajs = [tr for tr in filtered_trajs if tr.completed]
    traj_durations = [tr.duration_ms for tr in completed_trajs]

    return {
        "offered_turns": offered,
        "completed_turns": completed,
        "slo_met_turns": slo_met,
        "goodput_slo_pct": round((slo_met / offered) * 100.0, 2) if offered else 0.0,
        "ttft_ms_p50": percentile(ttfts, 50),
        "ttft_ms_p95": percentile(ttfts, 95),
        "ttft_ms_p99": percentile(ttfts, 99),
        "total_ms_p50": percentile(totals, 50),
        "total_ms_p95": percentile(totals, 95),
        "queue_ms_p50": percentile(queues, 50),
        "queue_ms_p95": percentile(queues, 95),
        "prompt_tokens_total": prompt_sum,
        "cached_tokens_total": cached_sum if has_cache_telemetry else None,
        "effective_cached_token_ratio": cached_ratio,
        "trajectories_total": len(filtered_trajs),
        "trajectories_completed": len(completed_trajs),
        "trajectory_completion_pct": (
            round((len(completed_trajs) / len(filtered_trajs)) * 100.0, 2)
            if filtered_trajs
            else 0.0
        ),
        "trajectory_duration_ms_p50": percentile(traj_durations, 50),
        "trajectory_duration_ms_p95": percentile(traj_durations, 95),
        "observed_cost_total": total_cost,
        "http_429_count": status_counts.get("429", 0),
        "status_counts": status_counts,
        "backend_counts": backend_counts,
    }


def _build_selected_workload(args: argparse.Namespace) -> list[AgentTrajectory]:
    if args.workload == "w1_multi_turn":
        return build_w1_multi_turn(
            model=args.model,
            trajectories=args.trajectories,
            turns_per_trajectory=args.turns,
            max_tokens=args.max_tokens,
        )
    if args.workload == "w2_kv_thrashing":
        return build_w2_kv_thrashing(
            model=args.model,
            agent_trajectories=args.trajectories,
            turns_per_trajectory=args.turns,
            noise_requests=args.noise_requests,
            max_tokens=args.max_tokens,
        )
    if args.workload == "w3_bulkhead_chaos":
        return build_w3_bulkhead_chaos(
            text_model=args.model,
            heavy_model=args.heavy_model,
            heavy_route=args.heavy_route,
            agent_trajectories=args.trajectories,
            turns_per_trajectory=args.turns,
            heavy_requests=args.noise_requests,
            max_tokens=args.max_tokens,
        )
    if args.workload == "w4_hybrid_cascade":
        return build_w4_hybrid_cascade(
            fast_model=args.model,
            reasoning_model=args.heavy_model,
            trajectories=args.trajectories,
            max_tokens=args.max_tokens,
        )
    raise ValueError(f"unknown workload: {args.workload!r}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run W1–W4 realistic multi-turn Agent benchmarks against the gateway."
    )
    parser.add_argument("--gateway-url", default="http://localhost:18080")
    parser.add_argument("--workload", choices=list(AGENT_WORKLOADS), required=True)
    parser.add_argument("--model", default="cloud-chat")
    parser.add_argument(
        "--heavy-model",
        default="cloud-reasoning",
        help="Secondary/heavy model for W3 (interference) or W4 (cloud reasoning tier).",
    )
    parser.add_argument(
        "--heavy-route",
        default="/v1/chat/completions",
        choices=["/v1/chat/completions", "/v1/images/generations"],
    )
    parser.add_argument("--trajectories", type=int, default=6)
    parser.add_argument("--turns", type=int, default=4)
    parser.add_argument("--noise-requests", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--ttft-slo-ms", type=float, default=3000.0)
    parser.add_argument("--total-slo-ms", type=float, default=15000.0)
    parser.add_argument("--timeout-s", type=float, default=90.0)
    parser.add_argument("--outdir", type=Path, default=None)
    args = parser.parse_args(argv)

    trajectories = _build_selected_workload(args)

    async def _run():
        async with httpx.AsyncClient(
            base_url=args.gateway_url.rstrip("/"),
            timeout=httpx.Timeout(args.timeout_s),
        ) as client:
            return await run_trajectories(
                client,
                trajectories,
                concurrency=args.concurrency,
                ttft_slo_ms=args.ttft_slo_ms,
                total_slo_ms=args.total_slo_ms,
            )

    turns, traj_outcomes = asyncio.run(_run())
    summary = {
        "workload": args.workload,
        "gateway_url": args.gateway_url,
        "concurrency": args.concurrency,
        "ttft_slo_ms": args.ttft_slo_ms,
        "total_slo_ms": args.total_slo_ms,
        "overall": summarize_benchmark(turns, traj_outcomes),
        "agent_only": summarize_benchmark(turns, traj_outcomes, role_filter="agent"),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.outdir is not None:
        args.outdir.mkdir(parents=True, exist_ok=True)
        (args.outdir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (args.outdir / "raw.json").write_text(
            json.dumps(
                {
                    "turns": [asdict(t) for t in turns],
                    "trajectories": [asdict(tr) for tr in traj_outcomes],
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
