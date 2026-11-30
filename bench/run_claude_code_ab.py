"""Concurrent real Claude Code A/B evaluation runner (direct vs. gateway).

Launches 5 realistic, focused ``claude -p`` codebase-analysis tasks in parallel,
captures per-task completion status, wall-clock duration, and 429/error signals,
and (when ``--gateway-url`` is provided) snapshots Prometheus ``/metrics``
before and after to compute exact gateway deltas (429s, RPM pacing, TTFT, and
Anthropic prompt cache hit ratio).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

TASKS: tuple[tuple[str, str], ...] = (
    (
        "t1_admission",
        "阅读 src/gateway/admission.py，用 4 行以内总结三层舱壁准入和 60s RPM 整形的关键方法名。",
    ),
    (
        "t2_circuit",
        "阅读 src/gateway/circuit.py，用 4 行以内总结 EWMA TTFT 和半开熔断器的状态转换条件。",
    ),
    (
        "t3_router",
        "阅读 src/gateway/router.py，用 4 行以内总结 filter_eligible_ids 的过滤与降级顺序。",
    ),
    (
        "t4_sse",
        "阅读 src/gateway/sse.py 和 src/gateway/models.py 的 extract_usage_observation，用 4 行以内总结支持的 SSE 首包和缓存字段。",
    ),
    (
        "t5_server",
        "阅读 src/gateway/server.py，用 4 行以内列出网关暴露的全部 HTTP 路由和 /health 返回的顶级字段。",
    ),
)

_METRIC_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)$"
)


@dataclass
class TaskResult:
    task_id: str
    exit_code: int
    duration_s: float
    ok: bool
    saw_429: bool
    saw_api_error: bool
    output_chars: int
    stderr_preview: str


def _fetch_metrics(gateway_url: str) -> dict[str, float]:
    url = gateway_url.rstrip("/") + "/metrics"
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return {}
    parsed: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _METRIC_LINE_RE.match(line.strip())
        if not m:
            continue
        name, labels, val = m.group(1), m.group(2) or "", m.group(3)
        try:
            parsed[f"{name}{labels}"] = float(val)
        except ValueError:
            pass
    return parsed


def _sum_delta(before: dict[str, float], after: dict[str, float], prefix: str) -> float:
    total = 0.0
    for key, val in after.items():
        if key.startswith(prefix):
            total += max(0.0, val - before.get(key, 0.0))
    return total


def _delta_by_key(
    before: dict[str, float], after: dict[str, float], prefix: str
) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, val in sorted(after.items()):
        if key.startswith(prefix):
            diff = round(val - before.get(key, 0.0), 6)
            if diff > 0:
                out[key] = diff
    return out


async def _run_one(
    task_id: str, prompt: str, cwd: Path, outdir: Path, timeout_s: float
) -> TaskResult:
    started = time.perf_counter()
    proc = await asyncio.create_subprocess_exec(
        "claude",
        "-p",
        prompt,
        cwd=str(cwd),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        raw_out, raw_err = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        code = proc.returncode if proc.returncode is not None else -1
    except TimeoutError:
        proc.kill()
        raw_out, raw_err = await proc.communicate()
        code = -9

    duration_s = round(time.perf_counter() - started, 2)
    stdout_text = raw_out.decode("utf-8", errors="replace")
    stderr_text = raw_err.decode("utf-8", errors="replace")
    combined_lower = (stdout_text + "\n" + stderr_text).lower()

    (outdir / f"{task_id}.stdout.txt").write_text(stdout_text, encoding="utf-8")
    (outdir / f"{task_id}.stderr.txt").write_text(stderr_text, encoding="utf-8")

    err_lower = stderr_text.lower()
    out_stripped = stdout_text.strip()
    out_lower = out_stripped.lower()
    is_cli_api_err = out_lower.startswith("api error:")
    saw_429 = (
        ("429" in err_lower)
        or ("rate_limit" in err_lower)
        or (is_cli_api_err and ("429" in out_lower or "rate" in out_lower))
    )
    saw_api_error = is_cli_api_err or ("api error:" in err_lower)
    ok = (code == 0) and (not saw_api_error) and (len(out_stripped) > 0)
    return TaskResult(
        task_id=task_id,
        exit_code=code,
        duration_s=duration_s,
        ok=ok,
        saw_429=saw_429,
        saw_api_error=saw_api_error,
        output_chars=len(stdout_text.strip()),
        stderr_preview=stderr_text.strip()[:300],
    )


async def _run_suite(
    *,
    label: str,
    outdir: Path,
    gateway_url: str | None,
    timeout_s: float,
    cwd: Path,
) -> dict[str, Any]:
    outdir.mkdir(parents=True, exist_ok=True)
    before_metrics = _fetch_metrics(gateway_url) if gateway_url else {}
    wall_start = time.perf_counter()

    results = await asyncio.gather(
        *(_run_one(tid, prompt, cwd, outdir, timeout_s) for tid, prompt in TASKS)
    )

    wall_total_s = round(time.perf_counter() - wall_start, 2)
    after_metrics = _fetch_metrics(gateway_url) if gateway_url else {}

    durations = sorted(r.duration_s for r in results)
    ok_count = sum(1 for r in results if r.ok)
    summary: dict[str, Any] = {
        "label": label,
        "tasks_total": len(results),
        "tasks_completed_ok": ok_count,
        "completion_pct": round(100.0 * ok_count / len(results), 2),
        "tasks_saw_429": sum(1 for r in results if r.saw_429),
        "tasks_saw_api_error": sum(1 for r in results if r.saw_api_error),
        "wall_total_s": wall_total_s,
        "task_duration_s_p50": durations[len(durations) // 2],
        "task_duration_s_max": durations[-1],
        "tasks": [asdict(r) for r in results],
    }

    if gateway_url and after_metrics:
        cached = _sum_delta(before_metrics, after_metrics, "gateway_prompt_tokens_cached_total{")
        fresh = _sum_delta(before_metrics, after_metrics, "gateway_prompt_tokens_fresh_total{")
        total_prompt = _sum_delta(before_metrics, after_metrics, "gateway_prompt_tokens_total{")
        ttft_count = _sum_delta(before_metrics, after_metrics, "gateway_ttft_seconds_count{")
        ttft_sum = _sum_delta(before_metrics, after_metrics, "gateway_ttft_seconds_sum{")
        summary["gateway_metrics_delta"] = {
            "requests": _delta_by_key(before_metrics, after_metrics, "gateway_requests_total{"),
            "stream_terminations": _delta_by_key(
                before_metrics, after_metrics, "gateway_stream_terminations_total{"
            ),
            "execution_timeouts": _delta_by_key(
                before_metrics, after_metrics, "gateway_execution_timeouts_total{"
            ),
            "rpm_paced_total": _sum_delta(
                before_metrics, after_metrics, "gateway_admission_rpm_paced_total{"
            ),
            "upstream_429_total": _sum_delta(
                before_metrics, after_metrics, "gateway_upstream_rate_limited_total{"
            ),
            "model_fallbacks": _delta_by_key(
                before_metrics, after_metrics, "gateway_model_fallbacks_total{"
            ),
            "prompt_tokens_cached": cached,
            "prompt_tokens_fresh": fresh,
            "prompt_tokens_total": total_prompt,
            "effective_cached_token_ratio": (
                round(cached / total_prompt, 4) if total_prompt > 0 else None
            ),
            "ttft_count": ttft_count,
            "ttft_avg_ms": round(1000.0 * ttft_sum / ttft_count, 2) if ttft_count > 0 else None,
            "upstream_cost_total": round(
                _sum_delta(before_metrics, after_metrics, "gateway_upstream_cost_total{"), 6
            ),
        }

    (outdir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Concurrent real Claude Code A/B evaluator")
    parser.add_argument("--label", required=True, help="Run label (e.g. gateway or direct)")
    parser.add_argument("--outdir", required=True, help="Output directory for logs and summary.json")
    parser.add_argument(
        "--gateway-url",
        default=None,
        help="Gateway base URL for /metrics delta capture (omit for direct run)",
    )
    parser.add_argument("--timeout-s", type=float, default=300.0, help="Per-task timeout seconds")
    args = parser.parse_args()

    summary = asyncio.run(
        _run_suite(
            label=args.label,
            outdir=Path(args.outdir),
            gateway_url=args.gateway_url,
            timeout_s=args.timeout_s,
            cwd=Path.cwd(),
        )
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
