"""Unit tests for v0.4 provider RPM pacing, 429 cooldown feedback, and Agent step priority."""

from __future__ import annotations

import asyncio

import pytest

from gateway.admission import AdmissionConfig, AdmissionController, AdmissionState


async def test_agent_step_priority_drains_higher_step_first_with_fifo_tiebreak():
    controller = AdmissionController(
        AdmissionConfig(max_in_flight=1, max_queue_size=10, queue_timeout_ms=2000),
        ["cloud:chat"],
    )
    blocker = controller.try_acquire("cloud:chat")
    assert blocker is not None

    order: list[str] = []

    async def waiter(label: str, priority: int) -> None:
        ticket = await controller.acquire("cloud:chat", priority=priority)
        order.append(label)
        controller.release(ticket, AdmissionState.FINISHED)

    # Queue turn-0 first, then turn-3, then another turn-3, then turn-1.
    t_step0 = asyncio.create_task(waiter("step0", 0))
    await asyncio.sleep(0)
    t_step3_a = asyncio.create_task(waiter("step3_a", 3))
    await asyncio.sleep(0)
    t_step3_b = asyncio.create_task(waiter("step3_b", 3))
    await asyncio.sleep(0)
    t_step1 = asyncio.create_task(waiter("step1", 1))
    await asyncio.sleep(0)

    controller.release(blocker, AdmissionState.FINISHED)
    await asyncio.gather(t_step0, t_step3_a, t_step3_b, t_step1)

    assert order == ["step3_a", "step3_b", "step1", "step0"]


async def test_provider_rpm_pacer_queues_and_wakes_on_window_rollover():
    # Use a tiny 0.08s RPM window so the real asyncio timer fires quickly.
    controller = AdmissionController(
        AdmissionConfig(max_in_flight=10, max_queue_size=10, queue_timeout_ms=1000),
        ["cloud:chat", "cloud:reasoner"],
        provider_by_backend={
            "cloud:chat": "cloud-main",
            "cloud:reasoner": "cloud-main",
        },
        provider_limits={"cloud-main": 10},
        provider_rpm_limits={"cloud-main": 2},
        rpm_window_s=0.08,
    )

    t1 = controller.try_acquire("cloud:chat")
    t2 = controller.try_acquire("cloud:reasoner")
    assert t1 is not None and t2 is not None
    controller.release(t1, AdmissionState.FINISHED)
    controller.release(t2, AdmissionState.FINISHED)

    # Concurrency is 0, yet the 3rd request within the window must be paced.
    assert controller.is_provider_rate_limited("cloud:chat") is True
    assert controller.try_acquire("cloud:chat") is None

    # acquire() should queue and automatically wake up once the 0.08s window rolls over.
    t3 = await controller.acquire("cloud:chat", priority=2)
    assert t3.state is AdmissionState.ADMITTED
    assert (t3.queue_wait_s or 0.0) >= 0.05
    controller.release(t3, AdmissionState.FINISHED)


async def test_upstream_429_retry_after_triggers_cooldown_then_recovers():
    controller = AdmissionController(
        AdmissionConfig(max_in_flight=4, max_queue_size=4, queue_timeout_ms=1000),
        ["cloud:chat"],
        provider_by_backend={"cloud:chat": "cloud-main"},
        provider_limits={"cloud-main": 4},
    )

    controller.record_provider_rate_limit(
        "cloud-main", remaining_requests=0, retry_after_s=0.06
    )
    assert controller.is_provider_rate_limited("cloud:chat") is True
    assert controller.try_acquire("cloud:chat") is None

    ticket = await controller.acquire("cloud:chat")
    assert ticket.state is AdmissionState.ADMITTED
    assert (ticket.queue_wait_s or 0.0) >= 0.04
    controller.release(ticket, AdmissionState.FINISHED)


def test_rpm_overflow_fallback_prefers_unsaturated_target_and_preserves_capabilities():
    from gateway.backends import Backend
    from gateway.models import ROUTE_CHAT_COMPLETIONS
    from gateway.router import filter_eligible_ids

    cloud_chat = Backend(
        id="cloud:chat",
        base_url="http://localhost:19000/v1",
        provider_id="cloud-main",
        logical_model="cloud-chat",
        capabilities=frozenset({"text", "tools"}),
    )
    local_fast = Backend(
        id="local:fast",
        base_url="http://localhost:18090",
        provider_id="local-a",
        logical_model="local-fast",
        capabilities=frozenset({"text", "tools"}),
    )
    cloud_ocr = Backend(
        id="cloud:ocr",
        base_url="http://localhost:19000/v1",
        provider_id="cloud-main",
        logical_model="unlimited-ocr",
        capabilities=frozenset({"vision", "ocr"}),
    )
    backends = (cloud_chat, local_fast, cloud_ocr)
    fallbacks = {"cloud-chat": ("local-fast",), "unlimited-ocr": ("local-fast",)}
    healthy = {"cloud:chat", "local:fast", "cloud:ocr"}

    # When cloud:chat is RPM-saturated and local:fast is healthy, overflow immediately.
    eligible, used_fb = filter_eligible_ids(
        backends,
        healthy,
        route=ROUTE_CHAT_COMPLETIONS,
        logical_model="cloud-chat",
        required_capabilities=frozenset({"text"}),
        fallback_map=fallbacks,
        hybrid_topology=True,
        saturated_ids={"cloud:chat"},
    )
    assert eligible == {"local:fast"} and used_fb is True

    # When local:fast is offline, gracefully keep cloud:chat so the RPM pacer queues it.
    eligible_q, used_fb_q = filter_eligible_ids(
        backends,
        {"cloud:chat"},
        route=ROUTE_CHAT_COMPLETIONS,
        logical_model="cloud-chat",
        required_capabilities=frozenset({"text"}),
        fallback_map=fallbacks,
        hybrid_topology=True,
        saturated_ids={"cloud:chat"},
    )
    assert eligible_q == {"cloud:chat"} and used_fb_q is False

    # Vision request on saturated OCR must NEVER overflow to text-only local:fast.
    eligible_vis, used_fb_vis = filter_eligible_ids(
        backends,
        healthy,
        route=ROUTE_CHAT_COMPLETIONS,
        logical_model="unlimited-ocr",
        required_capabilities=frozenset({"vision"}),
        fallback_map=fallbacks,
        hybrid_topology=True,
        saturated_ids={"cloud:ocr"},
    )
    assert eligible_vis == {"cloud:ocr"} and used_fb_vis is False
