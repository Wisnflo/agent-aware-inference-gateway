"""Unit tests for EWMA TTFT tracking and half-open circuit breaker."""

from __future__ import annotations

import pytest

from gateway.circuit import BackendCircuitTracker


def test_circuit_breaker_error_trip_half_open_and_recovery():
    now = [100.0]
    tracker = BackendCircuitTracker(
        error_threshold=2,
        open_cooldown_s=10.0,
        clock=lambda: now[0],
    )

    assert tracker.is_available("b1") is True
    tracker.record_error("b1")
    assert tracker.is_available("b1") is True  # below threshold
    tracker.record_error("b1")
    assert tracker.is_available("b1") is False  # tripped open
    assert tracker.snapshot()["b1"]["state"] == "open"
    assert tracker.snapshot()["b1"]["trips"] == 1

    # Still within cooldown
    now[0] += 5.0
    assert tracker.is_available("b1") is False

    # Past cooldown -> transitions to half_open and allows one probe
    now[0] += 6.0
    assert tracker.is_available("b1") is True
    assert tracker.acquire_probe_if_half_open("b1") is True
    assert tracker.is_available("b1") is False  # second concurrent probe blocked

    # Probe succeeds -> circuit closes
    tracker.record_success("b1")
    assert tracker.snapshot()["b1"]["state"] == "closed"
    assert tracker.is_available("b1") is True


def test_circuit_breaker_reopens_on_half_open_probe_failure():
    now = [10.0]
    tracker = BackendCircuitTracker(
        error_threshold=1,
        open_cooldown_s=5.0,
        clock=lambda: now[0],
    )
    tracker.record_error("b1")
    assert tracker.is_available("b1") is False
    now[0] += 6.0
    assert tracker.is_available("b1") is True
    tracker.acquire_probe_if_half_open("b1")
    tracker.record_error("b1")
    assert tracker.snapshot()["b1"]["state"] == "open"
    assert tracker.snapshot()["b1"]["trips"] == 2
    assert tracker.is_available("b1") is False


def test_ewma_ttft_smoothing_and_slow_node_trip():
    now = [1.0]
    tracker = BackendCircuitTracker(
        ewma_alpha=0.5,
        slow_ttft_ms=2000.0,
        slow_threshold=2,
        open_cooldown_s=10.0,
        clock=lambda: now[0],
    )
    tracker.record_ttft("slow", 3000.0)
    assert tracker.ewma_ttft_map()["slow"] == pytest.approx(3000.0)
    assert tracker.is_available("slow") is True  # 1st slow sample
    tracker.record_ttft("slow", 4000.0)
    assert tracker.ewma_ttft_map()["slow"] == pytest.approx(3500.0)
    assert tracker.is_available("slow") is False  # 2nd consecutive slow -> tripped

    # available_ids keeps healthy peer and isolates slow node
    assert tracker.available_ids({"slow", "fast"}) == {"fast"}
    # Safety valve: if ALL nodes are open, do not deadlock to empty set
    assert tracker.available_ids({"slow"}) == {"slow"}
