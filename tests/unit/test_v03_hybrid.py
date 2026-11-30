"""Unit tests for v0.3 hybrid topology, 3-level bulkhead admission, capability isolation, and SSE TTFT."""

from __future__ import annotations

import json

import pytest

from gateway.admission import AdmissionConfig, AdmissionController, AdmissionState
from gateway.config import ConfigError, config_from_mapping, load_config
from gateway.models import (
    CACHE_EVIDENCE_EXPLICIT,
    CACHE_EVIDENCE_NONE,
    HEALTH_MODE_PASSIVE,
    PROTOCOL_OPENAI_COMPAT,
    ROUTE_CHAT_COMPLETIONS,
    ROUTE_IMAGES_GENERATIONS,
    UpstreamProviderConfig,
    extract_usage_observation,
)
from gateway.proxy import _inspect_body, _prepare_upstream_body
from gateway.router import filter_eligible_ids
from gateway.server import create_app
from gateway.sse import first_content


def test_upstream_path_avoids_duplicate_v1_prefix():
    cloud = UpstreamProviderConfig(
        id="cloud-main",
        url="http://localhost:19000/v1",
        protocol=PROTOCOL_OPENAI_COMPAT,
    )
    assert cloud.upstream_path_for(ROUTE_CHAT_COMPLETIONS) == "/chat/completions"
    assert cloud.upstream_path_for(ROUTE_IMAGES_GENERATIONS) == "/images/generations"

    local = UpstreamProviderConfig(
        id="local-a",
        url="http://localhost:18090",
    )
    assert local.upstream_path_for(ROUTE_CHAT_COMPLETIONS) == "/v1/chat/completions"
    assert local.upstream_path_for("completion", "foo=1") == "/completion?foo=1"


def test_extract_usage_observation_normalizes_openai_cost_and_llamacpp():
    openai_payload = {
        "usage": {
            "prompt_tokens": 2048,
            "completion_tokens": 24,
            "cost": 0.0012,
            "prompt_tokens_details": {"cached_tokens": 1408},
        }
    }
    obs = extract_usage_observation(openai_payload)
    assert obs is not None
    assert obs.prompt_tokens == 2048
    assert obs.cached_tokens == 1408
    assert obs.fresh_prompt_tokens == 640
    assert obs.cost == pytest.approx(0.0012)
    assert obs.cache_evidence_mode == CACHE_EVIDENCE_EXPLICIT

    obs_none = extract_usage_observation(
        openai_payload, cache_evidence_mode=CACHE_EVIDENCE_NONE
    )
    assert obs_none is not None
    assert obs_none.cached_tokens is None
    assert obs_none.cache_evidence_mode == CACHE_EVIDENCE_NONE

    llama_payload = {"timings": {"cache_n": 512, "prompt_n": 128, "predicted_n": 16}}
    obs_llama = extract_usage_observation(llama_payload)
    assert obs_llama is not None
    assert obs_llama.prompt_tokens == 640
    assert obs_llama.cached_tokens == 512
    assert obs_llama.fresh_prompt_tokens == 128


def test_sse_first_content_captures_reasoning_and_tool_calls():
    assert (
        first_content({"choices": [{"delta": {"reasoning_content": "Step 1"}}]})
        == "Step 1"
    )
    assert (
        first_content({"choices": [{"delta": {"reasoning": "Thinking..."}}]})
        == "Thinking..."
    )
    assert (
        first_content(
            {
                "choices": [
                    {
                        "delta": {
                            "content": None,
                            "tool_calls": [{"index": 0, "id": "call_1"}],
                        }
                    }
                ]
            }
        )
        == "<tool_call>"
    )


def test_hybrid_example_config_bulkhead_isolation_and_rewrite():
    cfg = load_config("config.hybrid.example.toml")
    assert cfg.hybrid_topology is True
    assert cfg.provider_map["cloud-main"].health_mode == HEALTH_MODE_PASSIVE
    assert cfg.provider_limits["cloud-main"] == 20
    assert cfg.target_limits["cloud:qwen-image-2.1"] == 2
    assert cfg.target_limits["cloud:unlimited-ocr"] == 4
    assert cfg.target_map["cloud:qwen-image-2.1"].prefix_cache_enabled is False
    assert cfg.target_map["cloud:unlimited-ocr"].prefix_cache_enabled is False

    app = create_app(cfg)
    adm: AdmissionController = app.state.admission
    t1 = adm.try_acquire("cloud:qwen-image-2.1")
    t2 = adm.try_acquire("cloud:qwen-image-2.1")
    assert t1 is not None and t2 is not None
    assert adm.try_acquire("cloud:qwen-image-2.1") is None
    t_chat = adm.try_acquire("cloud:qwen3.8-chat")
    assert t_chat is not None
    assert adm.stats().active_by_provider["cloud-main"] == 3
    for ticket in (t1, t2, t_chat):
        adm.release(ticket, AdmissionState.FINISHED)
    assert adm.stats().active_total == 0

    backends = app.state.pool.backends
    healthy = {b.id for b in backends}
    down_local = healthy - {"local-a:fast", "local-b:fast"}
    eligible, used_fb = filter_eligible_ids(
        backends,
        down_local,
        route=ROUTE_CHAT_COMPLETIONS,
        logical_model="local-fast",
        required_capabilities=frozenset({"text"}),
        fallback_map=cfg.fallback_map,
        hybrid_topology=True,
    )
    assert eligible == {"cloud:deepseek-flash-2"} and used_fb is True

    img_eligible, _ = filter_eligible_ids(
        backends,
        healthy,
        route=ROUTE_IMAGES_GENERATIONS,
        logical_model="qwen-image-2.1",
        required_capabilities=frozenset({"image_generation"}),
        fallback_map=cfg.fallback_map,
        hybrid_topology=True,
    )
    assert img_eligible == {"cloud:qwen-image-2.1"}

    vis_eligible, _ = filter_eligible_ids(
        backends,
        healthy,
        route=ROUTE_CHAT_COMPLETIONS,
        logical_model="cloud-fast",
        required_capabilities=frozenset({"vision"}),
        fallback_map=cfg.fallback_map,
        hybrid_topology=True,
    )
    assert vis_eligible == set()

    cloud_fast = app.state.pool.get("cloud:deepseek-flash-2")
    raw_req = json.dumps(
        {"model": "cloud-fast", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
    ).encode("utf-8")
    meta = _inspect_body(ROUTE_CHAT_COMPLETIONS, raw_req)
    rewritten = json.loads(
        _prepare_upstream_body(
            ROUTE_CHAT_COMPLETIONS, raw_req, cloud_fast, stream=meta.stream
        )
    )
    assert rewritten["model"] == "deepseek-flash-2"
    assert rewritten["stream_options"] == {"include_usage": True}


def test_hybrid_config_rejects_target_limit_above_provider_limit():
    with pytest.raises(ConfigError, match="exceeds provider"):
        config_from_mapping(
            {
                "admission": {"max_in_flight": 20},
                "providers": [
                    {
                        "id": "cloud-main",
                        "url": "http://localhost:19000/v1",
                        "protocol": "openai_compat",
                        "max_in_flight": 10,
                    }
                ],
                "targets": [
                    {
                        "id": "cloud:chat",
                        "logical_model": "chat",
                        "provider_id": "cloud-main",
                        "max_in_flight": 12,
                    }
                ],
            }
        )


def test_admission_shared_provider_cap_and_local_isolation():
    controller = AdmissionController(
        AdmissionConfig(max_in_flight=6, max_queue_size=10, queue_timeout_ms=500),
        ["cloud:image", "cloud:chat", "local:fast"],
        provider_by_backend={
            "cloud:image": "cloud-main",
            "cloud:chat": "cloud-main",
            "local:fast": "local-a",
        },
        provider_limits={"cloud-main": 3, "local-a": 3},
        target_limits={"cloud:image": 1, "cloud:chat": 3, "local:fast": 3},
    )

    t_img = controller.try_acquire("cloud:image")
    t_chat1 = controller.try_acquire("cloud:chat")
    t_chat2 = controller.try_acquire("cloud:chat")
    assert t_img is not None and t_chat1 is not None and t_chat2 is not None
    assert controller.try_acquire("cloud:chat") is None
    t_local = controller.try_acquire("local:fast")
    assert t_local is not None
    assert controller.stats().active_by_provider == {"cloud-main": 3, "local-a": 1}
    for ticket in (t_img, t_chat1, t_chat2, t_local):
        controller.release(ticket, AdmissionState.FINISHED)
    assert controller.stats().active_total == 0
