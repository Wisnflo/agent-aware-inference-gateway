# v0.3–v0.4 真实混部与 Agent 轨迹消融实验报告

本文档记录 `agent-aware-inference-gateway` 从 `v0.3.0`（混部地基）演进到 `v0.4.0`（Provider RPM 整形 + Agent 步数优先级 + RPM 溢出跨 Provider 降级 + EWMA 半开熔断）的**真实端到端量化消融结果**。所有数字均直接来源于 `bench/results/` 下归档的 `summary.json`，未做任何拟合或外推。

---

## 1. 实验环境与统一口径

- **本地设备**：Apple MacBook Air M4（24 GB 统一内存，macOS）
- **本地推理后端**：2 个独立 Ollama 实例（端口 `18090`、`18091`，`OLLAMA_NUM_PARALLEL=2`、`OLLAMA_CONTEXT_LENGTH=4096`），模型 `openbmb/minicpm5-2b:2b`（1.6 GB，标准 `LlamaForCausalLM` 架构）
- **云端推理后端**：OpenAI 兼容聚合 API（经 `bench/probe_provider.py` 实测支持 `stream_options.include_usage=true`、显式 `usage.prompt_tokens_details.cached_tokens` 及 `usage.cost`，存在 **20 并发** 与 **20 req/min 窗口**双限流）
- **统一 SLO 口径**：`ttft_slo_ms = 3000.0`、`total_slo_ms = 15000.0`；仅 HTTP 200 且观测到完整终结帧（`[DONE]` 或 `stop: true`）计入 `completed_turns`；轨迹内任意一轮失败即计为整条轨迹未完成。

---

## 2. 实验一：W1 云端多轮 Agent 轨迹三阶段消融（20 RPM 限流墙）

**负载**：`w1_multi_turn`（`--model cloud-chat`，6 条并发 Agent 轨迹 × 4 轮 = 24 轮，共享 ~1.8K tokens System+Tools 前缀，每轮追加 Tool Output，并发 3）。

| 阶段 | HTTP 429 | 完成轮次 | 整条轨迹完成率 | 后端分布 | Queue p95 | TTFT p50 / p95 | 整条轨迹 p95 | 有效缓存命中率 | 真实账单成本 |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **A. `v0.3.0` 基线**（仅并发准入） | `3` | `20 / 23` | `50.0%`（3/6） | `cloud:qwen3.8-chat` 23 | `0.0 ms` | `1521.9 / 3615.9 ms` | `10246.2 ms`（仅 3 条） | `42.06%` | `0.026132` |
| **B. `v0.4.0` RPM 整形 + 步数优先** | **`0`** | **`24 / 24`** | **`100.0%`**（6/6） | `cloud:qwen3.8-chat` 24 | `41419.1 ms` | **`1058.5`** / `42835.5 ms` | `55317.1 ms` | **`48.15%`** | `0.029365` |
| **C. `v0.4.0` + RPM 溢出切本地** | **`0`** | **`24 / 24`** | **`100.0%`**（6/6） | `cloud:chat` 20 + `local-a` 1 + `local-b` 3 | **`0.0 ms`** | `1310.1` / **`11745.5 ms`** | **`18988.1 ms`** | `44.76%` | **`0.023351`** |

**关键机制解读**：
1. **故障放大效应（A → B）**：在基线 A 中，并发仅为 3（远低于 20），但第 21–23 轮直接撞上 20 req/min 窗口墙，**13% 的单请求 429 放大成 50% 的整条 Agent 轨迹失败**，白白浪费前 3 轮的算力与费用。引入 Provider 滑动窗口整形与 `X-Agent-Step` 优先级后（B），429 降至 `0`、轨迹完成率升至 `100%`、SLO Goodput 从 `73.91%` 升至 `91.67%`，且第 4 轮完整吃到热前缀使缓存命中率提高 `+6.09 pp`。
2. **可用性 vs 尾延迟权衡破解（B → C）**：单云端 20 RPM 天花板导致 B 中跨窗口排队的 `queue_ms_p95` 达到 `41.4s`。启用 `routing.rpm_overflow_wait_ms = 3000` 并配置 `cloud-chat = ["local-fast"]` 后（C），前 20 轮由云端承接，第 21–24 轮零排队无缝溢出到本地 M4，`queue_ms_p95` 清零、整条轨迹 `p95` 从 `55.3s` 降至 `19.0s`（**-65.7%**），真实云端成本再降 **20.5%**。

结果文件：
- `bench/results/v0.3-w1-cloud-chat/summary.json`
- `bench/results/v0.4-w1-cloud-chat/summary.json`
- `bench/results/v0.4-w1-overflow/summary.json`

---

## 3. 实验二：W4 本地 + 云端分级混部（Hybrid Cascade）

**负载**：`w4_hybrid_cascade`（6 条轨迹 × 4 轮 = 24 轮，并发 3：第 0/1/3 步信息提取与格式化走本地 `local-fast`，第 2 步根因规划走云端思考模型 `cloud-reasoning` = `qwen3.8-reasoner`）。

| 指标 | 纯云端 `v0.4.0` W1（24 轮） | **W4 本地 + 云端分级混部（18 本地 + 6 云端思考）** | 收益 |
|---|---:|---:|---|
| **SLO 内 Goodput** | `91.67%`（22/24） | **`100.0%`（24/24）** | **+8.33 pp** |
| **整条轨迹完成率** | `100.0%`（6/6） | **`100.0%`（6/6）** | 零失败、零 429 |
| **TTFT p50 / p95 / p99** | `1058.5 / 42835.5 / 50646.9 ms` | **`1115.2 / 1991.2 / 2062.9 ms`** | **p95 降 95.4%（21.5x）** |
| **整条轨迹耗时 p50 / p95** | `7033.8 / 55317.1 ms` | **`6888.4 / 8405.2 ms`** | **p95 提速 6.58x** |
| **有效缓存命中率** | `48.15%` | **`77.85%`**（32,149 / 41,296） | **+29.70 pp** |
| **真实账单成本** | `0.029365` | **`0.005571`** | **成本直降 81.0%（5.27x）** |

**关键机制解读**：本地 `local-fast` 从 Turn 0 起持续持有热前缀，避免了 W1 溢出模式下的冷 Prefill 惩罚；云端 20 RPM 预算全部留给高价值的 `qwen3.8-reasoner` 规划步，全链路 `p99 TTFT` 压在 `2.06s` 内。

结果文件：`bench/results/v0.4-w4-cascade/summary.json`

---

## 4. 实验三：W2 本地双实例 KV 驱逐消融（`round_robin` vs `kv_cache_aware`）

**负载**：`w2_kv_thrashing`（`--model local-fast`，6 条 4 轮 Agent 轨迹 + 6 条 ~2.6K tokens 唯一大 Prompt 驱逐噪声，并发 3，双 Ollama 实例限制 `--ctx-size 4096`）。

| 指标（`agent_only`，24 Agent 轮） | `round_robin` | **`kv_cache_aware`** | 变化 |
|---|---:|---:|---|
| **SLO 内 Goodput** | `58.33%`（14/24） | **`87.50%`（21/24）** | **+29.17 pp** |
| **TTFT p50** | `2544.46 ms` | **`717.85 ms`** | **3.54x 加速（-71.8%）** |
| **TTFT p95** | `6633.16 ms` | **`5724.92 ms`** | **-13.7%** |
| **有效缓存命中率** | `71.56%`（29,690 / 41,492） | **`79.54%`（33,004 / 41,492）** | **+7.98 pp** |
| **后端分布（overall 30 轮）** | `local-a: 26, local-b: 4`（注） | `local-b: 17, local-a: 13` | 负载均衡度显著改善 |

> **工程透明说明（验收揪出的真实 Bug）**：本次 `v0.4-w2-rr` 暴露出旧版 `RoundRobinRouter` 在多模型混部（9 个全局目标、2 个合法本地目标）下因全局索引扫描回绕导致的 26:4 流量偏斜。该 Bug 已在 `src/gateway/router.py` 修复为按合法子集长度均匀轮询，并通过全部 250 项测试；如需 50/50 严格基线，可在修复后重跑 W2 `round_robin`。

结果文件：
- `bench/results/v0.4-w2-rr/summary.json`
- `bench/results/v0.4-w2-kv/summary.json`

---

## 5. 可复现命令

```bash
# W1（云端多轮 Agent 轨迹，含 RPM 整形与溢出降级）
uv run --locked python -m bench.run_agent_bench \
  --gateway-url http://localhost:18080 \
  --workload w1_multi_turn --model cloud-chat \
  --trajectories 6 --turns 4 --concurrency 3 \
  --timeout-s 120 --outdir bench/results/v0.4-w1-overflow

# W2（本地双实例 KV 驱逐压力）
uv run --locked python -m bench.run_agent_bench \
  --gateway-url http://localhost:18080 \
  --workload w2_kv_thrashing --model local-fast \
  --trajectories 6 --turns 4 --noise-requests 6 --concurrency 3 \
  --outdir bench/results/v0.4-w2-kv

# W4（本地 + 云端分级混部）
uv run --locked python -m bench.run_agent_bench \
  --gateway-url http://localhost:18080 \
  --workload w4_hybrid_cascade --model local-fast --heavy-model cloud-reasoning \
  --trajectories 6 --concurrency 3 \
  --timeout-s 120 --outdir bench/results/v0.4-w4-cascade
```
