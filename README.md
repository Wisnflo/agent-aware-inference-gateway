# Agent-Aware Inference Gateway

面向**本地 `llama.cpp`/Ollama + 云端 OpenAI / Anthropic 兼容 API 混部**的 Python asyncio 推理网关，提供两级 Provider/Target 拓扑与三层舱壁隔离、Provider 滑动窗口 RPM 整形、Agent 步数优先级队列、EWMA TTFT 半开熔断、前缀/KV 缓存感知路由，以及开箱即用的 Prometheus + Grafana 观测栈。

## 解决什么问题

多轮 Agent 推理存在三类典型痛点：① 轮询打散长 System+Tools 前缀导致重复 Prefill；② 云端聚合 API 的并发/RPM 限流会把 13% 的单请求 429 放大成 50% 的整条 Agent 轨迹失败，而重型生图/OCR 流量又会挤占文本 Agent 配额；③ 慢节点在 `/health` 仍返回 200 时持续拖垮尾延迟。

网关通过 `X-Session-ID`、`X-Agent-Step` / `X-Agent-Priority` 以及 Anthropic 多轮对话深度显式感知会话和轨迹进度，结合三层舱壁准入、60s 滑动窗口 RPM 整形、RPM 溢出跨 Provider 降级与 EWMA 半开熔断来保障整条 Agent 轨迹的 SLO Goodput 与真实账单成本。路由基础设计参考 [vLLM Router](https://github.com/vllm-project/production-stack/tree/main/src/vllm_router)，前缀路由细节见[前缀路由](docs/prefix-routing.md)。

## 架构

![请求、控制与观测路径](docs/assets/architecture-overview.png)

展示图对应的结构保留在可编辑的 [Mermaid 文件](docs/assets/architecture.mmd)和 [SVG 图](docs/assets/architecture.svg)中。[架构说明](docs/architecture.md)列出模块职责、重试边界和资源所有权。

- **混部拓扑与能力隔离**：分离物理上游 `UpstreamProvider`（共享并发/RPM 配额、Bearer 环境变量鉴权、`active_http` / `passive_only` 健康模式）与逻辑模型 `ModelTarget`（路由/能力强隔离、模型名重写、跨模型降级链），100% 向后兼容旧版 `[[backends]]` 配置。
- **路由与缓存感知**：支持 `round_robin`、`session_affinity`、`prefix_affinity`、`kv_cache_aware`。前缀策略默认对文本分块做 SHA-256 trie（配置 `tokenizer_url` 后改用 token id），`kv_cache_aware` 同时识别 `llama.cpp timings.cache_n` 与 OpenAI 兼容 `usage.prompt_tokens_details.cached_tokens` 作为已验证缓存证据；非文本/视觉/生图目标自动旁路前缀树。
- **三层舱壁、RPM 整形与步数优先**：`Global -> Provider -> Target` 单事件循环原子准入 + 60s 滑动窗口 Provider RPM 整形 + 上游 429 / `remaining_requests=0` 冷却反馈 + `X-Agent-Step` 高步数优先队列；当云端预计排队超过 `routing.rpm_overflow_wait_ms` 时自动溢出到同能力未饱和本地目标。
- **EWMA 熔断与生命周期**：内置 `BackendCircuitTracker`（EWMA TTFT + 半开单探针熔断），固定请求/执行期限，仅连接建立前失败可重试，SSE 发头后永不切换后端；支持 loopback admin API 运行时增删/排水（drain）后端。
- **转发与观测**：支持 `/completion`、OpenAI 兼容 `/v1/chat/completions`、`/v1/completions`、`/v1/embeddings`、`/v1/images/generations`、`/v1/models` 以及原生 **Anthropic `/v1/messages`**（可直接通过 CC Switch 接管日常 Claude Code，见 [Claude Code 接入指南](docs/claude-code-ccswitch.md)）；`sse.py` 完整捕获 `content`、`reasoning_content`、`reasoning`、`tool_calls` 与 Anthropic `thinking_delta`/`text_delta`/`tool_use` 首包 TTFT，以及 `usage.cost` 与 `cache_read_input_tokens`；内置 `/health`（含 `active_by_provider` 与 `circuit` 快照）、Prometheus `/metrics` 与 Docker Compose + Grafana 观测栈。

默认单进程部署，完整边界见[限制](docs/limitations.md)。

## 安装与最简演示

需要 Python ≥3.11、[uv](https://docs.astral.sh/uv/)，以及已有的 `llama-server` 和 GGUF 模型。构建、下载与校验步骤见[运行手册](docs/runbook.md)。无需付费 API；模型和推理引擎不随仓库分发。

从仓库根目录运行：

```bash
uv sync --locked
export LLAMA_SERVER="/path/to/llama.cpp/build/bin/llama-server"
export GATEWAY_MODEL="/path/to/qwen2.5-0.5b-instruct-q4_0.gguf"

uv run --locked python -m bench.demo --outdir bench/results/demo
```

演示启动两个 CPU 后端和网关，连续发送同一会话请求，打印后端与 `cache_n`，然后停止演示自身启动的首选后端，等待健康摘除后验证请求迁移。输出包括 `summary.json`、运行配置和日志；结束时清理自身子进程。默认占用 `18080`、`18090`、`18091`，已有服务占用时退出。可用 `--gateway-port`、`--port-a`、`--port-b` 改端口。

演示展示机制和单次结果；缓存命中与故障迁移的观察不能代替完整性能矩阵。

## 手动运行

```bash
cp config.example.toml config.toml
export LLAMA_ARG_DEVICE=none
export LLAMA_ARG_N_GPU_LAYERS=0
./scripts/start_backends.sh
uv run --locked python -m gateway --config config.toml
```

在另一个终端请求网关：

```bash
curl --fail-with-body -N http://127.0.0.1:18080/completion \
  -H 'Content-Type: application/json' \
  -H 'X-Session-ID: demo-session' \
  -d '{"prompt":"Say hello in one sentence.","n_predict":8,"stream":true,"cache_prompt":true}'

curl --fail-with-body http://127.0.0.1:18080/health
curl --fail-with-body http://127.0.0.1:18080/metrics
```

响应头 `X-Gateway-Backend` 标识实际后端，`X-Gateway-Queue-Ms` 表示排队时间。原生 llama.cpp SSE 的正常结束标志是完整事件中的 `stop: true`。HTTP 200 或连接关闭都不足以证明生成完成。

使用 Ctrl-C 停止网关，再执行 `./scripts/stop_backends.sh`。详细请求示例、真实 E2E 和故障演练见[运行手册](docs/runbook.md)。

## 运行时后端管理

默认仅接受 loopback 客户端的 admin 请求，没有额外鉴权。配置 `admin.token` 或环境变量 `GATEWAY_ADMIN_TOKEN` 后，请求还必须带 `Authorization: Bearer <token>`。不要把网关直接暴露到不可信网络。

```bash
curl -s http://127.0.0.1:18080/admin/backends
curl -s -X POST http://127.0.0.1:18080/admin/backends \
  -H 'Content-Type: application/json' \
  -d '{"id":"c","url":"http://127.0.0.1:18092"}'
curl -s -X DELETE http://127.0.0.1:18080/admin/backends/c
curl -s -X POST 'http://127.0.0.1:18080/admin/backends/c/drain?timeout_s=30'
curl -s -X POST http://127.0.0.1:18080/admin/backends/c/undrain
curl -s -X POST http://127.0.0.1:18080/admin/health/check
curl -s http://127.0.0.1:18080/admin/cache
```

添加/删除会增量更新后端池、准入容量和 router；有 active/queued 请求的后端不能直接删除，最后一个后端不能删除。`drain` 先把后端从新路由中排除，等待存量请求结束（超时返回 409 并保持 draining），然后删除；`undrain` 可取消尚未完成的 drain。前缀 trie 的既有学习状态会保留，新后端从空状态开始。所有 admin 操作写入带 request id 的审计日志。`/admin/cache` 只汇总 llama.cpp `/slots` 的缓存 token 计数供观察，不提供前缀身份，也不参与路由。

## 测试与证据

```bash
uv run --locked pytest -q tests bench/tests -m 'not real_backend'

# 需要上面的 LLAMA_SERVER、GATEWAY_MODEL；独立启动两个测试后端
GATEWAY_REAL_BACKENDS=1 \
LLAMA_ARG_DEVICE=none LLAMA_ARG_N_GPU_LAYERS=0 \
uv run --locked pytest -q -m real_backend
```

单元测试与集成测试（CI 覆盖 Python 3.11/3.12/3.13）覆盖混部拓扑、原生 Anthropic `/v1/messages` 协议、三层舱壁、RPM 整形、步数优先队列、EWMA 熔断、路由状态机与 SSE 分帧；HTTP 集成测试启动真实 Uvicorn 和可控假后端验证故障交错与资源回收。

测试通过只覆盖相应用例。网关任务结束、上游连接关闭和推理引擎内部停止计算是不同层次；当前证据不证明所有内部 KV 或 slot 操作均已取消。

## 量化实测结果

### 1. 真实 Claude Code 5 并发 A/B 对照（原生 `/v1/messages`）

通过 `bench/run_claude_code_ab.py` 同时启动 5 个真实 `claude -p` 代码阅读任务（`deepseek-flash`，对比经本地 Docker 网关转发与直连云端）：

| 对照组 | 任务完成率 | 5 并发总墙钟 | 单任务 p50 / max | 网关观测指标（`/metrics` 增量） |
|---|---:|---:|---:|---|
| **经 Gateway 转发** | **`5/5`（100%）** | **`10.71 s`** | `7.49 s / 10.71 s` | `12/12` HTTP 200 完成、`0` 上游 429、`0` 超时、平均 TTFT **`471.21 ms`**、有效缓存命中率 **`88.11%`**（`147,520 / 167,420` tokens） |
| **直连云端基线** | `5/5`（100%） | `17.09 s` | `6.99 s / 17.08 s` | 无服务端 TTFT / 缓存命中率 / 429 细粒度遥测 |

### 2. 本地 + 云端混部消融实验

在 MacBook Air M4（24 GB，双本地 Ollama `openbmb/minicpm5-2b:2b` 实例）+ 云端 OpenAI 兼容聚合 API（20 并发 / 20 RPM 双限流）上，通过 `bench/run_agent_bench.py` 跑出的多轮 Agent 轨迹量化对比如下（完整实验口径与原始数据见 [混部消融报告](docs/benchmarks-v0.4.md)）：

| 场景 / 策略 | HTTP 429 | 整条轨迹完成率 | SLO Goodput | TTFT p50 / p95 | 整条轨迹 p95 | 有效缓存命中率 | 真实账单成本 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **W1 云端基线**（仅并发准入） | `3` | `50.0%`（3/6） | `73.91%` | `1521.9 / 3615.9 ms` | `10246.2 ms`（仅 3 条） | `42.06%` | `0.026132` |
| **W1 云端 RPM 整形 + 步数优先** | **`0`** | **`100.0%`**（6/6） | `91.67%` | **`1058.5`** / `42835.5 ms` | `55317.1 ms` | `48.15%` | `0.029365` |
| **W1 RPM 溢出切本地** | **`0`** | **`100.0%`**（6/6） | `79.17%` | `1310.1` / **`11745.5 ms`** | **`18988.1 ms`** | `44.76%` | `0.023351` |
| **W4 本地+云端分级混部**（18 本地 + 6 云端思考） | **`0`** | **`100.0%`**（6/6） | **`100.0%`** | **`1115.2 / 1991.2 ms`** | **`8405.2 ms`** | **`77.85%`** | **`0.005571`**（**-81.0%**） |
| **W2 本地双实例 KV 驱逐（`kv_cache_aware`）** | **`0`** | **`100.0%`**（6/6） | **`87.50%`** | **`717.9 / 5724.9 ms`** | `30338.7 ms` | **`79.54%`** | 本地免费 |

## 一键观测栈（Docker Compose + Prometheus + Grafana）

仓库内置了 `Dockerfile`、`docker-compose.yml` 与预置 Grafana Dashboard（[agent-gateway-overview.json](deploy/grafana/dashboards/agent-gateway-overview.json)），展示各目标 QPS、TTFT p50/p95、有效缓存命中率、三层舱壁并发/队列深度、RPM 整形/429/降级事件及累计上游成本：

```bash
cp config.hybrid.example.toml config.hybrid.toml
GATEWAY_CONFIG=./config.hybrid.toml docker compose up -d --build
```

启动后可访问 Gateway（`http://localhost:18080/health`）、Prometheus（`http://localhost:9090`）与 Grafana（`http://localhost:3000`，默认 `admin/admin`）。混部配置模板见 [config.hybrid.example.toml](config.hybrid.example.toml)，Claude Code 接入说明见 [Claude Code 接入指南](docs/claude-code-ccswitch.md)。

## Benchmark 口径

```bash
uv run --locked python -m bench.run_bench --repeat 5 \
  --workloads sequential,shuffled,negative --strategies b0,b1 \
  --outdir bench/results/route
uv run --locked python -m bench.run_admission_bench --repeat 5 \
  --outdir bench/results/admission
uv run --locked python -m bench.run_reliability_bench --repeat 5 \
  --outdir bench/results/reliability
uv run --locked python -m bench.run_soak --outdir bench/results/soak

# Prefix routing comparison: no session IDs, 7 exact prompts x 4 rounds
uv run --locked python -m bench.run_bench --repeat 5 \
  --workloads prefix --strategies b0,p1,kv --skip-overhead \
  --outdir bench/results/prefix
```

这些命令共享后端端口，应依次执行。B0 为轮询，B1 为会话亲和；比较固定模型、提示与请求顺序，每个策略和重复轮次重启后端及网关。原始记录与环境信息由脚本写入输出目录。

完整流式完成才计入成功。报告须同时给出 offered、completed、拒绝、超时和错误数量；完成请求的 p50/p95 不代表全部用户请求的延迟。详细实验条件和公式见[Benchmark 说明](docs/benchmarks.md)。

## 使用范围与限制

该项目适合受信任本机或内网单进程环境下的混部推理与代理转发。它没有 TLS 终止、多租户隔离、Kubernetes 服务发现或多副本分布式状态同步；admin 仅提供 loopback 限制和可选 bearer token。请求体按文本（1 MiB）/ 多模态（10 MiB）分级限流，但非流式响应仍完整读入内存。前缀/token 亲和是网关侧近似，不直接感知推理引擎内部物理 KV block 位置；本机 M4 2B + 云端 20 RPM API 消融结果不能直接外推至大规模 GPU 集群。

部署边界、流式状态码和健康恢复行为见[限制](docs/limitations.md)；指标含义见[指标说明](docs/metrics.md)。

## 许可证与发布

项目代码采用 [MIT License](LICENSE)。Python 依赖、llama.cpp 和模型各自保留其许可证；设计参考及依赖清单见[第三方说明](docs/third-party.md)。本地公开发布前检查见[发布清单](docs/release-checklist.md)。
