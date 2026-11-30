# RFC: v0.3–v0.5 统一架构与基准优先演进方案

- **状态**：Draft v2（已对齐云端探测实测结果与多模态/特化模型隔离需求，作为 v0.3+ 持续迭代的单一事实来源）
- **适用仓库**：`agent-aware-inference-gateway`（基线版本 `v0.2.0`）
- **核心目标**：在不破坏 `v0.2.0` 并发正确性与生命周期纪律的前提下，将网关从“单模型本地 `llama.cpp` 代理”演进为“支持本地小模型 + 云端多类型 OpenAI 兼容 API（文本 / 思考 / OCR / 生图）混部、具备舱壁隔离与 Agent 语义调度的推理网关”。

---

## 1. 设计原则与防跑偏护栏

每一轮迭代必须遵守以下 5 条硬约束，避免在初版代码上堆砌割裂补丁：

1. **契约先行，增量填槽**：`v0.3` 一次性定稳 Provider/Target、RequestContext、TelemetryAdapter、RoutingPipeline 四套核心协议；`v0.4`（熔断/联合打分/Agent 优先级）与 `v0.5`（观测栈/E2E）只向既有协议注册新实现，不重写 `proxy.py` 主干状态机。
2. **保留 `v0.2.0` 工程不变量**：
   - `AdmissionController` 所有容量扣减/归还仍在单事件循环内同步完成，严禁跨 `await` 持锁；
   - 仅允许发包前传输错误（`ConnectError` / `ConnectTimeout`）及明确未执行的限流拒绝触发重试，SSE 发头后永不切换后端；
   - 票据释放幂等，双 monotonic 期限（`request_deadline` / `execution_deadline`）不因重试重置。
3. **不伪造能力与指标**：若某上游不返回 `cached_tokens`，则记录 `cache_evidence_mode = "none"`；非文本/特化路由（如生图）不参与文本前缀树与文本 TTFT 统计。
4. **Benchmark-First（先立尺子，再改算法）**：任何路由/熔断/调度升级前，先产出能复现瓶颈的基线数据；合并前留存同一负载下的 Before/After `summary.json` 到 `bench/results/<milestone>/`。
5. **向后兼容 `v0.2.0` 配置**：旧版仅配置 `[[backends]]` 的 `config.toml` 在加载时自动规范化为 1:1 的 `Provider + ModelTarget`，确保现有测试与本地脚本零破坏。

---

## 2. 实测云端 API 约束对齐（Step 0 探测结论）

基于 `bench/probe_provider.py` 对云端 OpenAI 兼容聚合 API 的实测结果，明确以下 4 条必须内建进 `v0.3` 契约的真实特性：

1. **显式 Prompt Caching 与真实成本**：上游支持 `stream_options={"include_usage": true}`，在 `usage.prompt_tokens_details.cached_tokens` 返回真实命中数（实测 `qwen3.8-chat` 命中 512 tokens 且 TTFT 降 1.62x，`deepseek-flash-2` 命中 1408 tokens），并在流式尾包 `usage` 中返回 `cost` 字段。
2. **双维度共享限流**：响应头同时存在 `x-ratelimit-api_key-limit-max_parallel_requests: 20`（最大并发 20）与 `x-ratelimit-api_key-limit-requests: 20`（窗口请求速率上限 20）。因此 `UpstreamProvider` 需同时支持并发上限与速率/响应头反馈接口。
3. **思考模型与 Tool-Call 首包观测**：`deepseek-flash-2`、`qwen3.8-reasoner` 等思考模型先吐 `delta.reasoning_content` / `delta.reasoning`，`sse.py` 的 `first_content()` 必须补齐对 `reasoning_content`、`reasoning` 与 `tool_calls` 的识别，避免 TTFT 漏统计。
4. **多类型特化模型与舱壁隔离（Bulkhead）**：同一云端配额池下同时存在四类差异极大的模型：
   - **文本对话/快模型**（`qwen3.8-chat`、`deepseek-flash-2`、`qwen3.8-flash-next`、`glm-5.3-flash` 等）
   - **深度思考模型**（`deepseek-v4-pro`、`qwen3.8-reasoner`、`smart/reasoning` 等，长输出、高耗时）
   - **OCR / 视觉理解特化模型**（`unlimited-ocr`，大体积图片输入、需防止 base64 污染前缀树及触发 1MB 413 拒单）
   - **生图特化模型**（`qwen-image-2.1`，通常走 `/v1/images/generations` 或非流式大响应，无前缀 KV 缓存、单次耗时高）

---

## 3. 四套稳定核心抽象（面向 v0.3–v0.5 对齐）

### 3.1 两级拓扑、能力标签与三层舱壁容量：`UpstreamProvider` vs `ModelTarget`

- **`UpstreamProvider`（物理上游与共享配额层）**：
  - `id`、`protocol`（`llama_cpp` | `openai_compat` | 预留 `vllm_sglang`）、`base_url`、`auth_env_var`（仅存环境变量名）；
  - `max_in_flight`（共享并发上限，如云端 API = `20`）；
  - `rpm_limit: int | None`（可选窗口请求速率上限，预留供 `v0.3/v0.4` 读取响应头动态退避）；
  - `health_mode`（`active_http` | `passive_only`）、`inject_stream_include_usage`、`cache_evidence_mode`（`explicit` | `none`）。
- **`ModelTarget`（逻辑模型与能力隔离层）**：
  - `id`、`logical_model`、`provider_id`、`upstream_model`；
  - `tier`（`local` | `fast` | `chat` | `reasoning` | `ocr` | `image_gen`）；
  - `supported_routes`（如 `{"chat_completions"}`、`{"images_generations"}`、`{"embeddings"}`）；
  - `capabilities`（如 `{"text", "tools"}`、`{"text", "reasoning"}`、`{"vision", "ocr"}`、`{"image_generation"}`）；
  - `prefix_cache_enabled: bool`（文本/思考默认 `True`，`image_gen` / `ocr` 默认 `False`，直接旁路前缀树与 Tokenizer）；
  - `max_in_flight: int | None`（**舱壁子上限**：在云端共享 20 并发内，可限制 `image_gen <= 2`、`ocr <= 4`，确保文本 Agent 永远保留足够配额）；
  - `execution_timeout_ms: int | None`（可选单目标超时覆盖，如生图/长思考放宽超时）。

**三层原子准入（`AdmissionController`）**：
- `active_total <= global_max` 且 `active_provider[p] <= provider_max[p]` 且 `active_target[t] <= target_max[t]`。
- 旧版 `[[backends]]` 自动映射为 1:1 的 `UpstreamProvider + ModelTarget`，零破坏迁移。

### 3.2 统一请求上下文：`RequestContext`

- **`v0.3` 核心字段**：`request_id`、`route`（含新增 `/v1/images/generations`）、`logical_model`、`session_id`、`prompt_text`（多模态请求仅提取文本段，**严禁将 `image_url`/base64 字节纳入前缀哈希**）、`prefix_tokens`、`stream`、`has_vision_input`、`required_capabilities`。
- **`v0.4` 预留字段**：`agent_run_id`（`X-Agent-Run-ID`）、`agent_step`、`priority`（`X-Agent-Priority`）、`estimated_prompt_tokens`。
- **请求体大小分级上限**：默认 `max_request_body_bytes = 1MB`，支持按路由/多模态配置 `max_multimodal_body_bytes`（如 `10MB`），避免 OCR/视觉图片请求被误拒 413。

### 3.3 统一遥测与运行时状态：`TelemetryAdapter` & `TargetRuntimeState`

- **`UsageObservation` 协议**：统一输出 `(prompt_tokens, completion_tokens, cached_tokens, cost, cache_evidence_mode, source_field)`，按优先级解析：
  1. `timings.cache_n`（`llama.cpp` 原生）
  2. `usage.prompt_tokens_details.cached_tokens`（OpenAI / 云端实测字段）
  3. `usage.prompt_cache_hit_tokens`（DeepSeek 兼容）
  4. `usage.cache_read_input_tokens`（Anthropic 风格兼容）
  同时提取可选的 `usage.cost` 与响应头 `x-ratelimit-*-remaining-requests` / `retry-after`。
- **`TargetRuntimeState` 快照**：暴露 `healthy`、`draining`、`active`、`queued`、`provider_active`、`provider_max_in_flight`、`provider_remaining_requests`，预留 `v0.4`（`ewma_ttft_ms`、`error_rate`、`circuit_state`、`cooldown_until`）与 `v0.5`/GPU 引擎字段（`engine_running_requests`、`engine_kv_cache_usage`）。

### 3.4 可组合路由管道：`RoutingPipeline`

演进为 **`CandidateFilter → CandidateScorer → FallbackPolicy`** 三段式协议：
- **`CandidateFilter`**：
  - `v0.3`：`RouteAndCapabilityFilter`（强校验 `route in target.supported_routes` 且 `required_capabilities <= target.capabilities`，彻底隔离生图/OCR 与纯文本池）+ `ModelAndHealthFilter`；
  - `v0.4`：插入 `CircuitAndCooldownFilter`（熔断与 429 冷却过滤）。
- **`CandidateScorer`**：既有 4 种策略统一实现 Scorer 接口；对 `prefix_cache_enabled = False` 的目标自动跳过 Trie 匹配，直接走最小负载/轮询；`v0.4` 新增 `CompositeCacheLoadLatencyScorer`。
- **`FallbackPolicy`**：`v0.3` 提供 `ExplicitFallbackChainPolicy`（严格在同能力集合内降级，如 `local-fast -> cloud-fast`，绝不把文本请求降级到 `unlimited-ocr` 或 `qwen-image-2.1`）。

---

## 4. 基准优先量化矩阵（W1–W4）与核心验收指标

| 负载 | 载体 | 验证目标 |
|---|---|---|
| **W1: Multi-Turn Growing Agent** | 本地 M4 Metal（`MiniCPM5-2B` / `Qwen3.5-2B`）+ 云端 API | 固定 2K–4K System+Tools 前缀、每轮追加 Tool Output 的真实前缀增长与跨 Session 共享 |
| **W2: KV Thrashing（驱逐压力）** | 本地 M4 Metal（调小 `--ctx-size 4096 --parallel 2`） | 在单后端注入大 Prompt 噪声挤出缓存，量化 `kv_cache_aware` 负反馈与负载均衡收益 |
| **W3: Slow-Node, 429 & Bulkhead Chaos** | 本地慢节点 + 云端 20 并发/速率突发 + 混入慢速生图/OCR 干扰 | 量化慢节点拖累度、429 冷却切换成功率、以及**舱壁子上限保护文本 Agent 尾延迟**的收益 |
| **W4: Hybrid Local + Cloud Cascade** | 本地小模型 + 云端大模型混部 | 量化整条 Agent 轨迹端到端耗时、Goodput 与真实 `usage.cost` 成本 |

**统一汇报的 5 项核心指标**：
1. `goodput_slo_pct`（SLO 内完整结束的有效请求占比）
2. `ttft_ms`（p50 / p95 / p99，含思考模型与 tool_calls 首包）
3. `effective_cached_token_ratio`（`sum(cached_tokens) / sum(prompt_tokens)`）
4. `trajectory_duration_ms`（多轮 Agent 整条轨迹完成耗时 p50 / p95）
5. `cost_and_fallback_stats`（累计真实 `usage.cost`、429 次数、降级触发与成功率）

---

## 5. 分阶段迭代契约（合并门禁）

| 里程碑 | 范围（做什么） | 明确不做（防跑偏） | 合并前必须通过的门禁 |
|---|---|---|---|
| **Step 0** | `docs/rfc-v0.3-architecture.md` + `bench/probe_provider.py` + 实测云端 API | 不改 `src/gateway/` | `probe_provider` 单测全绿 + 产出真实 `provider_capabilities.json` |
| **v0.3.0** | Provider/Target 两级配置与三层舱壁准入、`/v1/images/generations` 路由与能力隔离、`sse.py` 思考/工具首包修复、`openai_compat` 统一 `UsageObservation`（含 `cached_tokens`/`cost`）、`RoutingPipeline`、W1–W4 基线套件 | 不做熔断器、不做优先级队列、不做 Grafana | 既有测试全绿 + 新增混部/舱壁/能力隔离单测全绿 + 产出 W1–W4 `v0.3.0` 基线报告 |
| **v0.4.0** | EWMA TTFT + 半开熔断 + 429/RPM 退避 + 渐进 Failback；Cache-Load-Latency 联合 Scorer；Token 加权 + Priority 队列与 Per-Run 预算；预留 vLLM/SGLang `/metrics` Scraper 单测 | 不做分布式多副本状态同步 | W2/W3/W4 消融实验明确优于 `v0.3.0` 基线，结果归档 `bench/results/v0.4/` |
| **v0.5.0** | 真实 Agent 框架 E2E Demo、Docker Compose 一键观测栈（Prometheus + Grafana Dashboard）、更新 `docs/engineering-review.md` | 不引入重型外部数据库依赖 | E2E Demo 可一键复现 + 指标口径经审计无夸大 |
