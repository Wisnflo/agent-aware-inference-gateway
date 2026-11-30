# 工程讲解提纲

展示重点是解释代码的行为、限制与验证依据。以下问题可用于准备实习面试；能运行测试不等于已经掌握实现。

## 三分钟介绍

Agent 多轮请求携带重复上下文，会话亲和可增加同一推理进程上的缓存复用机会，同时可能集中负载。网关在两个本地 llama.cpp 后端前提供路由和有界准入，处理排队、SSE、断连与期限，并用 Prometheus 指标和可控故障测试观察请求生命周期。

设计参考 vLLM Router，路由方法属于成熟方案。工程工作主要是资源所有权、异常路径和可复现实验；不声称新算法、生产级安全或 GPU 性能优势。

## 用源码回答

| 问题 | 代码与验证入口 |
|---|---|
| 为什么使用 SHA-256 rendezvous hashing？后端增减时哪些会话迁移？ | `router.py`，`tests/unit/test_router.py` |
| 先路由再排队有什么代价？为什么 FIFO 按后端保持？ | `admission.py`，`tests/unit/test_admission.py` |
| 全局和后端上限如何共同约束？释放为什么幂等？ | `AdmissionController`、`AdmissionTicket`，admission HTTP 测试 |
| `cancel()` 与 send task 已完成同时发生时，谁关闭 Response？ | `proxy.py` 的任务回收与 cleanup，取消交错回归测试 |
| JSON 正文读取时客户端断开如何发现？下游发送还受期限约束吗？ | `_read_with_disconnect`、`_DeadlineResponse` |
| 为什么重试排队仍受首次执行期限约束？ | `_execute`、`_acquire`，retry deadline 回归测试 |
| 为什么只对连接失败重试？头部后切换后端会怎样？ | `_send_with_disconnect`、可靠性 HTTP 测试 |
| HTTP chunk 和 SSE event 有什么区别？超大事件如何影响指标？ | `sse.py`，分帧和事件上限单元测试 |
| 为什么票据释放不能依赖 timing 指标和 `aclose()` 成功？ | 异常 timing、重复取消和响应关闭回归测试 |
| 健康探测为什么去抖？恢复后为什么立即 failback？ | `backends.py`、`router.py`、health 测试 |
| 前缀 trie 为什么要 TTL 和 LRU？达到上限时为什么不能边遍历边淘汰？ | `prefix.py`、prefix 单元测试 |
| tokenizer 模式和字符模式有什么区别？tokenizer 失败时请求会怎样？ | `tokenizer.py`、真实 `/tokenize` E2E、hardening 测试 |
| drain 与直接删除后端的行为差异？drain 超时后状态是什么？ | `admission.py`、`server.py`、admin hardening 测试 |
| 请求体上限为什么要在准入前检查？请求 ID 如何贯穿日志和上游？ | `proxy.py`、`middleware.py`、hardening 测试 |
| 请求计数和尝试计数有什么区别？200 SSE 是否成功？ | `metrics.py`、[指标说明](metrics.md) |
| 如何证明CPU执行与基准可比？如何处理拒绝和截断流？ | `bench/`、[Benchmark 说明](benchmarks.md) |

## 最小演示顺序

1. 打开[架构图](assets/architecture.svg)，说明数据路径、健康反馈和容量归属。
2. 运行 `uv run --locked python -m bench.demo --outdir bench/results/demo`，展示同会话两次请求的后端和缓存统计。
3. 解释首选后端停止后的健康迁移，以及 session affinity 恢复时立即 failback 的代价。
4. 展示一项可控回归测试，说明正确行为断言；不要用“复现了缺陷”的 PASS 充当修复成功。
5. 打开[发布验证记录](release-verification.md)，区分已运行结果、未运行矩阵和已知限制。

## 推荐练习

选择一个退出路径，在纸上列出 task、Response 和 admission ticket 的所有者，再用测试验证其结束状态。优先检查断连与响应完成同一轮发生、重试等待耗尽期限，以及响应关闭过程中再次取消。

讲解 Benchmark 时重新从 raw records 计算缓存率，并同时给出 offered、completed 和错误数量。若没有重跑对应条件，直接说明该结果尚未测量，不用历史报告补数。

---

## v0.3–v0.5 混部架构与 AI Infra 面试深挖 Q&A

| 面试高频追问 | 本项目源码与实测依据 |
|---|---|
| **单请求 13% 的 429 为什么会放大成 50% 的 Agent 失败？怎么解决？** | 多轮 Agent 轨迹任一步失败即整条报废（`docs/benchmarks-v0.4.md` W1 基线：20/23 轮成功但仅 3/6 轨迹完成）。通过 `admission.py` 的 **Provider 级 60s 滑动窗口 RPM 整形** + **`X-Agent-Step` 高步数优先队列**，将 429 打到 0、轨迹完成率提到 100%。 |
| **RPM 整形把 429 打到 0 后，`p95` 排队飙到 41s 怎么破？** | 当 `admission.estimated_provider_wait_s(id) * 1000 > routing.rpm_overflow_wait_ms` 时，由 `router.py` 的 `filter_eligible_ids(..., saturated_ids=...)` 自动把溢出轮次切到同能力未饱和的本地 M4 目标（W1 实测：`queue_ms_p95` 41.4s → 0ms、轨迹 `p95` 55.3s → 19.0s、成本降 20.5%）。 |
| **本地小模型 + 云端大模型混部，怎么量化真实收益？** | 见 `W4`（`bench/agent_workloads.py` + `docs/benchmarks-v0.4.md`）：简单步走本地 `openbmb/minicpm5-2b:2b`，规划步走云端 `qwen3.8-reasoner`，实测 SLO Goodput 达 100%、TTFT p95 从 42.8s 压到 1.99s、有效缓存命中 77.85%、真实 `usage.cost` 直降 81.0%。 |
| **同一云端 API 挂了文本、OCR、生图 15 个模型且共享 20 并发，如何防互相拖垮？** | 两级拓扑（`UpstreamProvider` 共享配额 20 + `ModelTarget` 子上限舱壁，如 `image_gen <= 2`、`ocr <= 4`）+ `supported_routes` / `capabilities` 强隔离 + 非文本旁路前缀树与 10 MiB 分级请求体上限（`models.py`、`config.py`、`admission.py`）。 |
| **如果后端 `/health` 仍返回 200 但 TTFT 飙到 10 秒怎么办？** | `circuit.py` 实现单事件循环同步 `BackendCircuitTracker`（EWMA TTFT 滑动平均 + 半开熔断器），连续错误或持续慢节点自动 `open` 隔离，冷却后仅放行单条探针探测恢复。 |
| **验收时发现过哪些真实的分布式/路由 Bug？** | ① 思考模型先吐 `delta.reasoning_content` 导致旧 `sse.py` 漏统计 TTFT（已补齐 `reasoning_content` / `reasoning` / `tool_calls`）；② 多模型混部下旧 `RoundRobinRouter` 全局扫描回绕导致 26:4 流量偏斜（已改为合法子集均匀轮询）。 |
| **单进程 Python 网关要演进到 K8s 多副本 + vLLM/SGLang 集群怎么做？** | 架构在 `models.py` 的 `TargetRuntimeState` 已预留 `engine_running_requests` / `engine_kv_cache_usage` 槽位；多副本部署可通过前置 L7 一致性哈希分片（按 `session_id` / prefix 首块路由到固定网关副本保持本地 Trie 局部性），或将 Provider 共享 RPM 计数器下沉至 Redis Lua 脚本。 |

