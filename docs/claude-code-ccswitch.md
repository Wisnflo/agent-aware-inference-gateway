# 接入真实 Claude Code（通过 CC Switch）

`v0.6.0` 原生支持 **Anthropic Messages API（`POST /v1/messages`）** 透传与流式遥测，可直接作为日常 **Claude Code** 的本地推理网关，无需改动 Claude Code 源码，也不损失 Tool Use、Thinking 或 Prompt Caching 能力。

## 网关在链路中做什么

```text
Claude Code -> CC Switch -> Agent-Aware Gateway (localhost:18080) -> 上游聚合 API / 本地模型
```

- **原生协议零损耗透传**：完整透传 `anthropic-version`、`anthropic-beta`、客户端鉴权头（当 provider 未配置 `auth_env_var` 时）以及全部 Anthropic SSE 事件。
- **Anthropic SSE 遥测**：从 `content_block_delta`（`thinking_delta` / `text_delta` / `input_json_delta`）和 `content_block_start`（`tool_use`）捕获首包 TTFT；从 `message_start` 提取 `cache_read_input_tokens`、`cache_creation_input_tokens` 与 `input_tokens`，直接进入 Prometheus 与 Grafana 缓存命中率曲线。
- **零侵入 Agent 步数优先**：当客户端未传 `X-Agent-Step` 时，混部模式自动按 `len(messages) // 2` 推导调度优先级，避免并行会话下快完成的深层任务在 RPM 队列中饿死。
- **长上下文放行**：`/v1/messages` 自动采用 `max_multimodal_body_bytes`（默认 10 MiB），避免携带多文件代码上下文时触发 413。

## 在 CC Switch 中的配置步骤

1. 启动本地网关（可直接使用 `config.hybrid.toml` 或 Docker Compose 观测栈）：

```bash
uv run --locked python -m gateway --config config.hybrid.toml
```

2. 打开 **CC Switch → Claude Code → 添加供应商**：
   - **名称**：`Local Agent Gateway`
   - **上游格式**：`Anthropic Messages (原生)`
   - **请求地址**：`http://localhost:18080`
   - **认证字段**：保持默认 `ANTHROPIC_AUTH_TOKEN`（若网关的 `[[providers]]` 未设置 `auth_env_var`，网关会自动透传 CC Switch 的 Token；若已设置 `auth_env_var`，此处填任意占位字符串即可）
   - **模型列表**：填入你在 `config.hybrid.toml` 中配置的模型 ID（如 `qwen3.8-chat`、`deepseek-flash-2`、`glm-5.3-flash` 等）

3. 切换默认供应商为 `Local Agent Gateway`，正常使用 Claude Code 写代码，即可在 `http://localhost:3000` 的 Grafana 面板实时观察真实开发流量的 QPS、TTFT、缓存命中率、RPM 整形拦截与成本曲线。
