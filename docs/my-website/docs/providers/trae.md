# Trae

## Overview

| Property | Details |
|-------|-------|
| Provider Route on LiteLLM | `trae/` |
| Export Formats | OpenAI-compatible `/chat/completions`, OpenAI-compatible `/responses`, Anthropic-compatible `/v1/messages` |
| Default CN Base URL | `https://trae-api-cn.mchost.guru` |
| Supported Regions | Trae CN, Trae International |
| Supported Operations | Chat completions, responses API, Anthropic messages API |

## Usage - OpenAI-compatible Chat

```python showLineNumbers title="Trae OpenAI-compatible Chat"
import litellm

response = litellm.completion(
    model="trae/claude-3-5-sonnet",
    messages=[
        {"role": "system", "content": "用中文回答"},
        {"role": "user", "content": "介绍一下 LiteLLM"},
    ],
    max_tokens=256,
)

print(response.choices[0].message.content)
```

## Usage - Anthropic-compatible Messages

```python showLineNumbers title="Trae Anthropic-compatible Messages"
import litellm

response = await litellm.anthropic_messages(
    model="trae/claude-3-5-sonnet",
    max_tokens=256,
    system="你是 Claude 风格助手，请使用中文回答。",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "给我一个三点总结"},
            ],
        }
    ],
)

print(response["content"][0]["text"])
```

## Proxy Usage

### OpenAI-compatible Export

```yaml showLineNumbers title="proxy_config.yaml"
model_list:
  - model_name: trae-claude-openai
    litellm_params:
      model: trae/claude-3-5-sonnet
```

Use:

- `POST /chat/completions`
- `POST /responses`

### Anthropic-compatible Export

Use the same proxy model alias with the Anthropic route:

```bash
curl -X POST "http://localhost:4000/v1/messages" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-1234" \
  -d '{
    "model": "trae-claude-openai",
    "max_tokens": 256,
    "system": "你是 Claude 风格助手",
    "messages": [
      {
        "role": "user",
        "content": [{"type": "text", "text": "你好"}]
      }
    ]
  }'
```

## Anthropic-compatible Parameter Mapping

| Anthropic Parameter | Trae Request Field | Notes |
|---|---|---|
| `model` | `model_name` | 自动去掉 `trae/` 前缀 |
| `max_tokens` | `max_tokens` | 必填 |
| `system` | `system` | 支持字符串或文本 block 数组 |
| `messages[].content[].text` | `messages[].content[]` | 转成 Trae 文本 block |
| `stop_sequences` | `stop` | 直接映射 |
| `temperature` | `temperature` | 直接映射 |
| `top_p` | `top_p` | 直接映射 |
| `top_k` | `top_k` | 直接映射 |
| `thinking` | `thinking` + `pass_back_reasoning` | 启用时返回 reasoning/thinking 内容 |
| `tools` | OpenAI-style `tools` | 自动转成 `function` 工具定义 |
| `tool_choice` | OpenAI-style `tool_choice` | `tool` → `function`，`any` → `required` |
| `context_management` | `context_management` | 透传 |
| `stream` | `stream` | 返回 Anthropic SSE 事件格式 |

## Anthropic-compatible Response Mapping

- `reasoning_content` 转成 Anthropic `thinking` content block
- `tool_calls` 转成 Anthropic `tool_use` content block
- `choices[0].message.content` 转成 Anthropic `text` content block
- `finish_reason` 自动映射为 Anthropic `stop_reason`
- `usage.prompt_tokens` / `usage.completion_tokens` 自动映射为 `input_tokens` / `output_tokens`

## Coexistence Rules

- OpenAI-compatible 导出继续使用 `TraeChatConfig` 和 `TraeResponsesAPIConfig`
- Anthropic-compatible 导出使用独立的 `TraeMessagesConfig`
- 两种格式共享同一个 Trae provider 路由，但请求转换、响应转换和流式事件序列完全隔离
- 同一 `model_name` 可同时通过 `/chat/completions`、`/responses`、`/v1/messages` 调用

## Error Handling

- 缺少 `max_tokens` 时返回 400 级错误
- Trae 响应 JSON 解析失败时返回结构化 LiteLLM 异常
- 流式响应结束时统一补齐 Anthropic `message_delta` 与 `message_stop`
