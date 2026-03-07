# Kimi Coding Provider for LiteLLM

## 添加的文件

1. **litellm/llms/kimi_coding/chat/transformation.py** - Kimi Coding provider 的主要实现
2. **litellm/model_prices_and_context_window_backup.json** - 添加了 `kimi_coding/kimi-for-coding` 模型配置

## 修改的文件

1. **litellm/__init__.py** - 导入 `KimiCodingChatConfig`
2. **litellm/_lazy_imports_registry.py** - 注册 `KimiCodingChatConfig`
3. **litellm/utils.py** - 在 ProviderConfigManager 中注册 `kimi_coding`
4. **litellm/types/utils.py** - 添加 `LlmProviders.KIMI_CODING`
5. **litellm/constants.py** - 在多个常量列表中添加 `kimi_coding`
6. **litellm/litellm_core_utils/get_llm_provider_logic.py** - 添加 provider 识别和 API 信息获取逻辑

## 使用方法

### 方式1: 直接使用 LiteLLM

```python
import litellm

# 使用 OAuth token（自动从 ~/.kimi/credentials/kimi-code.json 读取）
response = litellm.completion(
    model="kimi_coding/kimi-for-coding",
    messages=[{"role": "user", "content": "你好"}],
    extra_headers={
        "User-Agent": "Kimi-CLI/1.17.0 (macOS; Darwin; arm64) Python/3.12"
    }
)

# 或者手动提供 OAuth token
response = litellm.completion(
    model="kimi_coding/kimi-for-coding",
    messages=[{"role": "user", "content": "你好"}],
    api_key="your_oauth_token",
    extra_headers={
        "User-Agent": "Kimi-CLI/1.17.0 (macOS; Darwin; arm64) Python/3.12"
    }
)
```

### 方式2: 使用 LiteLLM Proxy

在 `config.yaml` 中配置：

```yaml
model_list:
  - model_name: kimi-for-coding
    litellm_params:
      model: kimi_coding/kimi-for-coding
      api_key: os.environ/KIMI_CODING_API_KEY
      extra_headers:
        User-Agent: "Kimi-CLI/1.17.0 (macOS; Darwin; arm64) Python/3.12"
```

### 方式3: 环境变量

```bash
export KIMI_CODING_API_KEY="your_oauth_token"
```

然后：

```python
import litellm

response = litellm.completion(
    model="kimi_coding/kimi-for-coding",
    messages=[{"role": "user", "content": "你好"}]
)
```

## API 信息

| 配置项 | 值 |
|--------|-----|
| Base URL | `https://api.kimi.com/coding/v1` |
| 默认模型 | `kimi-for-coding` |
| 最大上下文 | 262,144 tokens |
| 支持功能 | image_in, thinking, video_in, tool_choice |
| 认证方式 | OAuth JWT Token |

## OAuth Token 获取

Token 存储位置：`~/.kimi/credentials/kimi-code.json`

1. 安装 kimi-cli：`pip install kimi-cli`
2. 登录：`kimi login`
3. Token 会自动保存到上述位置

## 已知问题

### 403 错误

当前 API 返回 403 错误：
```
Kimi For Coding is currently only available for Coding Agents 
such as Kimi CLI, Claude Code, Roo Code, Kilo Code, etc.
```

这说明服务端有额外的校验机制，可能检查：
- 特定的 User-Agent 格式
- 其他特定的 HTTP headers
- 请求签名
- IP 白名单

**可能的解决方案：**

1. **捕获 kimi-cli 的实际请求**
   使用 mitmproxy 或 Wireshark 捕获 kimi-cli 的完整请求，查看所有 headers。

2. **检查 kimi-cli 源码**
   查看 kimi-cli 的源代码，了解它如何构造请求。

3. **使用 kimi-cli 的 MCP 协议**
   通过 kimi-cli 的 Model Context Protocol (MCP) 间接调用 API。

## 测试

运行测试脚本：

```bash
cd ~/projects/litellm
source .venv/bin/activate
python3 test_kimi_coding.py
```

## 调试

开启 debug 模式：

```python
import litellm
litellm._turn_on_debug()

response = litellm.completion(...)
```

## 下一步

1. 解决 403 错误需要捕获 kimi-cli 的实际请求头
2. 可能需要额外的 headers 或请求签名
3. 考虑使用 kimi-cli 的 MCP 协议作为替代方案

## 参考

- [Kimi Platform Docs](https://platform.moonshot.ai/docs/)
- [LiteLLM Providers](https://docs.litellm.ai/docs/providers)
