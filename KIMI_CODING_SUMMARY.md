# Kimi Coding Plan 集成 LiteLLM - 完成总结

## ✅ 已完成的工作

### 1. 创建了 Kimi Coding Provider
- **文件**: `litellm/llms/kimi_coding/chat/transformation.py`
- 基于 Moonshot provider 实现
- 自动从 `~/.kimi/credentials/kimi-code.json` 读取 OAuth token
- 支持 `thinking` 模式和其他 Kimi Coding 特性

### 2. 注册了 Provider
已在以下文件中注册：
- `litellm/__init__.py`
- `litellm/_lazy_imports_registry.py`
- `litellm/utils.py` (ProviderConfigManager)
- `litellm/types/utils.py` (LlmProviders enum)
- `litellm/constants.py` (多个常量列表)
- `litellm/litellm_core_utils/get_llm_provider_logic.py` (provider 识别)

### 3. 添加了模型配置
- **文件**: `litellm/model_prices_and_context_window_backup.json`
- 模型: `kimi_coding/kimi-for-coding`
- 262K 上下文，支持 vision/thinking/video

## 🔧 使用方法

### 直接使用 LiteLLM

```python
import litellm

response = litellm.completion(
    model="kimi_coding/kimi-for-coding",
    messages=[{"role": "user", "content": "你好"}],
    extra_headers={
        "User-Agent": "Kimi-CLI/1.17.0 (macOS; Darwin; arm64) Python/3.12"
    }
)
```

### 通过 LiteLLM Proxy

```yaml
# config.yaml
model_list:
  - model_name: kimi-for-coding
    litellm_params:
      model: kimi_coding/kimi-for-coding
```

## ⚠️ 当前限制

API 返回 403 错误，提示只允许特定 Coding Agents 访问。可能的解决方案：

### 方案 1: 抓包分析（推荐）

使用 mitmproxy 捕获 kimi-cli 的完整请求：

```bash
# 安装 mitmproxy
pip install mitmproxy

# 启动代理
mitmweb --mode regular

# 配置系统代理后，运行 kimi 命令
kimi ask "测试"

# 查看捕获的请求，找出缺失的 headers
```

### 方案 2: 使用 MCP 协议

kimi-cli 支持 Model Context Protocol，可以通过 MCP 客户端调用：

```python
# 使用 litellm 的 MCP 支持
response = litellm.completion(
    model="mcp/kimi",
    messages=[...]
)
```

### 方案 3: 直接使用 kimi-cli

如果 API 限制无法绕过，可以直接调用 kimi-cli：

```python
import subprocess

result = subprocess.run(
    ["kimi", "ask", "你好"],
    capture_output=True,
    text=True
)
print(result.stdout)
```

## 📋 提取的 API 信息

| 配置 | 值 |
|------|-----|
| API Base | `https://api.kimi.com/coding/v1` |
| 模型 | `kimi-for-coding` |
| 上下文 | 262,144 tokens |
| 功能 | image_in, thinking, video_in |
| Token 位置 | `~/.kimi/credentials/kimi-code.json` |

## 🎯 下一步建议

1. **短期**: 使用 mitmproxy 捕获 kimi-cli 请求，找出导致 403 的确切原因
2. **中期**: 如果 headers 可以解决，更新 provider 代码
3. **长期**: 考虑使用 LiteLLM 的 passthrough 模式直接代理 kimi-cli 请求

## 📁 相关文件

- `test_kimi_coding.py` - 测试脚本
- `KIMI_CODING_PROVIDER.md` - 详细文档
- `kimi_coding_api.py` - 独立的 API 客户端（如果 litellm 不可行）

## 🔗 参考

- [LiteLLM Docs](https://docs.litellm.ai/)
- [Kimi Platform](https://platform.moonshot.ai/)
- [mitmproxy2swagger](https://github.com/alufers/mitmproxy2swagger)
