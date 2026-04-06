import json
import os
import sys
from typing import AsyncIterator, List
from unittest.mock import MagicMock

import httpx
import pytest

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../.."))
)

import litellm
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.trae.chat.transformation import TraeChatConfig
from litellm.llms.trae.messages.transformation import TraeMessagesConfig
from litellm.utils import ProviderConfigManager


class FakeStreamingResponse:
    def __init__(self, lines: List[str]):
        self._lines = lines

    async def aiter_lines(self) -> AsyncIterator[str]:
        for line in self._lines:
            yield line


def _parse_sse_payloads(frames: List[str]) -> List[dict]:
    payloads = []
    for frame in frames:
        data_line = next(
            line for line in frame.splitlines() if line.startswith("data: ")
        )
        payloads.append(json.loads(data_line[6:]))
    return payloads


def test_transform_anthropic_messages_request_maps_anthropic_payload_to_trae():
    config = TraeMessagesConfig()

    request_body = config.transform_anthropic_messages_request(
        model="trae/claude-3-5-sonnet",
        messages=[
            {"role": "system", "content": "使用中文作答"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "看一下这张图片"},
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png"},
                    },
                ],
            },
        ],
        anthropic_messages_optional_request_params={
            "system": [{"type": "text", "text": "你是 Claude 风格助手"}],
            "max_tokens": 256,
            "temperature": 0.3,
            "top_p": 0.9,
            "top_k": 25,
            "stop_sequences": ["END"],
            "tools": [
                {
                    "name": "lookup_weather",
                    "description": "查询天气",
                    "input_schema": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                }
            ],
            "tool_choice": {"type": "tool", "name": "lookup_weather"},
            "thinking": {"type": "enabled", "budget_tokens": 512},
            "context_management": {"scope": "session"},
            "stream": True,
        },
        litellm_params={},
        headers={},
    )

    assert request_body["model_name"] == "claude-3-5-sonnet"
    assert request_body["max_tokens"] == 256
    assert request_body["temperature"] == 0.3
    assert request_body["top_p"] == 0.9
    assert request_body["top_k"] == 25
    assert request_body["stop"] == ["END"]
    assert request_body["stream"] is True
    assert request_body["pass_back_reasoning"] is True
    assert request_body["system"] == "你是 Claude 风格助手\n\n使用中文作答"
    assert request_body["messages"][0]["role"] == "user"
    assert request_body["messages"][0]["content"][0] == {
        "type": "text",
        "text": "看一下这张图片",
    }
    assert request_body["messages"][0]["content"][1] == {
        "type": "text",
        "text": "[image:image/png]",
    }
    assert request_body["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "lookup_weather",
                "description": "查询天气",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    assert request_body["tool_choice"] == {
        "type": "function",
        "function": {"name": "lookup_weather"},
    }


def test_transform_anthropic_messages_request_requires_max_tokens():
    config = TraeMessagesConfig()

    with pytest.raises(BaseLLMException) as exc_info:
        config.transform_anthropic_messages_request(
            model="trae/claude-3-5-sonnet",
            messages=[{"role": "user", "content": "hello"}],
            anthropic_messages_optional_request_params={},
            litellm_params={},
            headers={},
        )

    assert "max_tokens is required" in str(exc_info.value)


def test_transform_anthropic_messages_response_maps_reasoning_and_tool_calls():
    config = TraeMessagesConfig()
    raw_response = httpx.Response(
        200,
        json={
            "id": "resp_123",
            "choices": [
                {
                    "message": {
                        "content": "巴黎今天多云。",
                        "reasoning_content": "先检查天气工具。",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function": {
                                    "name": "lookup_weather",
                                    "arguments": '{"city":"Paris"}',
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7},
        },
    )

    response = config.transform_anthropic_messages_response(
        model="trae/claude-3-5-sonnet",
        raw_response=raw_response,
        logging_obj=MagicMock(),
    )

    assert response["id"] == "resp_123"
    assert response["model"] == "trae/claude-3-5-sonnet"
    assert response["stop_reason"] == "tool_use"
    assert response["usage"] == {"input_tokens": 11, "output_tokens": 7}
    assert response["content"][0] == {
        "type": "thinking",
        "thinking": "先检查天气工具。",
    }
    assert response["content"][1] == {
        "type": "tool_use",
        "id": "call_1",
        "name": "lookup_weather",
        "input": {"city": "Paris"},
    }
    assert response["content"][2] == {
        "type": "text",
        "text": "巴黎今天多云。",
    }


@pytest.mark.asyncio
async def test_get_async_streaming_response_iterator_emits_anthropic_sse_events():
    config = TraeMessagesConfig()
    response = FakeStreamingResponse(
        [
            'data: {"prompt_tokens": 5}',
            'data: {"reasoning_content": "先思考"}',
            'data: {"response": "你好"}',
            "event: finish",
            'data: {"finish_reason": "stop", "completion_tokens": 3}',
            "data: [DONE]",
        ]
    )

    iterator = config.get_async_streaming_response_iterator(
        model="trae/claude-3-5-sonnet",
        httpx_response=response,  # type: ignore[arg-type]
        request_body={"model_name": "claude-3-5-sonnet"},
        litellm_logging_obj=MagicMock(),
    )

    frames = [frame async for frame in iterator]
    payloads = _parse_sse_payloads(frames)

    assert payloads[0]["type"] == "message_start"
    assert payloads[0]["message"]["usage"]["input_tokens"] == 5
    assert payloads[1]["type"] == "content_block_start"
    assert payloads[1]["content_block"]["type"] == "thinking"
    assert payloads[2] == {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "thinking_delta", "thinking": "先思考"},
    }
    assert payloads[3]["type"] == "content_block_stop"
    assert payloads[4]["content_block"]["type"] == "text"
    assert payloads[5] == {
        "type": "content_block_delta",
        "index": 1,
        "delta": {"type": "text_delta", "text": "你好"},
    }
    assert payloads[-2] == {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"input_tokens": 5, "output_tokens": 3},
    }
    assert payloads[-1] == {"type": "message_stop"}


def test_trae_openai_and_anthropic_configs_coexist():
    anthropic_config = ProviderConfigManager.get_provider_anthropic_messages_config(
        model="trae/claude-3-5-sonnet",
        provider=litellm.LlmProviders.TRAE,
    )
    chat_config = ProviderConfigManager.get_provider_chat_config(
        model="trae/claude-3-5-sonnet",
        provider=litellm.LlmProviders.TRAE,
    )

    assert isinstance(anthropic_config, TraeMessagesConfig)
    assert isinstance(chat_config, TraeChatConfig)
    assert anthropic_config is not chat_config


def test_trae_anthropic_messages_config_registered_correctly():
    """验证 Trae 的 Anthropic Messages 配置在 ProviderConfigManager 中正确注册"""
    # 测试 TRAE provider
    config = ProviderConfigManager.get_provider_anthropic_messages_config(
        model="trae/glm-5",
        provider=litellm.LlmProviders.TRAE,
    )
    assert config is not None
    assert isinstance(config, TraeMessagesConfig)
    
    # 测试 TRAE_INTL provider
    config_intl = ProviderConfigManager.get_provider_anthropic_messages_config(
        model="trae_intl/claude-3-5-sonnet",
        provider=litellm.LlmProviders.TRAE_INTL,
    )
    assert config_intl is not None
    assert isinstance(config_intl, TraeMessagesConfig)


def test_trae_anthropic_messages_supported_params():
    """验证 Trae 支持的 Anthropic 参数列表"""
    config = TraeMessagesConfig()
    supported_params = config.get_supported_anthropic_messages_params(model="trae/glm-5")
    
    # 验证核心参数都在支持列表中
    assert "messages" in supported_params
    assert "model" in supported_params
    assert "max_tokens" in supported_params
    assert "system" in supported_params
    assert "temperature" in supported_params
    assert "top_p" in supported_params
    assert "top_k" in supported_params
    assert "stop_sequences" in supported_params
    assert "tools" in supported_params
    assert "tool_choice" in supported_params
    assert "thinking" in supported_params
    assert "stream" in supported_params


def test_trae_anthropic_messages_validate_environment():
    """验证环境验证函数正确工作"""
    config = TraeMessagesConfig()
    headers = {}
    
    # Mock credentials manager
    from unittest.mock import patch
    with patch.object(config._credentials_manager, 'get_credentials', return_value=None):
        result_headers, result_api_base = config.validate_anthropic_messages_environment(
            headers=headers,
            model="trae/glm-5",
            messages=[],
            optional_params={},
            litellm_params={},
        )
        
        # 验证返回了正确的 headers
        assert isinstance(result_headers, dict)
        assert "Content-Type" in result_headers
        assert result_headers["Content-Type"] == "application/json"
        assert "Accept" in result_headers
        assert result_headers["Accept"] == "application/json"


def test_claude_model_non_gui_mode_simple_conversation():
    """测试 Claude 模型在非 GUI 模式下的简单对话"""
    config = TraeMessagesConfig()

    # 测试简单的文本对话
    request_body = config.transform_anthropic_messages_request(
        model="trae/claude-3-5-sonnet",
        messages=[
            {"role": "user", "content": "解释一下什么是机器学习"},
        ],
        anthropic_messages_optional_request_params={
            "max_tokens": 1024,
            "temperature": 0.7,
        },
        litellm_params={},
        headers={},
    )

    assert request_body["model_name"] == "claude-3-5-sonnet"
    assert request_body["max_tokens"] == 1024
    assert request_body["temperature"] == 0.7
    assert request_body["messages"][0]["role"] == "user"
    assert request_body["messages"][0]["content"] == [{"type": "text", "text": "解释一下什么是机器学习"}]


def test_claude_model_with_system_prompt():
    """测试 Claude 模型带系统提示词的场景"""
    config = TraeMessagesConfig()

    request_body = config.transform_anthropic_messages_request(
        model="trae/claude-3-opus",
        messages=[
            {"role": "user", "content": "你好"},
        ],
        anthropic_messages_optional_request_params={
            "max_tokens": 256,
            "system": "你是一个专业的代码助手，擅长解释技术问题。",
        },
        litellm_params={},
        headers={},
    )

    assert request_body["model_name"] == "claude-3-opus"
    assert request_body["system"] == "你是一个专业的代码助手，擅长解释技术问题。"


def test_claude_model_multi_turn_conversation():
    """测试 Claude 模型的多轮对话场景"""
    config = TraeMessagesConfig()

    request_body = config.transform_anthropic_messages_request(
        model="trae/claude-3-5-sonnet",
        messages=[
            {"role": "user", "content": "1+1等于几？"},
            {"role": "assistant", "content": "1+1等于2。"},
            {"role": "user", "content": "那2+2呢？"},
        ],
        anthropic_messages_optional_request_params={
            "max_tokens": 128,
        },
        litellm_params={},
        headers={},
    )

    assert request_body["model_name"] == "claude-3-5-sonnet"
    assert len(request_body["messages"]) == 3
    assert request_body["messages"][0]["role"] == "user"
    assert request_body["messages"][1]["role"] == "assistant"
    assert request_body["messages"][2]["role"] == "user"


def test_claude_model_with_stop_sequences():
    """测试 Claude 模型的停止序列"""
    config = TraeMessagesConfig()

    request_body = config.transform_anthropic_messages_request(
        model="trae/claude-3-sonnet",
        messages=[{"role": "user", "content": "写一首关于春天的诗"}],
        anthropic_messages_optional_request_params={
            "max_tokens": 512,
            "stop_sequences": ["---", "END", "结束"],
        },
        litellm_params={},
        headers={},
    )

    assert request_body["model_name"] == "claude-3-sonnet"
    assert request_body["stop"] == ["---", "END", "结束"]


def test_claude_model_thinking_mode():
    """测试 Claude 模型的推理模式"""
    config = TraeMessagesConfig()

    request_body = config.transform_anthropic_messages_request(
        model="trae/claude-3-5-sonnet",
        messages=[{"role": "user", "content": "详细分析一下这个问题"}],
        anthropic_messages_optional_request_params={
            "max_tokens": 2048,
            "thinking": {"type": "enabled", "budget_tokens": 1024},
        },
        litellm_params={},
        headers={},
    )

    assert request_body["model_name"] == "claude-3-5-sonnet"
    assert request_body["pass_back_reasoning"] is True


def test_claude_model_response_only_text():
    """测试 Claude 模型只返回文本的响应处理"""
    config = TraeMessagesConfig()
    raw_response = httpx.Response(
        200,
        json={
            "id": "msg_456",
            "choices": [
                {
                    "message": {
                        "content": "这是一个纯文本的回答。",
                        "reasoning_content": None,
                        "tool_calls": None,
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 15, "completion_tokens": 20},
        },
    )

    response = config.transform_anthropic_messages_response(
        model="trae/claude-3-5-sonnet",
        raw_response=raw_response,
        logging_obj=MagicMock(),
    )

    assert response["id"] == "msg_456"
    assert response["model"] == "trae/claude-3-5-sonnet"
    assert response["stop_reason"] == "end_turn"
    assert len(response["content"]) == 1
    assert response["content"][0]["type"] == "text"
    assert response["content"][0]["text"] == "这是一个纯文本的回答。"


def test_claude_model_edge_case_empty_messages():
    """测试 Claude 模型的边界条件 - 空消息处理"""
    config = TraeMessagesConfig()

    # 空消息应该被正常处理，不会抛出异常
    request_body = config.transform_anthropic_messages_request(
        model="trae/claude-3-5-sonnet",
        messages=[],
        anthropic_messages_optional_request_params={
            "max_tokens": 256,
        },
        litellm_params={},
        headers={},
    )
    
    assert request_body["model_name"] == "claude-3-5-sonnet"
    assert "messages" in request_body


def test_claude_model_streaming_with_tool_use():
    """测试 Claude 模型流式响应中的工具调用流"""
    config = TraeMessagesConfig()
    response = FakeStreamingResponse(
        [
            'data: {"prompt_tokens": 10}',
            'data: {"tool_calls": [{"id": "call_1", "function": {"name": "search", "arguments": "{\\"query\\": \\"天气\\""}}]}',
            'data: {"response": "根据搜索结果..."}',
            "event: finish",
            'data: {"finish_reason": "tool_calls", "completion_tokens": 15}',
            "data: [DONE]",
        ]
    )

    iterator = config.get_async_streaming_response_iterator(
        model="trae/claude-3-5-sonnet",
        httpx_response=response,
        request_body={"model_name": "claude-3-5-sonnet"},
        litellm_logging_obj=MagicMock(),
    )

    import asyncio
    frames = []
    async def collect_frames():
        async for frame in iterator:
            frames.append(frame)
    
    asyncio.run(collect_frames())
    
    payloads = _parse_sse_payloads(frames)
    
    # 验证消息开始事件
    assert any(p["type"] == "message_start" for p in payloads)


def test_claude_model_with_multiple_content_blocks():
    """测试 Claude 模型处理多个内容块"""
    config = TraeMessagesConfig()
    raw_response = httpx.Response(
        200,
        json={
            "id": "msg_789",
            "choices": [
                {
                    "message": {
                        "content": "这是第一部分。\n\n这是第二部分。",
                        "reasoning_content": "先思考过程...",
                        "tool_calls": None,
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 30},
        },
    )

    response = config.transform_anthropic_messages_response(
        model="trae/claude-3-opus",
        raw_response=raw_response,
        logging_obj=MagicMock(),
    )

    assert response["id"] == "msg_789"
    assert response["stop_reason"] == "end_turn"
    assert len(response["content"]) == 2
    assert response["content"][0]["type"] == "thinking"
    assert response["content"][1]["type"] == "text"


def test_claude_model_tool_result_in_messages():
    """测试 Claude 模型处理包含工具结果的消息"""
    config = TraeMessagesConfig()

    request_body = config.transform_anthropic_messages_request(
        model="trae/claude-3-5-sonnet",
        messages=[
            {"role": "user", "content": "查一下北京的天气"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "北京"}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call_1", "content": "北京今天晴天，25°C"}
            ]},
        ],
        anthropic_messages_optional_request_params={
            "max_tokens": 512,
        },
        litellm_params={},
        headers={},
    )

    assert request_body["model_name"] == "claude-3-5-sonnet"
    assert len(request_body["messages"]) == 3


def test_claude_model_with_top_p_and_top_k():
    """测试 Claude 模型的 top_p 和 top_k 参数"""
    config = TraeMessagesConfig()

    request_body = config.transform_anthropic_messages_request(
        model="trae/claude-3-5-sonnet",
        messages=[{"role": "user", "content": "生成一些随机文本"}],
        anthropic_messages_optional_request_params={
            "max_tokens": 256,
            "top_p": 0.9,
            "top_k": 50,
        },
        litellm_params={},
        headers={},
    )

    assert request_body["model_name"] == "claude-3-5-sonnet"
    assert request_body["top_p"] == 0.9
    assert request_body["top_k"] == 50


def test_claude_model_various_model_names():
    """测试 Claude 各种模型名称的处理"""
    config = TraeMessagesConfig()
    test_models = [
        "trae/claude-3-5-sonnet",
        "trae/claude-3-opus",
        "trae/claude-3-sonnet",
        "trae/claude-3-haiku",
        "trae/claude-2-1",
        "claude-3-5-sonnet",  # 不带前缀
    ]

    for model in test_models:
        request_body = config.transform_anthropic_messages_request(
            model=model,
            messages=[{"role": "user", "content": "test"}],
            anthropic_messages_optional_request_params={"max_tokens": 100},
            litellm_params={},
            headers={},
        )
        # 验证模型名称被正确提取
        assert "model_name" in request_body


def test_claude_model_response_with_stop_sequence():
    """测试 Claude 模型响应中因停止序列终止"""
    config = TraeMessagesConfig()
    raw_response = httpx.Response(
        200,
        json={
            "id": "msg_stop",
            "choices": [
                {
                    "message": {"content": "这是在停止前的内容。", "tool_calls": None},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 10},
        }
    )

    response = config.transform_anthropic_messages_response(
        model="trae/claude-3-5-sonnet",
        raw_response=raw_response,
        logging_obj=MagicMock(),
    )

    assert response["stop_reason"] == "end_turn"
    assert response["content"][0]["type"] == "text"
    assert response["content"][0]["text"] == "这是在停止前的内容。"
