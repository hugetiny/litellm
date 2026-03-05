#!/usr/bin/env python3
"""
完整测试 Trae 三种 API 格式支持
- Chat Completions API (/v1/chat/completions)
- Anthropic Messages API (/v1/messages)
- OpenAI Responses API (/v1/responses)
"""

import sys
import json
sys.path.insert(0, '/Users/a12/projects/litellm')


def test_chat_config():
    """测试 TraeChatConfig - OpenAI Chat Completions 格式"""
    print("=" * 70)
    print("测试 1/3: TraeChatConfig (Chat Completions API)")
    print("=" * 70)

    # 1. 导入测试
    print("\n1.1 测试导入...")
    try:
        from litellm import TraeChatConfig
        from litellm.llms.trae.chat import TraeChat, get_trae_api_base
        print("   ✓ TraeChatConfig, TraeChat, get_trae_api_base 导入成功")
    except Exception as e:
        print(f"   ✗ 导入失败: {e}")
        return False

    # 2. 实例化测试
    print("\n1.2 测试实例化...")
    try:
        config = TraeChatConfig()
        print(f"   ✓ TraeChatConfig 实例化成功: {type(config).__name__}")
    except Exception as e:
        print(f"   ✗ 实例化失败: {e}")
        return False

    # 3. 获取支持的参数
    print("\n1.3 测试 get_supported_openai_params...")
    try:
        params = config.get_supported_openai_params('glm-5')
        print(f"   ✓ 支持 {len(params)} 个参数")
        print(f"     参数: {params[:10]}...")  # 只显示前10个
    except Exception as e:
        print(f"   ✗ 获取参数失败: {e}")
        return False

    # 4. 参数映射测试
    print("\n1.4 测试 map_openai_params...")
    try:
        non_default_params = {
            "temperature": 0.7,
            "max_tokens": 100,
            "top_p": 0.9,
        }
        optional_params = {}
        result = config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model="glm-5",
            drop_params=False
        )
        print(f"   ✓ 参数映射成功")
        print(f"     输入: {non_default_params}")
        print(f"     输出: {result}")
    except Exception as e:
        print(f"   ✗ 参数映射失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 5. 请求转换测试
    print("\n1.5 测试 transform_request...")
    try:
        from litellm.types.router import GenericLiteLLMParams
        from litellm.types.llms.openai import AllMessageValues

        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello!"}
        ]
        optional_params = {
            "temperature": 0.7,
            "max_tokens": 100,
            "pass_back_reasoning": True
        }
        litellm_params = GenericLiteLLMParams()
        headers = {}

        request_body = config.transform_request(
            model="trae/glm-5",
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers
        )
        print(f"   ✓ 请求转换成功")
        print(f"     model_name: {request_body.get('model_name')}")
        print(f"     messages: {len(request_body.get('messages', []))} 条")
        print(f"     pass_back_reasoning: {request_body.get('pass_back_reasoning')}")
    except Exception as e:
        print(f"   ✗ 请求转换失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 6. 环境验证测试
    print("\n1.6 测试 validate_environment...")
    try:
        headers = {}
        messages = [{"role": "user", "content": "Hello"}]
        optional_params = {}
        litellm_params = GenericLiteLLMParams()

        result_headers, api_base = config.validate_environment(
            headers=headers,
            model="glm-5",
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params
        )
        print(f"   ✓ 环境验证成功")
        print(f"     Content-Type: {result_headers.get('Content-Type')}")
        print(f"     api_base: {api_base}")
    except Exception as e:
        print(f"   ✗ 环境验证失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    print("\n   ✓ Chat Completions API 测试通过!")
    return True


def test_messages_config():
    """测试 TraeMessagesConfig - Anthropic Messages 格式"""
    print("\n" + "=" * 70)
    print("测试 2/3: TraeMessagesConfig (Anthropic Messages API)")
    print("=" * 70)

    # 1. 导入测试
    print("\n2.1 测试导入...")
    try:
        from litellm.llms.trae.messages.transformation import TraeMessagesConfig
        print("   ✓ TraeMessagesConfig 导入成功")
    except Exception as e:
        print(f"   ✗ 导入失败: {e}")
        return False

    # 2. 实例化测试
    print("\n2.2 测试实例化...")
    try:
        config = TraeMessagesConfig()
        print(f"   ✓ TraeMessagesConfig 实例化成功")
    except Exception as e:
        print(f"   ✗ 实例化失败: {e}")
        return False

    # 3. 获取支持的参数
    print("\n2.3 测试 get_supported_anthropic_messages_params...")
    try:
        params = config.get_supported_anthropic_messages_params('glm-5')
        print(f"   ✓ 支持 {len(params)} 个参数: {params}")
    except Exception as e:
        print(f"   ✗ 获取参数失败: {e}")
        return False

    # 4. 环境验证测试
    print("\n2.4 测试 validate_anthropic_messages_environment...")
    try:
        headers = {"Authorization": "Bearer test-token"}
        messages = [{"role": "user", "content": "Hello"}]
        optional_params = {"max_tokens": 100}
        litellm_params = {}

        result_headers, api_base = config.validate_anthropic_messages_environment(
            headers=headers,
            model="glm-5",
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params
        )
        print(f"   ✓ 环境验证成功")
        print(f"     Content-Type: {result_headers.get('Content-Type')}")
        print(f"     Accept: {result_headers.get('Accept')}")
    except Exception as e:
        print(f"   ✗ 环境验证失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 5. URL 获取测试
    print("\n2.5 测试 get_complete_url...")
    try:
        url = config.get_complete_url(
            api_base="https://trae-api-cn.mchost.guru",
            api_key="test-key",
            model="glm-5",
            optional_params={},
            litellm_params={}
        )
        print(f"   ✓ URL 获取成功: {url}")
    except Exception as e:
        print(f"   ✗ URL 获取失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 6. 请求转换测试
    print("\n2.6 测试 transform_anthropic_messages_request...")
    try:
        from litellm.types.router import GenericLiteLLMParams

        messages = [
            {"role": "user", "content": "Hello, who are you?"}
        ]
        optional_params = {
            "max_tokens": 100,
            "temperature": 0.7,
            "system": "You are a helpful assistant."
        }
        litellm_params = GenericLiteLLMParams()
        headers = {}

        request_body = config.transform_anthropic_messages_request(
            model="trae/glm-5",
            messages=messages,
            anthropic_messages_optional_request_params=optional_params,
            litellm_params=litellm_params,
            headers=headers
        )
        print(f"   ✓ 请求转换成功")
        print(f"     model_name: {request_body.get('model_name')}")
        print(f"     messages: {len(request_body.get('messages', []))} 条")
        print(f"     max_tokens: {request_body.get('max_tokens')}")
        print(f"     system: {request_body.get('system')}")
    except Exception as e:
        print(f"   ✗ 请求转换失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 7. ProviderConfigManager 注册测试
    print("\n2.7 测试 ProviderConfigManager 注册...")
    try:
        from litellm.utils import ProviderConfigManager
        from litellm.types.utils import LlmProviders

        result = ProviderConfigManager.get_provider_anthropic_messages_config(
            model='glm-5',
            provider=LlmProviders.TRAE
        )
        if result is not None:
            print(f"   ✓ ProviderConfigManager 返回: {type(result).__name__}")
        else:
            print("   ✗ ProviderConfigManager 返回 None")
            return False
    except Exception as e:
        print(f"   ✗ ProviderConfigManager 调用失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    print("\n   ✓ Anthropic Messages API 测试通过!")
    return True


def test_responses_config():
    """测试 TraeResponsesAPIConfig - OpenAI Responses 格式"""
    print("\n" + "=" * 70)
    print("测试 3/3: TraeResponsesAPIConfig (OpenAI Responses API)")
    print("=" * 70)

    # 1. 导入测试
    print("\n3.1 测试导入...")
    try:
        from litellm import TraeResponsesAPIConfig
        from litellm.types.utils import LlmProviders
        print("   ✓ TraeResponsesAPIConfig, LlmProviders 导入成功")
    except Exception as e:
        print(f"   ✗ 导入失败: {e}")
        return False

    # 2. 实例化测试
    print("\n3.2 测试实例化...")
    try:
        config = TraeResponsesAPIConfig()
        print(f"   ✓ TraeResponsesAPIConfig 实例化成功")
    except Exception as e:
        print(f"   ✗ 实例化失败: {e}")
        return False

    # 3. provider 属性测试
    print("\n3.3 测试 custom_llm_provider 属性...")
    try:
        provider = config.custom_llm_provider
        print(f"   ✓ provider: {provider}")
        if provider != LlmProviders.TRAE:
            print(f"   ✗ provider 应该是 TRAE, 实际是 {provider}")
            return False
    except Exception as e:
        print(f"   ✗ 获取 provider 失败: {e}")
        return False

    # 4. 获取支持的参数
    print("\n3.4 测试 get_supported_openai_params...")
    try:
        params = config.get_supported_openai_params('glm-5')
        print(f"   ✓ 支持 {len(params)} 个参数")
        print(f"     前10个: {params[:10]}...")
    except Exception as e:
        print(f"   ✗ 获取参数失败: {e}")
        return False

    # 5. 参数映射测试
    print("\n3.5 测试 map_openai_params...")
    try:
        from litellm.types.llms.openai import ResponsesAPIOptionalRequestParams

        optional_params = ResponsesAPIOptionalRequestParams(
            temperature=0.7,
            max_output_tokens=100,
            top_p=0.9
        )
        result = config.map_openai_params(
            response_api_optional_params=optional_params,
            model="glm-5",
            drop_params=False
        )
        print(f"   ✓ 参数映射成功")
        print(f"     结果: {result}")
    except Exception as e:
        print(f"   ✗ 参数映射失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 6. URL 获取测试
    print("\n3.6 测试 get_complete_url...")
    try:
        url = config.get_complete_url(
            api_base="https://trae-api-cn.mchost.guru",
            litellm_params={}
        )
        print(f"   ✓ URL 获取成功: {url}")
    except Exception as e:
        print(f"   ✗ URL 获取失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 7. 环境验证测试
    print("\n3.7 测试 validate_environment...")
    try:
        from litellm.types.router import GenericLiteLLMParams

        headers = {}
        litellm_params = GenericLiteLLMParams()

        result_headers = config.validate_environment(
            headers=headers,
            model="glm-5",
            litellm_params=litellm_params
        )
        print(f"   ✓ 环境验证成功")
        print(f"     Content-Type: {result_headers.get('Content-Type')}")
    except Exception as e:
        print(f"   ✗ 环境验证失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 8. 请求转换测试
    print("\n3.8 测试 transform_responses_api_request...")
    try:
        from litellm.types.llms.openai import ResponseInputParam

        # 测试字符串输入
        input_text = "What is the capital of France?"
        optional_params = {
            "temperature": 0.7,
            "max_output_tokens": 100
        }
        litellm_params = GenericLiteLLMParams()
        headers = {}

        request_body = config.transform_responses_api_request(
            model="trae/glm-5",
            input=input_text,
            response_api_optional_request_params=optional_params,
            litellm_params=litellm_params,
            headers=headers
        )
        print(f"   ✓ 请求转换成功 (字符串输入)")
        print(f"     model_name: {request_body.get('model_name')}")
        print(f"     messages: {len(request_body.get('messages', []))} 条")
        print(f"     pass_back_reasoning: {request_body.get('pass_back_reasoning')}")
    except Exception as e:
        print(f"   ✗ 请求转换失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 9. ProviderConfigManager 注册测试
    print("\n3.9 测试 ProviderConfigManager 注册...")
    try:
        from litellm.utils import ProviderConfigManager

        result = ProviderConfigManager.get_provider_responses_api_config(
            provider=LlmProviders.TRAE,
            model="glm-5"
        )
        if result is not None:
            print(f"   ✓ ProviderConfigManager 返回: {type(result).__name__}")
        else:
            print("   ✗ ProviderConfigManager 返回 None")
            return False
    except Exception as e:
        print(f"   ✗ ProviderConfigManager 调用失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    print("\n   ✓ OpenAI Responses API 测试通过!")
    return True


def test_end_to_end():
    """端到端集成测试"""
    print("\n" + "=" * 70)
    print("测试: 端到端集成测试")
    print("=" * 70)

    print("\n测试通过 ProviderConfigManager 获取所有配置...")
    try:
        from litellm.utils import ProviderConfigManager
        from litellm.types.utils import LlmProviders

        # Chat Config
        chat_config = ProviderConfigManager.get_provider_chat_config(
            model="glm-5",
            provider=LlmProviders.TRAE
        )
        print(f"   ✓ Chat Config: {type(chat_config).__name__ if chat_config else 'None'}")

        # Messages Config
        messages_config = ProviderConfigManager.get_provider_anthropic_messages_config(
            model="glm-5",
            provider=LlmProviders.TRAE
        )
        print(f"   ✓ Messages Config: {type(messages_config).__name__ if messages_config else 'None'}")

        # Responses Config
        responses_config = ProviderConfigManager.get_provider_responses_api_config(
            provider=LlmProviders.TRAE,
            model="glm-5"
        )
        print(f"   ✓ Responses Config: {type(responses_config).__name__ if responses_config else 'None'}")

        if chat_config and messages_config and responses_config:
            print("\n   ✓ 所有配置都正确注册!")
            return True
        else:
            print("\n   ✗ 部分配置未注册")
            return False

    except Exception as e:
        print(f"   ✗ 端到端测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("Trae 多格式 API 支持完整测试")
    print("=" * 70)

    results = []

    # 运行所有测试
    results.append(("Chat Completions API", test_chat_config()))
    results.append(("Anthropic Messages API", test_messages_config()))
    results.append(("OpenAI Responses API", test_responses_config()))
    results.append(("端到端集成测试", test_end_to_end()))

    # 汇总结果
    print("\n" + "=" * 70)
    print("测试结果汇总")
    print("=" * 70)

    all_passed = True
    for name, passed in results:
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"  {status}: {name}")
        if not passed:
            all_passed = False

    print("=" * 70)

    if all_passed:
        print("🎉 所有测试通过!")
        sys.exit(0)
    else:
        print("❌ 部分测试失败")
        sys.exit(1)
