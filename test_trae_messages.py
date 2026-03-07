#!/usr/bin/env python3
"""
测试 Trae Anthropic Messages 格式支持
验证 TraeMessagesConfig 导出、ProviderConfigManager 注册和 API 调用
"""

import sys
sys.path.insert(0, '/Users/a12/projects/litellm')


def test_trae_messages_config():
    """测试 TraeMessagesConfig"""
    print("=" * 70)
    print("测试 TraeMessagesConfig")
    print("=" * 70)
    print()

    # 1. 测试从 litellm 直接导入 (新增测试)
    print("1. 测试从 litellm 直接导入 TraeMessagesConfig...")
    try:
        from litellm import TraeMessagesConfig
        print("   ✓ 从 litellm 直接导入 TraeMessagesConfig 成功")

        # 测试实例化
        config = TraeMessagesConfig()
        print(f"   ✓ TraeMessagesConfig 实例化成功: {config}")
    except ImportError as e:
        print(f"   ✗ 从 litellm 导入失败: {e}")
        return False
    except Exception as e:
        print(f"   ✗ 实例化失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 2. 测试从子模块导入
    print("2. 测试从子模块导入 TraeMessagesConfig...")
    try:
        from litellm.llms.trae.messages.transformation import TraeMessagesConfig as TMC
        print("   ✓ 从子模块导入 TraeMessagesConfig 成功")
    except Exception as e:
        print(f"   ✗ 从子模块导入失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 3. 测试获取支持的参数
    print("3. 测试 get_supported_anthropic_messages_params...")
    try:
        params = config.get_supported_anthropic_messages_params('glm-5')
        print(f"   ✓ 支持 {len(params)} 个参数: {params}")
    except Exception as e:
        print(f"   ✗ 获取参数失败: {e}")
        return False

    # 4. 测试请求转换
    print("4. 测试 transform_anthropic_messages_request...")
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
        print(f"     temperature: {request_body.get('temperature')}")
        print(f"     system: {request_body.get('system')}")
    except Exception as e:
        print(f"   ✗ 请求转换失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 5. 测试 ProviderConfigManager 注册
    print("5. 测试 ProviderConfigManager 注册...")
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

    print()
    print("=" * 70)
    print("所有测试通过!")
    print("=" * 70)
    return True


if __name__ == "__main__":
    success = test_trae_messages_config()
    if not success:
        sys.exit(1)
