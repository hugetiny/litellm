#!/usr/bin/env python3
"""
测试 Trae GLM-5 Provider 是否配置成功
"""

import sys
sys.path.insert(0, '/Users/a12/projects/litellm')

import litellm

def test_provider_config():
    """测试 Provider 配置"""
    print("=" * 70)
    print("测试 Trae GLM-5 Provider 配置")
    print("=" * 70)
    print()

    # 1. 测试 trae provider 是否能被导入
    print("1. 测试 trae provider 导入...")
    try:
        from litellm.llms.trae.chat import TraeChat
        print("   ✓ TraeChat 导入成功")
    except Exception as e:
        print(f"   ✗ 导入失败: {e}")
        return False

    # 2. 测试 litellm 中是否能访问
    print("2. 测试 litellm 是否能识别 trae 模型...")
    try:
        # 检查模型列表
        models = litellm.model_list or []
        trae_models = [m for m in models if 'trae' in str(m).lower()]
        if trae_models:
            print(f"   ✓ 找到 trae 模型: {trae_models}")
        else:
            print("   ⚠ 在 litellm.model_list 中未找到 trae 模型")
    except Exception as e:
        print(f"   ✗ 检查失败: {e}")

    # 3. 测试凭证提取
    print("3. 测试 Trae 凭证提取...")
    try:
        from litellm.llms.trae.token_extractor import extract_credentials, TraeNotInstalledError, TraeNotLoggedInError
        try:
            creds = extract_credentials()
            print(f"   ✓ 凭证提取成功")
            print(f"     Host: {creds.host}")
            token = getattr(creds, 'ide_token', None) or getattr(creds, 'access_token', None)
            print(f"     Token: {token[:30]}..." if token else "     Token: None")
        except TraeNotInstalledError:
            print("   ✗ Trae IDE 未安装")
            return False
        except TraeNotLoggedInError:
            print("   ✗ Trae IDE 未登录，请先登录 Trae")
            return False
    except Exception as e:
        print(f"   ✗ 凭证提取失败: {e}")
        return False

    # 4. 测试 Provider 注册
    print("4. 测试 Provider 注册...")
    try:
        from litellm.types.utils import LlmProviders
        if hasattr(LlmProviders, 'TRAE'):
            print(f"   ✓ LlmProviders.TRAE 已定义: {LlmProviders.TRAE.value}")
        else:
            print("   ✗ LlmProviders.TRAE 未定义")
            return False
    except Exception as e:
        print(f"   ✗ 检查失败: {e}")
        return False

    # 5. 测试模型映射
    print("5. 测试 trae/glm-5 模型映射...")
    try:
        from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
        provider, model_name, _, _ = get_llm_provider("trae/glm-5")
        print(f"   ✓ 模型映射: trae/glm-5 -> provider={provider}, model={model_name}")
    except Exception as e:
        print(f"   ✗ 模型映射失败: {e}")
        return False

    print()
    print("=" * 70)
    print("配置测试完成")
    print("=" * 70)
    return True


def test_api_call():
    """测试 API 调用"""
    print()
    print("=" * 70)
    print("测试 API 调用 (需要有效的 Trae Token)")
    print("=" * 70)
    print()

    print("尝试调用 trae/glm-5 API...")
    try:
        response = litellm.completion(
            model="trae/glm-5",
            messages=[{"role": "user", "content": "Hello, who are you?"}],
            max_tokens=50,
            request_timeout=30
        )

        print("✓ API 调用成功")
        print(f"  Model: {response.model}")
        print(f"  Content: {response.choices[0].message.content[:100]}...")
        return True

    except Exception as e:
        print(f"✗ API 调用失败: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_anthropic_format():
    """测试 Anthropic 格式调用"""
    print()
    print("=" * 70)
    print("测试 Anthropic 格式调用 trae/glm-5")
    print("=" * 70)
    print()

    print("尝试使用 anthropic 方式调用 trae/glm-5...")
    try:
        # Anthropic 格式通过 litellm 的 anthropic 路由
        response = litellm.completion(
            model="anthropic/trae/glm-5",  # 或者尝试其他 anthropic 格式
            messages=[{"role": "user", "content": "Hello, who are you?"}],
            max_tokens=50,
            request_timeout=30
        )

        print("✓ Anthropic 格式调用成功")
        print(f"  Model: {response.model}")
        print(f"  Content: {response.choices[0].message.content[:100]}...")
        return True

    except Exception as e:
        print(f"✗ Anthropic 格式调用失败: {type(e).__name__}: {e}")
        # 不打印堆栈，因为可能是预期的失败
        return False


if __name__ == "__main__":
    success = test_provider_config()

    if success:
        test_api_call()
        test_anthropic_format()
        print("\n✓ 配置测试通过")
    else:
        print("\n✗ 配置测试失败，请检查 Trae IDE 是否安装和登录")
        sys.exit(1)
