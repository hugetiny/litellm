#!/usr/bin/env python3
"""
测试 Kimi Coding Provider 是否配置成功
"""

import sys
sys.path.insert(0, '/Users/a12/projects/litellm')

import litellm
from litellm.llms.kimi_coding.chat.transformation import KimiCodingChatConfig, load_kimi_coding_token

def test_provider_config():
    """测试 Provider 配置"""
    print("=" * 70)
    print("测试 Kimi Coding Provider 配置")
    print("=" * 70)
    print()
    
    # 1. 测试配置类是否能被导入
    print("1. 测试配置类导入...")
    try:
        config = KimiCodingChatConfig()
        print("   ✓ KimiCodingChatConfig 导入成功")
    except Exception as e:
        print(f"   ✗ 导入失败: {e}")
        return False
    
    # 2. 测试 litellm 中是否能访问
    print("2. 测试 litellm 中是否能访问...")
    try:
        if hasattr(litellm, 'KimiCodingChatConfig'):
            print("   ✓ litellm.KimiCodingChatConfig 可访问")
        else:
            print("   ✗ litellm.KimiCodingChatConfig 不可访问")
            return False
    except Exception as e:
        print(f"   ✗ 访问失败: {e}")
        return False
    
    # 3. 测试获取 API base 和 key
    print("3. 测试获取 API base 和 key...")
    try:
        api_base, api_key = config._get_openai_compatible_provider_info(None, None)
        print(f"   API Base: {api_base}")
        if api_key:
            print(f"   API Key: {api_key[:20]}...")
        else:
            print("   API Key: 未找到 (需要先运行 kimi login)")
    except Exception as e:
        print(f"   ✗ 获取失败: {e}")
    
    # 4. 测试 token 加载
    print("4. 测试 token 加载...")
    try:
        token = load_kimi_coding_token()
        if token:
            print(f"   ✓ Token 加载成功: {token[:30]}...")
        else:
            print("   ⚠ Token 未找到，请先运行: kimi login")
    except Exception as e:
        print(f"   ✗ Token 加载失败: {e}")
    
    # 5. 测试支持的参数
    print("5. 测试支持的参数...")
    try:
        params = config.get_supported_openai_params("kimi-for-coding")
        print(f"   ✓ 支持参数: {', '.join(params[:10])}...")
    except Exception as e:
        print(f"   ✗ 获取失败: {e}")
    
    # 6. 测试 Provider 注册
    print("6. 测试 Provider 注册...")
    try:
        from litellm.types.utils import LlmProviders
        if hasattr(LlmProviders, 'KIMI_CODING'):
            print(f"   ✓ LlmProviders.KIMI_CODING 已定义: {LlmProviders.KIMI_CODING.value}")
        else:
            print("   ✗ LlmProviders.KIMI_CODING 未定义")
            return False
    except Exception as e:
        print(f"   ✗ 检查失败: {e}")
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
    print("测试 API 调用 (需要有效的 Token)")
    print("=" * 70)
    print()
    
    # 检查是否有 token
    token = load_kimi_coding_token()
    if not token:
        print("⚠ 未找到 OAuth Token，请先运行: kimi login")
        print("跳过 API 调用测试")
        return
    
    print("尝试调用 API...")
    try:
        import litellm
        
        # 使用 litellm 调用
        response = litellm.completion(
            model="kimi_coding/kimi-for-coding",
            messages=[{"role": "user", "content": "你好"}],
            max_tokens=50
        )
        
        print("✓ API 调用成功")
        print(f"  响应: {response}")
        
    except Exception as e:
        print(f"✗ API 调用失败: {e}")
        import traceback
        traceback.print_exc()


def print_usage_examples():
    """打印使用示例"""
    print()
    print("=" * 70)
    print("使用示例")
    print("=" * 70)
    print()
    print("方式1: 使用 litellm.completion")
    print("-" * 70)
    print('''
import litellm

response = litellm.completion(
    model="kimi_coding/kimi-for-coding",
    messages=[{"role": "user", "content": "你好"}],
    api_key="your_oauth_token"  # 可选，默认从 ~/.kimi/credentials/kimi-code.json 读取
)
''')
    
    print()
    print("方式2: 使用 OpenAI SDK 风格")
    print("-" * 70)
    print('''
from litellm import completion

response = completion(
    model="kimi_coding/kimi-for-coding",
    messages=[{"role": "user", "content": "你好"}],
    thinking=True  # 启用思考模式
)
''')
    
    print()
    print("方式3: 使用 LiteLLM Proxy")
    print("-" * 70)
    print('''
# 在 config.yaml 中配置
model_list:
  - model_name: kimi-for-coding
    litellm_params:
      model: kimi_coding/kimi-for-coding
''')


if __name__ == "__main__":
    success = test_provider_config()
    
    if success:
        test_api_call()
        print_usage_examples()
    else:
        print("\n✗ 配置测试失败，请检查修改是否正确")
        sys.exit(1)
