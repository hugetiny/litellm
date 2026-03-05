#!/usr/bin/env python3
import sys
sys.path.insert(0, '/Users/a12/projects/litellm')

import litellm
import json

print("=" * 70)
print("测试 trae/glm-5")
print("=" * 70)

try:
    print("\n1. 测试标准调用 trae/glm-5...")
    response = litellm.completion(
        model="trae/glm-5",
        messages=[{"role": "user", "content": "Hello, who are you?"}],
        max_tokens=50,
        request_timeout=30
    )
    print(f"   ✓ 调用成功!")
    print(f"   Model: {response.model}")
    print(f"   Content: {response.choices[0].message.content[:100]}...")
except Exception as e:
    print(f"   ✗ 失败: {type(e).__name__}: {e}")

print("\n" + "=" * 70)
print("测试 anthropic/trae/glm-5")
print("=" * 70)

try:
    print("\n2. 测试 anthropic 格式调用...")
    response = litellm.completion(
        model="anthropic/trae/glm-5",
        messages=[{"role": "user", "content": "Hello, who are you?"}],
        max_tokens=50,
        request_timeout=30
    )
    print(f"   ✓ 调用成功!")
    print(f"   Model: {response.model}")
    print(f"   Content: {response.choices[0].message.content[:100]}...")
except Exception as e:
    print(f"   ✗ 失败: {type(e).__name__}: {e}")

print("\n" + "=" * 70)
print("测试完成")
print("=" * 70)
