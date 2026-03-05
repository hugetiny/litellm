#!/usr/bin/env python3
import sys
sys.path.insert(0, '/Users/a12/projects/litellm')
import litellm

print("=" * 60)
print("测试 1: trae/glm-5")
print("=" * 60)
try:
    resp = litellm.completion(
        model="trae/glm-5",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=30
    )
    print(f"✅ 成功 | Model: {resp.model}")
    print(f"   Content: {resp.choices[0].message.content[:80]}...")
except Exception as e:
    print(f"❌ 失败: {e}")

print()
print("=" * 60)
print("测试 2: anthropic/trae/glm-5")
print("=" * 60)
try:
    resp = litellm.completion(
        model="anthropic/trae/glm-5",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=30
    )
    print(f"✅ 成功 | Model: {resp.model}")
    print(f"   Content: {resp.choices[0].message.content[:80]}...")
except Exception as e:
    print(f"❌ 失败: {e}")

print()
print("=" * 60)
print("测试完成")
print("=" * 60)
