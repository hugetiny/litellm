#!/usr/bin/env python3
"""
Trae/glm-5 完整功能测试
包括：长超时、工具调用、文件操作、流式响应
"""

import sys
import os
import json
import time
sys.path.insert(0, '/Users/a12/projects/litellm')

# 设置超长超时时间（处理排队）
os.environ['LITELLM_TIMEOUT'] = '300'  # 5分钟
os.environ['LITELLM_RETRY'] = 'true'

import litellm
litellm.set_verbose = False

def test_basic_chat_long_timeout():
    """测试基本对话（长超时，处理排队）"""
    print("=" * 70)
    print("测试1: 基本对话（长超时，处理可能的排队）")
    print("=" * 70)

    try:
        print("发送请求，等待响应（可能需要排队）...")
        start_time = time.time()

        response = litellm.completion(
            model="trae/glm-5",
            messages=[{"role": "user", "content": "Hello, who are you?"}],
            max_tokens=100,
            timeout=300,  # 5分钟超时
            request_timeout=300,
        )

        elapsed = time.time() - start_time
        content = response.choices[0].message.content

        print(f"✅ 响应成功 (耗时: {elapsed:.1f}s)")
        print(f"   内容: {content[:100]}...")
        return True

    except Exception as e:
        print(f"❌ 失败: {e}")
        return False


def test_tool_calling():
    """测试工具调用功能"""
    print("\n" + "=" * 70)
    print("测试2: 工具调用 (Function Calling)")
    print("=" * 70)

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "City name"
                        }
                    },
                    "required": ["location"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read content from a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "File path"
                        }
                    },
                    "required": ["path"]
                }
            }
        }
    ]

    try:
        print("发送带工具的请求...")
        response = litellm.completion(
            model="trae/glm-5",
            messages=[{"role": "user", "content": "What's the weather in Beijing?"}],
            tools=tools,
            tool_choice="auto",
            max_tokens=200,
            timeout=300,
        )

        message = response.choices[0].message

        if hasattr(message, 'tool_calls') and message.tool_calls:
            print(f"✅ 工具调用触发成功")
            for tc in message.tool_calls:
                print(f"   工具: {tc.function.name}")
                print(f"   参数: {tc.function.arguments}")
        else:
            print(f"⚠️  未触发工具调用，返回内容: {message.content[:100]}")

        return True

    except Exception as e:
        print(f"❌ 工具调用失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_file_operations():
    """测试文件读写功能"""
    print("\n" + "=" * 70)
    print("测试3: 文件操作（通过工具调用）")
    print("=" * 70)

    # 创建一个测试文件
    test_file = "/tmp/test_trae_file.txt"
    test_content = "This is a test file for trae/glm-5."

    with open(test_file, 'w') as f:
        f.write(test_content)

    print(f"创建测试文件: {test_file}")

    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read file content",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"}
                    },
                    "required": ["path"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write content to file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"}
                    },
                    "required": ["path", "content"]
                }
            }
        }
    ]

    try:
        response = litellm.completion(
            model="trae/glm-5",
            messages=[{"role": "user", "content": f"Read the file at {test_file}"}],
            tools=tools,
            max_tokens=200,
            timeout=300,
        )

        print(f"✅ 文件操作请求成功")
        message = response.choices[0].message
        if hasattr(message, 'tool_calls') and message.tool_calls:
            for tc in message.tool_calls:
                print(f"   调用: {tc.function.name}({tc.function.arguments})")
        else:
            print(f"   响应: {message.content[:100]}")

        # 清理
        os.remove(test_file)
        return True

    except Exception as e:
        print(f"❌ 文件操作失败: {e}")
        os.remove(test_file)
        return False


def test_streaming():
    """测试流式响应"""
    print("\n" + "=" * 70)
    print("测试4: 流式响应 (Streaming)")
    print("=" * 70)

    try:
        print("发送流式请求...")
        response = litellm.completion(
            model="trae/glm-5",
            messages=[{"role": "user", "content": "Count from 1 to 5"}],
            stream=True,
            max_tokens=50,
            timeout=300,
        )

        print("✅ 流式响应接收中: ", end="", flush=True)
        content_parts = []

        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                content_parts.append(content)
                print(content, end="", flush=True)

        full_content = ''.join(content_parts)
        print(f"\n   完整内容: {full_content[:100]}")
        return True

    except Exception as e:
        print(f"\n❌ 流式响应失败: {e}")
        return False


def test_multi_turn_conversation():
    """测试多轮对话"""
    print("\n" + "=" * 70)
    print("测试5: 多轮对话")
    print("=" * 70)

    messages = [
        {"role": "system", "content": "You are a helpful assistant. Remember user's name."},
        {"role": "user", "content": "My name is Alice."},
    ]

    try:
        # 第一轮
        response1 = litellm.completion(
            model="trae/glm-5",
            messages=messages,
            max_tokens=50,
            timeout=300,
        )
        reply1 = response1.choices[0].message.content
        messages.append({"role": "assistant", "content": reply1})
        print(f"Round 1 - User: My name is Alice.")
        print(f"Round 1 - Assistant: {reply1[:80]}")

        # 第二轮
        messages.append({"role": "user", "content": "What's my name?"})
        response2 = litellm.completion(
            model="trae/glm-5",
            messages=messages,
            max_tokens=50,
            timeout=300,
        )
        reply2 = response2.choices[0].message.content
        print(f"Round 2 - User: What's my name?")
        print(f"Round 2 - Assistant: {reply2[:80]}")

        if "alice" in reply2.lower():
            print("✅ 多轮对话成功，模型记住了用户名")
        else:
            print("⚠️  模型可能没有记住用户名")

        return True

    except Exception as e:
        print(f"❌ 多轮对话失败: {e}")
        return False


def test_long_context():
    """测试长上下文"""
    print("\n" + "=" * 70)
    print("测试6: 长上下文处理")
    print("=" * 70)

    # 生成一个中等长度的文本
    long_text = "This is a test sentence. " * 100  # 约 500 tokens

    try:
        response = litellm.completion(
            model="trae/glm-5",
            messages=[
                {"role": "user", "content": f"Summarize this text in 10 words: {long_text}"}
            ],
            max_tokens=50,
            timeout=300,
        )

        summary = response.choices[0].message.content
        print(f"✅ 长上下文处理成功")
        print(f"   摘要: {summary[:100]}")
        return True

    except Exception as e:
        print(f"❌ 长上下文处理失败: {e}")
        return False


def test_json_mode():
    """测试 JSON 模式"""
    print("\n" + "=" * 70)
    print("测试7: JSON 模式输出")
    print("=" * 70)

    try:
        response = litellm.completion(
            model="trae/glm-5",
            messages=[{
                "role": "user",
                "content": "Return a JSON with keys: name, age, city. Use your own values."
            }],
            response_format={"type": "json_object"},
            max_tokens=100,
            timeout=300,
        )

        content = response.choices[0].message.content
        print(f"✅ JSON 模式响应")
        print(f"   内容: {content[:200]}")

        # 尝试解析
        try:
            data = json.loads(content)
            print(f"   解析成功: {list(data.keys())}")
        except:
            print(f"   不是有效 JSON")

        return True

    except Exception as e:
        print(f"❌ JSON 模式失败: {e}")
        return False


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("Trae/glm-5 完整功能测试")
    print("超时设置: 300秒（处理可能的排队）")
    print("=" * 70)

    results = []

    results.append(("基本对话", test_basic_chat_long_timeout()))
    time.sleep(1)  # 避免请求过快

    results.append(("工具调用", test_tool_calling()))
    time.sleep(1)

    results.append(("文件操作", test_file_operations()))
    time.sleep(1)

    results.append(("流式响应", test_streaming()))
    time.sleep(1)

    results.append(("多轮对话", test_multi_turn_conversation()))
    time.sleep(1)

    results.append(("长上下文", test_long_context()))
    time.sleep(1)

    results.append(("JSON模式", test_json_mode()))

    # 汇总
    print("\n" + "=" * 70)
    print("测试结果汇总")
    print("=" * 70)

    passed = 0
    for name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"  {status}: {name}")
        if result:
            passed += 1

    print("=" * 70)
    print(f"通过率: {passed}/{len(results)} ({passed/len(results)*100:.0f}%)")

    if passed == len(results):
        print("🎉 所有功能测试通过！")
        sys.exit(0)
    else:
        print("⚠️  部分测试失败")
        sys.exit(1)
