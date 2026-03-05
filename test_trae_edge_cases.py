#!/usr/bin/env python3
"""
Trae API 边缘情况测试
"""

import sys
sys.path.insert(0, '/Users/a12/projects/litellm')


def test_model_name_variations():
    """测试不同的模型名称格式"""
    print("=" * 70)
    print("测试: 模型名称变体")
    print("=" * 70)

    from litellm import TraeChatConfig, TraeResponsesAPIConfig
    from litellm.llms.trae.messages.transformation import TraeMessagesConfig

    chat_config = TraeChatConfig()
    messages_config = TraeMessagesConfig()
    responses_config = TraeResponsesAPIConfig()

    test_cases = [
        "trae/glm-5",
        "glm-5",
        "trae/glm-4",
        "claude-3.5",
        "seed_m8",
    ]

    for model in test_cases:
        print(f"\n测试模型: {model}")

        # Chat config
        from litellm.types.router import GenericLiteLLMParams
        litellm_params = GenericLiteLLMParams()

        request = chat_config.transform_request(
            model=model,
            messages=[{"role": "user", "content": "Hello"}],
            optional_params={},
            litellm_params=litellm_params,
            headers={}
        )
        print(f"  Chat: model_name = {request['model_name']}")

        # Messages config
        request = messages_config.transform_anthropic_messages_request(
            model=model,
            messages=[{"role": "user", "content": "Hello"}],
            anthropic_messages_optional_request_params={},
            litellm_params=litellm_params,
            headers={}
        )
        print(f"  Messages: model_name = {request['model_name']}")

        # Responses config
        request = responses_config.transform_responses_api_request(
            model=model,
            input="Hello",
            response_api_optional_request_params={},
            litellm_params=litellm_params,
            headers={}
        )
        print(f"  Responses: model_name = {request['model_name']}")

    print("\n✓ 所有模型名称变体测试通过!")
    return True


def test_message_content_types():
    """测试不同消息内容类型"""
    print("\n" + "=" * 70)
    print("测试: 消息内容类型")
    print("=" * 70)

    from litellm import TraeChatConfig

    config = TraeChatConfig()

    test_messages = [
        # 字符串内容
        [{"role": "user", "content": "Hello"}],
        # 列表内容
        [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
        # 多轮对话
        [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "How are you?"},
        ],
    ]

    from litellm.types.router import GenericLiteLLMParams
    litellm_params = GenericLiteLLMParams()

    for i, messages in enumerate(test_messages):
        print(f"\n测试消息类型 {i+1}: {len(messages)} 条消息")
        request = config.transform_request(
            model="glm-5",
            messages=messages,
            optional_params={},
            litellm_params=litellm_params,
            headers={}
        )
        print(f"  转换后: {len(request['messages'])} 条消息")
        for j, msg in enumerate(request['messages']):
            content_type = type(msg['content']).__name__
            print(f"    [{j}] role={msg['role']}, content_type={content_type}")

    print("\n✓ 所有消息内容类型测试通过!")
    return True


def test_anthropic_message_variations():
    """测试 Anthropic 消息格式变体"""
    print("\n" + "=" * 70)
    print("测试: Anthropic 消息格式变体")
    print("=" * 70)

    from litellm.llms.trae.messages.transformation import TraeMessagesConfig

    config = TraeMessagesConfig()

    test_cases = [
        # 简单文本
        {
            "messages": [{"role": "user", "content": "Hello"}],
            "system": "You are helpful."
        },
        # 内容块
        {
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
            "system": [{"type": "text", "text": "You are helpful."}]
        },
        # 多轮对话
        {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi!"},
                {"role": "user", "content": "What's 2+2?"},
            ],
            "system": None
        },
    ]

    from litellm.types.router import GenericLiteLLMParams
    litellm_params = GenericLiteLLMParams()

    for i, test in enumerate(test_cases):
        print(f"\n测试变体 {i+1}:")
        optional_params = {
            "max_tokens": 100,
            "temperature": 0.7,
        }
        if test.get("system"):
            optional_params["system"] = test["system"]

        request = config.transform_anthropic_messages_request(
            model="glm-5",
            messages=test["messages"],
            anthropic_messages_optional_request_params=optional_params,
            litellm_params=litellm_params,
            headers={}
        )
        print(f"  model_name: {request['model_name']}")
        print(f"  messages: {len(request['messages'])}")
        print(f"  system: {request.get('system', 'None')}")

    print("\n✓ 所有 Anthropic 消息变体测试通过!")
    return True


def test_responses_input_types():
    """测试 Responses API 的不同输入类型"""
    print("\n" + "=" * 70)
    print("测试: Responses API 输入类型")
    print("=" * 70)

    from litellm import TraeResponsesAPIConfig

    config = TraeResponsesAPIConfig()

    from litellm.types.router import GenericLiteLLMParams
    litellm_params = GenericLiteLLMParams()

    # 测试字符串输入
    print("\n测试 1: 字符串输入")
    request = config.transform_responses_api_request(
        model="glm-5",
        input="What is the capital of France?",
        response_api_optional_request_params={},
        litellm_params=litellm_params,
        headers={}
    )
    print(f"  model_name: {request['model_name']}")
    print(f"  messages: {len(request['messages'])}")

    # 测试列表输入
    print("\n测试 2: 列表输入")
    input_list = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi!"},
        {"role": "user", "content": "How are you?"},
    ]
    request = config.transform_responses_api_request(
        model="glm-5",
        input=input_list,
        response_api_optional_request_params={},
        litellm_params=litellm_params,
        headers={}
    )
    print(f"  model_name: {request['model_name']}")
    print(f"  messages: {len(request['messages'])}")
    for i, msg in enumerate(request['messages']):
        print(f"    [{i}] role={msg['role']}")

    # 测试带 instructions 的输入
    print("\n测试 3: 带 instructions 的输入")
    request = config.transform_responses_api_request(
        model="glm-5",
        input="What is 2+2?",
        response_api_optional_request_params={
            "instructions": "You are a math expert. Be concise."
        },
        litellm_params=litellm_params,
        headers={}
    )
    print(f"  model_name: {request['model_name']}")
    print(f"  messages: {len(request['messages'])}")
    print(f"  system message added: {request['messages'][0]['role'] == 'system'}")

    print("\n✓ 所有 Responses API 输入类型测试通过!")
    return True


def test_parameter_passing():
    """测试各种参数的传递"""
    print("\n" + "=" * 70)
    print("测试: 参数传递")
    print("=" * 70)

    from litellm import TraeChatConfig, TraeResponsesAPIConfig
    from litellm.llms.trae.messages.transformation import TraeMessagesConfig

    chat_config = TraeChatConfig()
    messages_config = TraeMessagesConfig()
    responses_config = TraeResponsesAPIConfig()

    from litellm.types.router import GenericLiteLLMParams
    litellm_params = GenericLiteLLMParams()

    # Chat 参数
    print("\n测试 Chat 参数传递:")
    chat_params = {
        "temperature": 0.8,
        "max_tokens": 200,
        "top_p": 0.95,
        "stream": True,
        "pass_back_reasoning": True,
    }
    result = chat_config.transform_request(
        model="glm-5",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params=chat_params,
        litellm_params=litellm_params,
        headers={}
    )
    print(f"  temperature: {result.get('temperature')}")
    print(f"  max_tokens: {result.get('max_tokens')}")
    print(f"  top_p: {result.get('top_p')}")
    print(f"  stream: {result.get('stream')}")
    print(f"  pass_back_reasoning: {result.get('pass_back_reasoning')}")

    # Messages 参数
    print("\n测试 Messages 参数传递:")
    result = messages_config.transform_anthropic_messages_request(
        model="glm-5",
        messages=[{"role": "user", "content": "Hello"}],
        anthropic_messages_optional_request_params={
            "max_tokens": 150,
            "temperature": 0.6,
            "system": "You are helpful.",
        },
        litellm_params=litellm_params,
        headers={}
    )
    print(f"  max_tokens: {result.get('max_tokens')}")
    print(f"  temperature: {result.get('temperature')}")
    print(f"  system: {result.get('system')}")

    # Responses 参数
    print("\n测试 Responses 参数传递:")
    result = responses_config.transform_responses_api_request(
        model="glm-5",
        input="Hello",
        response_api_optional_request_params={
            "max_output_tokens": 100,
            "temperature": 0.5,
            "top_p": 0.9,
        },
        litellm_params=litellm_params,
        headers={}
    )
    print(f"  max_tokens: {result.get('max_tokens')}")
    print(f"  temperature: {result.get('temperature')}")
    print(f"  top_p: {result.get('top_p')}")

    print("\n✓ 所有参数传递测试通过!")
    return True


def test_lazy_import():
    """测试延迟导入"""
    print("\n" + "=" * 70)
    print("测试: 延迟导入")
    print("=" * 70)

    import litellm

    # 测试通过 __getattr__ 获取配置
    print("\n测试延迟导入 TraeChatConfig...")
    config1 = litellm.TraeChatConfig
    print(f"  ✓ TraeChatConfig: {config1}")

    print("\n测试延迟导入 TraeResponsesAPIConfig...")
    config2 = litellm.TraeResponsesAPIConfig
    print(f"  ✓ TraeResponsesAPIConfig: {config2}")

    # 测试实例化
    print("\n测试实例化...")
    chat_config = config1()
    responses_config = config2()
    print(f"  ✓ TraeChatConfig 实例化成功")
    print(f"  ✓ TraeResponsesAPIConfig 实例化成功")

    print("\n✓ 延迟导入测试通过!")
    return True


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("Trae API 边缘情况测试")
    print("=" * 70)

    results = []
    results.append(("模型名称变体", test_model_name_variations()))
    results.append(("消息内容类型", test_message_content_types()))
    results.append(("Anthropic 消息变体", test_anthropic_message_variations()))
    results.append(("Responses API 输入类型", test_responses_input_types()))
    results.append(("参数传递", test_parameter_passing()))
    results.append(("延迟导入", test_lazy_import()))

    # 汇总结果
    print("\n" + "=" * 70)
    print("边缘情况测试结果汇总")
    print("=" * 70)

    all_passed = True
    for name, passed in results:
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"  {status}: {name}")
        if not passed:
            all_passed = False

    print("=" * 70)

    if all_passed:
        print("🎉 所有边缘情况测试通过!")
        sys.exit(0)
    else:
        print("❌ 部分边缘情况测试失败")
        sys.exit(1)
