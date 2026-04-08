import json
from typing import Any, cast

from litellm.llms.sider.chat.transformation import (
    SIDER_CLAUDE_TOTAL_PROMPT_WORD_LIMIT,
    SIDER_CLAUDE_USER_INPUT_WORD_LIMIT,
    SIDER_EMPTY_TOOL_RESULT_PLACEHOLDER,
    SiderChatConfig,
    SiderStreamingHandler,
    build_prompt_from_messages,
    parse_tool_calls_from_text,
)


def test_build_prompt_from_messages_preserves_latest_user_intent_when_trimming():
    huge_user_message = ("prefix " * 7000) + "FINAL USER REQUEST: fix sider output"

    prompt, system = build_prompt_from_messages(
        [{"role": "user", "content": huge_user_message}]
    )

    assert system is None
    assert "FINAL USER REQUEST: fix sider output" in prompt
    assert len(prompt) <= 39_000


def test_build_prompt_from_messages_preserves_start_and_end_of_latest_user_turn():
    huge_user_message = (
        "PRIMARY USER REQUEST: obey this instruction exactly.\n"
        + ("middle noise " * 5000)
        + "\nFINAL USER REQUEST: keep this too."
    )

    prompt, system = build_prompt_from_messages(
        [{"role": "user", "content": huge_user_message}]
    )

    assert system is None
    assert "PRIMARY USER REQUEST: obey this instruction exactly." in prompt
    assert "FINAL USER REQUEST: keep this too." in prompt
    assert len(prompt) <= 39_000


def test_build_prompt_from_messages_adds_continuation_cue_for_tool_result_follow_up():
    prompt, system = build_prompt_from_messages(
        [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_local_1",
                        "name": "Read",
                        "input": {"file_path": "/tmp/example.txt"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_local_1",
                        "content": "README summary from tool result",
                    }
                ],
            },
        ]
    )

    assert system is None
    assert "Tool: [Tool result (toolu_local_1)]: README summary from tool result" in prompt
    assert "Human: Continue the assistant response using the tool result above." in prompt


def test_build_prompt_from_messages_filters_noisy_tool_transcript_lines():
    prompt, system = build_prompt_from_messages(
        [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_local_1",
                        "name": "Read",
                        "input": {"file_path": "/tmp/example.txt", "offset": 1},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_local_1",
                        "content": (
                            "Read 28 files (ctrl+o to expand)\n"
                            "(No output)\n"
                            "Actual README summary from tool result"
                        ),
                    }
                ],
            },
        ]
    )

    assert system is None
    assert "Actual README summary from tool result" in prompt
    assert "ctrl+o to expand" not in prompt
    assert "(No output)" not in prompt
    assert "Assistant: [Tool call: Read(file_path=\"/tmp/example.txt\", offset=1)]" in prompt


def test_build_prompt_from_messages_filters_noisy_tool_result_text_blocks():
    prompt, system = build_prompt_from_messages(
        [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_local_1",
                        "name": "Read",
                        "input": {"file_path": "/tmp/example.txt"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_local_1",
                        "content": [
                            {"type": "text", "text": "Read 28 files (ctrl+o to expand)"},
                            {"type": "text", "text": "(No output)"},
                            {"type": "text", "text": "Actual list block result"},
                        ],
                    }
                ],
            },
        ]
    )

    assert system is None
    assert "Actual list block result" in prompt
    assert "ctrl+o to expand" not in prompt
    assert "(No output)" not in prompt


def test_build_prompt_from_messages_ignores_non_dict_nested_tool_result_blocks():
    prompt, system = build_prompt_from_messages(
        [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_local_1",
                        "name": "Read",
                        "input": {"file_path": "/tmp/example.txt"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_local_1",
                        "content": [
                            "unexpected-string-block",
                            {"type": "text", "text": "Actual list block result"},
                        ],
                    }
                ],
            },
        ]
    )

    assert system is None
    assert "Actual list block result" in prompt


def test_build_prompt_from_messages_filters_claude_code_transcript_meta_from_assistant_turns():
    prompt, system = build_prompt_from_messages(
        [
            {
                "role": "assistant",
                "content": (
                    "⏺ Entered plan mode\n"
                    "Claude is now exploring and designing an implementation approach.\n"
                    "⎿ (No output)\n"
                    "⎿ Invalid tool parameters\n"
                    "⏺ Bash(cd apps/web && pnpm build 2>&1 | tail -40)\n"
                    "Real assistant answer"
                ),
            },
            {"role": "user", "content": "Continue"},
        ]
    )

    assert system is None
    assert "Real assistant answer" in prompt
    assert "Entered plan mode" not in prompt
    assert "Invalid tool parameters" not in prompt
    assert "Bash(cd apps/web" not in prompt


def test_convert_openai_input_to_sider_uses_tool_result_for_user_input_text():
    config = SiderChatConfig()
    payload = config.convert_openai_input_to_sider(
        model="claude-sonnet-4-6-latest",
        messages=cast(
            Any,
            [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_local_1",
                            "name": "Read",
                            "input": {"file_path": "/tmp/example.txt"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_local_1",
                            "content": "README summary from tool result",
                        }
                    ],
                },
            ],
        ),
        optional_params={},
    )

    assert payload["multi_content"][0]["user_input_text"] == (
        "Continue the assistant response using this tool result:\n"
        "README summary from tool result"
    )


def test_convert_openai_input_to_sider_uses_tool_message_for_user_input_text():
    config = SiderChatConfig()
    payload = config.convert_openai_input_to_sider(
        model="claude-sonnet-4-6-latest",
        messages=cast(
            Any,
            [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "toolu_local_1",
                            "type": "function",
                            "function": {
                                "name": "Read",
                                "arguments": '{"file_path": "/tmp/example.txt"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "toolu_local_1",
                    "content": "README summary from tool result",
                },
            ],
        ),
        optional_params={},
    )

    assert payload["multi_content"][0]["user_input_text"] == (
        "Continue the assistant response using this tool result:\n"
        "README summary from tool result"
    )


def test_convert_openai_input_to_sider_preserves_start_and_end_of_long_user_input_text():
    config = SiderChatConfig()
    long_user_message = (
        "PRIMARY USER REQUEST: obey this instruction exactly.\n"
        + ("middle noise " * 1200)
        + "\nFINAL USER REQUEST: keep this too."
    )

    payload = config.convert_openai_input_to_sider(
        model="claude-sonnet-4-6-latest",
        messages=cast(
            Any,
            [
                {
                    "role": "user",
                    "content": long_user_message,
                }
            ],
        ),
        optional_params={},
    )

    user_input_text = payload["multi_content"][0]["user_input_text"]

    assert "PRIMARY USER REQUEST: obey this instruction exactly." in user_input_text
    assert "FINAL USER REQUEST: keep this too." in user_input_text
    assert len(user_input_text) <= 8_000


def test_convert_openai_input_to_sider_enables_requested_thinking_mode():
    config = SiderChatConfig()

    payload = config.convert_openai_input_to_sider(
        model="claude-sonnet-4-6-latest",
        messages=cast(
            Any,
            [
                {
                    "role": "user",
                    "content": "Reply with the exact text: anthropic proxy ok",
                }
            ],
        ),
        optional_params={
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "thinking_level": "high",
            "thinkingLevel": "high",
            "reasoning_effort": "high",
        },
    )

    assert payload["think_mode"]["enable"] is True


def test_convert_openai_input_to_sider_prefers_last_text_block_for_user_input_text():
    config = SiderChatConfig()

    payload = config.convert_openai_input_to_sider(
        model="claude-sonnet-4-6-latest",
        messages=cast(
            Any,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Large internal context block"},
                        {
                            "type": "text",
                            "text": "Reply with the exact text: anthropic proxy ok",
                        },
                    ],
                }
            ],
        ),
        optional_params={},
    )

    assert payload["multi_content"][0]["user_input_text"] == (
        "Reply with the exact text: anthropic proxy ok"
    )


def test_convert_openai_input_to_sider_replaces_noisy_empty_tool_result_follow_up():
    config = SiderChatConfig()

    payload = config.convert_openai_input_to_sider(
        model="claude-sonnet-4-6-latest",
        messages=cast(
            Any,
            [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "toolu_local_1",
                            "type": "function",
                            "function": {
                                "name": "Read",
                                "arguments": '{"file_path": "/tmp/example.txt"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "toolu_local_1",
                    "content": (
                        "Read 28 files (ctrl+o to expand)\n"
                        "(No output)\n"
                        "Searched for 20 patterns, read 22 files"
                    ),
                },
            ],
        ),
        optional_params={},
    )

    optimized_prompt = payload["multi_content"][0]["text"]
    user_input_text = payload["multi_content"][0]["user_input_text"]

    assert "ctrl+o to expand" not in optimized_prompt
    assert "Searched for 20 patterns, read 22 files" not in optimized_prompt
    assert user_input_text == (
        "Continue the assistant response using this tool result:\n"
        f"{SIDER_EMPTY_TOOL_RESULT_PLACEHOLDER}"
    )


def test_convert_openai_input_to_sider_replaces_list_based_noisy_empty_tool_result_follow_up():
    config = SiderChatConfig()

    payload = config.convert_openai_input_to_sider(
        model="claude-sonnet-4-6-latest",
        messages=cast(
            Any,
            [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_local_1",
                            "name": "Read",
                            "input": {"file_path": "/tmp/example.txt"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_local_1",
                            "content": [
                                {"type": "text", "text": "Read 28 files (ctrl+o to expand)"},
                                {"type": "text", "text": "(No output)"},
                                {
                                    "type": "text",
                                    "text": "Searched for 20 patterns, read 22 files",
                                },
                            ],
                        }
                    ],
                },
            ],
        ),
        optional_params={},
    )

    optimized_prompt = payload["multi_content"][0]["text"]
    user_input_text = payload["multi_content"][0]["user_input_text"]

    assert "ctrl+o to expand" not in optimized_prompt
    assert "Searched for 20 patterns, read 22 files" not in optimized_prompt
    assert user_input_text == (
        "Continue the assistant response using this tool result:\n"
        f"{SIDER_EMPTY_TOOL_RESULT_PLACEHOLDER}"
    )


def test_convert_openai_input_to_sider_uses_sanitized_tool_result_text_blocks_for_user_input_text():
    config = SiderChatConfig()

    payload = config.convert_openai_input_to_sider(
        model="claude-sonnet-4-6-latest",
        messages=cast(
            Any,
            [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_local_1",
                            "name": "Read",
                            "input": {"file_path": "/tmp/example.txt"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_local_1",
                            "content": [
                                {"type": "text", "text": "Read 28 files (ctrl+o to expand)"},
                                {"type": "text", "text": "(No output)"},
                                {"type": "text", "text": "Actual list block result"},
                            ],
                        }
                    ],
                },
            ],
        ),
        optional_params={},
    )

    optimized_prompt = payload["multi_content"][0]["text"]
    user_input_text = payload["multi_content"][0]["user_input_text"]

    assert "ctrl+o to expand" not in optimized_prompt
    assert "(No output)" not in optimized_prompt
    assert user_input_text == (
        "Continue the assistant response using this tool result:\n"
        "Actual list block result"
    )


def test_convert_openai_input_to_sider_replaces_claude_code_transcript_only_tool_result_follow_up():
    config = SiderChatConfig()

    payload = config.convert_openai_input_to_sider(
        model="claude-sonnet-4-6-latest",
        messages=cast(
            Any,
            [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "toolu_local_1",
                            "type": "function",
                            "function": {
                                "name": "Read",
                                "arguments": '{"file_path": "/tmp/example.txt"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "toolu_local_1",
                    "content": (
                        "⏺ Entered plan mode\n"
                        "Claude is now exploring and designing an implementation approach.\n"
                        "⎿ (No output)\n"
                        "⎿ Invalid tool parameters\n"
                        "⏺ Bash(cd apps/web && pnpm build 2>&1 | tail -40)\n"
                        "⎿ Cancelled: parallel tool call Bash(cat apps/web/src/lib/api.ts) errored\n"
                        "Searched for 2 patterns, read 6 files, listed 3 directories (ctrl+o to expand)"
                    ),
                },
            ],
        ),
        optional_params={},
    )

    optimized_prompt = payload["multi_content"][0]["text"]
    user_input_text = payload["multi_content"][0]["user_input_text"]

    assert "Entered plan mode" not in optimized_prompt
    assert "Invalid tool parameters" not in optimized_prompt
    assert "Bash(cd apps/web" not in optimized_prompt
    assert "Searched for 2 patterns" not in optimized_prompt
    assert user_input_text == (
        "Continue the assistant response using this tool result:\n"
        f"{SIDER_EMPTY_TOOL_RESULT_PLACEHOLDER}"
    )


def test_convert_openai_input_to_sider_preserves_latest_request_with_large_tool_schemas():
    config = SiderChatConfig()
    tools = []
    for index in range(18):
        tools.append(
            {
                "name": f"Tool{index}",
                "description": "Verbose tool description. " * 80,
                "input_schema": {
                    "type": "object",
                    "properties": {
                        f"field{field_index}": {
                            "type": "string",
                            "description": "Nested field description. " * 30,
                        }
                        for field_index in range(8)
                    },
                    "required": ["field0", "field1", "field2"],
                },
            }
        )

    payload = config.convert_openai_input_to_sider(
        model="claude-sonnet-4-6-latest",
        messages=cast(
            Any,
            [
                {
                    "role": "user",
                    "content": "Reply with the exact text: anthropic proxy ok",
                }
            ],
        ),
        optional_params={"tools": tools},
    )

    optimized_prompt = payload["multi_content"][0]["text"]

    assert "Reply with the exact text: anthropic proxy ok" in optimized_prompt
    assert len(optimized_prompt) <= 44_000


def test_convert_openai_input_to_sider_caps_word_dense_prompt_before_sider_limit():
    config = SiderChatConfig()
    dense_user_message = "\n".join(
        f"file_{index} = value_{index} # comment {index}"
        for index in range(5000)
    )

    payload = config.convert_openai_input_to_sider(
        model="claude-sonnet-4-6-latest",
        messages=cast(
            Any,
            [
                {
                    "role": "user",
                    "content": dense_user_message,
                }
            ],
        ),
        optional_params={},
    )

    optimized_prompt = payload["multi_content"][0]["text"]

    assert "file_0 = value_0 # comment 0" in optimized_prompt
    assert "file_4999 = value_4999 # comment 4999" in optimized_prompt
    assert len(optimized_prompt.split()) <= SIDER_CLAUDE_TOTAL_PROMPT_WORD_LIMIT


def test_convert_openai_input_to_sider_caps_dense_tool_result_follow_up_before_sider_limit():
    config = SiderChatConfig()
    dense_tool_result = "\n".join(
        f"match_{index} path=/repo/file_{index}.py value_{index}"
        for index in range(4500)
    )

    payload = config.convert_openai_input_to_sider(
        model="claude-sonnet-4-6-latest",
        messages=cast(
            Any,
            [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "toolu_local_1",
                            "type": "function",
                            "function": {
                                "name": "Read",
                                "arguments": '{"file_path": "/tmp/example.txt"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "toolu_local_1",
                    "content": dense_tool_result,
                },
            ],
        ),
        optional_params={},
    )

    optimized_prompt = payload["multi_content"][0]["text"]
    user_input_text = payload["multi_content"][0]["user_input_text"]

    assert "match_0 path=/repo/file_0.py value_0" in optimized_prompt
    assert "match_4499 path=/repo/file_4499.py value_4499" in optimized_prompt
    assert len(optimized_prompt.split()) <= SIDER_CLAUDE_TOTAL_PROMPT_WORD_LIMIT
    assert user_input_text.startswith(
        "Continue the assistant response using this tool result:\n"
    )
    assert "match_4499 path=/repo/file_4499.py value_4499" in user_input_text
    assert len(user_input_text.split()) <= SIDER_CLAUDE_USER_INPUT_WORD_LIMIT


def test_parse_tool_calls_from_text_accepts_trailing_brace_noise():
    clean_text, tool_calls = parse_tool_calls_from_text(
        '<tool_call>{"name":"glob","arguments":{"pattern":"**/config.yaml"}}}</tool_call>'
    )

    assert clean_text == ""
    assert len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == "glob"
    assert tool_calls[0]["function"]["arguments"] == '{"pattern": "**/config.yaml"}'


def test_sider_streaming_handler_emits_tool_call_argument_deltas():
    tool_call_text = (
        '<tool_call>{"name":"TodoWrite","arguments":{"todos":[{"id":1,'
        '"title":"Inspect sider provider","status":"not-started"}]}}</tool_call>'
    )
    sse_chunks = iter(
        [
            (
                "data: "
                + json.dumps({"data": {"type": "text", "text": tool_call_text}})
            ).encode(),
            b"data: [DONE]",
        ]
    )

    handler = SiderStreamingHandler(
        streaming_response=sse_chunks,
        sync_stream=True,
        tools=[
            {
                "name": "TodoWrite",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "todos": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "integer"},
                                    "title": {"type": "string"},
                                    "status": {
                                        "type": "string",
                                        "enum": [
                                            "not-started",
                                            "in-progress",
                                            "completed",
                                        ],
                                    },
                                },
                                "required": ["id", "title", "status"],
                            },
                        }
                    },
                    "required": ["todos"],
                },
            }
        ],
    )

    emitted_chunks = list(handler)
    first_tool_use = cast(Any, emitted_chunks[0].get("tool_use"))
    second_tool_use = cast(Any, emitted_chunks[1].get("tool_use"))

    assert first_tool_use["function"]["name"] == "TodoWrite"
    assert first_tool_use["function"]["arguments"] == ""
    assert second_tool_use["function"]["arguments"].startswith('{"todos":')
    assert emitted_chunks[-1]["finish_reason"] == "tool_calls"
    assert emitted_chunks[-1].get("tool_use") is None
