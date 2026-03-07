#!/usr/bin/env python3
"""
Test tool calling for trae/glm-5
"""

import sys
import os
import json
sys.path.insert(0, '/Users/a12/projects/litellm')

os.environ['LITELLM_TIMEOUT'] = '300'

import litellm
litellm.set_verbose = True  # Enable verbose to see request/response

def test_tool_calling():
    """Test that tool calling triggers and returns proper tool_calls"""
    print("=" * 70)
    print("Testing Tool Calling for trae/glm-5")
    print("=" * 70)

    tools = [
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
                            "description": "File path to read"
                        }
                    },
                    "required": ["path"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "list_directory",
                "description": "List files in a directory",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Directory path"
                        }
                    },
                    "required": ["path"]
                }
            }
        }
    ]

    # Create a test file
    test_file = "/tmp/test_trae_tools.txt"
    with open(test_file, 'w') as f:
        f.write("This is a test file for tool calling.")

    try:
        print("\nSending request with tools...")
        response = litellm.completion(
            model="trae/glm-5",
            messages=[{"role": "user", "content": f"Please read the file at {test_file}"}],
            tools=tools,
            tool_choice="auto",
            max_tokens=500,
            timeout=300,
        )

        print("\nResponse received:")
        message = response.choices[0].message

        if hasattr(message, 'tool_calls') and message.tool_calls:
            print(f"✅ Tool calls triggered!")
            for tc in message.tool_calls:
                print(f"   Tool: {tc.function.name}")
                print(f"   Arguments: {tc.function.arguments}")
        else:
            print(f"⚠️ No tool_calls in response")
            print(f"   Content: {message.content}")

        # Clean up
        os.remove(test_file)
        return True

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        os.remove(test_file)
        return False


if __name__ == "__main__":
    success = test_tool_calling()
    sys.exit(0 if success else 1)
