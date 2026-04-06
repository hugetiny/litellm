import json
import uuid
from typing import Any, AsyncIterator, Dict, List, Literal, Optional, Tuple, Union, cast

import httpx

from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.base_llm.anthropic_messages.transformation import (
    BaseAnthropicMessagesConfig,
)
from litellm.types.llms.anthropic_messages.anthropic_response import (
    AnthropicMessagesResponse,
)
from litellm.types.router import GenericLiteLLMParams


class TraeMessagesConfig(BaseAnthropicMessagesConfig):
    """
    Trae Anthropic Messages API transformation.
    Converts Anthropic Messages format to Trae's native API format.
    """

    def __init__(self, app_type: str = "cn"):
        super().__init__()
        self._app_type = app_type
        self._credentials_manager = None
        self._cache_initialized = False
        self._v2_model_cache = {}

    @property
    def credentials_manager(self):
        if self._credentials_manager is None:
            from ..auth import CredentialsManager
            self._credentials_manager = CredentialsManager.get_instance(self._app_type)
        return self._credentials_manager

    def _get_trae_api_base(self, host=None):
        from ..chat import get_trae_api_base

        return get_trae_api_base(host)

    def _normalize_model_name(self, model: str) -> str:
        if model.startswith("trae/"):
            return model.split("/", 1)[1]
        if model.startswith("trae_intl/"):
            return model.split("/", 1)[1]
        return model

    def _stringify_value(self, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            text_parts = [self._stringify_value(item) for item in value]
            return "\n".join(part for part in text_parts if part)
        if isinstance(value, dict):
            block_type = value.get("type")
            if block_type == "text":
                return value.get("text", "")
            if block_type == "thinking":
                return value.get("thinking", "")
            return json.dumps(value, ensure_ascii=False)
        return str(value)

    def _convert_system_prompt(self, system_content: Any) -> Optional[str]:
        system_text = self._stringify_value(system_content).strip()
        return system_text or None

    def _serialize_non_text_block(self, block: Dict[str, Any]) -> str:
        block_type = block.get("type")
        if block_type == "image":
            source = block.get("source", {})
            if isinstance(source, dict):
                media_type = source.get("media_type") or source.get("type") or "image"
            else:
                media_type = "image"
            return f"[image:{media_type}]"
        if block_type == "tool_use":
            payload = {
                "id": block.get("id"),
                "name": block.get("name"),
                "input": block.get("input", {}),
            }
            return f"[tool_use]{json.dumps(payload, ensure_ascii=False)}"
        if block_type == "tool_result":
            payload = {
                "tool_use_id": block.get("tool_use_id"),
                "content": self._stringify_value(block.get("content")),
                "is_error": block.get("is_error", False),
            }
            return f"[tool_result]{json.dumps(payload, ensure_ascii=False)}"
        if block_type == "thinking":
            return block.get("thinking", "")
        if block_type == "redacted_thinking":
            return "[redacted_thinking]"
        return self._stringify_value(block)

    def _convert_message_content(self, content: Any) -> List[Dict[str, Any]]:
        """Convert message content to Trae object array format."""
        result: List[Dict[str, Any]] = []

        if isinstance(content, str):
            result.append({"type": "text", "text": content or " "})
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "text":
                        result.append({"type": "text", "text": block.get("text", "")})
                    else:
                        serialized_block = self._serialize_non_text_block(block)
                        if serialized_block:
                            result.append({"type": "text", "text": serialized_block})
                else:
                    text_value = self._stringify_value(block)
                    if text_value:
                        result.append({"type": "text", "text": text_value})
        else:
            result.append({"type": "text", "text": str(content) if content else " "})

        if not result:
            result = [{"type": "text", "text": " "}]

        return result

    def _convert_messages(self, messages: List[Dict]) -> Tuple[List[Dict], List[str]]:
        converted_messages: List[Dict[str, Any]] = []
        system_prompts: List[str] = []

        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")

            if role == "system":
                system_text = self._convert_system_prompt(content)
                if system_text:
                    system_prompts.append(system_text)
                continue

            converted_messages.append(
                {
                    "role": role,
                    "content": self._convert_message_content(content),
                }
            )

        return converted_messages, system_prompts

    def _convert_tools(self, tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        converted_tools: List[Dict[str, Any]] = []

        for tool in tools:
            if not isinstance(tool, dict):
                continue

            if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
                converted_tools.append(tool)
                continue

            name = tool.get("name")
            if not isinstance(name, str) or not name:
                continue

            function_tool: Dict[str, Any] = {
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool.get("description", ""),
                    "parameters": tool.get("input_schema")
                    or {"type": "object", "properties": {}},
                },
            }

            if "cache_control" in tool:
                function_tool["function"]["cache_control"] = tool["cache_control"]

            converted_tools.append(function_tool)

        return converted_tools

    def _convert_tool_choice(self, tool_choice: Any) -> Any:
        if not isinstance(tool_choice, dict):
            return tool_choice

        choice_type = tool_choice.get("type")
        if choice_type == "auto":
            return "auto"
        if choice_type == "any":
            return "required"
        if choice_type == "none":
            return "none"
        if choice_type == "tool":
            name = tool_choice.get("name")
            if isinstance(name, str) and name:
                return {
                    "type": "function",
                    "function": {"name": name},
                }
        return tool_choice

    def _map_stop_reason(
        self, stop_reason: Optional[str]
    ) -> Literal["end_turn", "max_tokens", "stop_sequence", "tool_use"]:
        mapping: Dict[str, Literal["end_turn", "max_tokens", "stop_sequence", "tool_use"]] = {
            "stop": "end_turn",
            "end_turn": "end_turn",
            "length": "max_tokens",
            "max_tokens": "max_tokens",
            "tool_calls": "tool_use",
            "tool_use": "tool_use",
            "stop_sequence": "stop_sequence",
        }
        return mapping.get(stop_reason or "", "end_turn")

    def _extract_response_payload(self, trae_data: Dict[str, Any]) -> Dict[str, Any]:
        if isinstance(trae_data.get("choices"), list) and len(trae_data["choices"]) > 0:
            choice = trae_data["choices"][0] or {}
            if isinstance(choice.get("message"), dict):
                return choice["message"]
            if isinstance(choice.get("delta"), dict):
                return choice["delta"]
        if isinstance(trae_data.get("message"), dict):
            return trae_data["message"]
        return trae_data

    def _convert_tool_calls_to_content(
        self, tool_calls: Optional[List[Dict[str, Any]]]
    ) -> List[Dict[str, Any]]:
        anthropic_content: List[Dict[str, Any]] = []
        for tool_call in tool_calls or []:
            if not isinstance(tool_call, dict):
                continue
            function = tool_call.get("function", {})
            if not isinstance(function, dict):
                function = {}
            raw_arguments = function.get("arguments", {})
            if isinstance(raw_arguments, str):
                try:
                    parsed_arguments = json.loads(raw_arguments)
                except json.JSONDecodeError:
                    parsed_arguments = {"raw": raw_arguments}
            elif isinstance(raw_arguments, dict):
                parsed_arguments = raw_arguments
            else:
                parsed_arguments = {"value": raw_arguments}

            anthropic_content.append(
                {
                    "type": "tool_use",
                    "id": tool_call.get("id") or f"toolu_{uuid.uuid4().hex}",
                    "name": function.get("name"),
                    "input": parsed_arguments,
                }
            )
        return anthropic_content

    def _format_sse_event(self, event_name: str, data: Dict[str, Any]) -> str:
        return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    def _build_message_start_event(
        self, message_id: str, model: str, input_tokens: int
    ) -> str:
        return self._format_sse_event(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": message_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": input_tokens,
                        "output_tokens": 0,
                    },
                },
            },
        )

    def _start_content_block_event(
        self, index: int, block: Dict[str, Any]
    ) -> str:
        return self._format_sse_event(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": index,
                "content_block": block,
            },
        )

    def _delta_content_block_event(
        self, index: int, delta: Dict[str, Any]
    ) -> str:
        return self._format_sse_event(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": index,
                "delta": delta,
            },
        )

    def _stop_content_block_event(self, index: int) -> str:
        return self._format_sse_event(
            "content_block_stop",
            {
                "type": "content_block_stop",
                "index": index,
            },
        )

    def _build_message_delta_event(
        self,
        stop_reason: Optional[str],
        stop_sequence: Optional[str],
        input_tokens: int,
        output_tokens: int,
    ) -> str:
        return self._format_sse_event(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {
                    "stop_reason": self._map_stop_reason(stop_reason),
                    "stop_sequence": stop_sequence,
                },
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                },
            },
        )

    def _build_message_stop_event(self) -> str:
        return self._format_sse_event(
            "message_stop",
            {"type": "message_stop"},
        )

    def _extract_usage(self, data: Dict[str, Any]) -> Dict[str, int]:
        usage = data.get("usage", {})
        if not isinstance(usage, dict):
            usage = {}

        input_tokens = usage.get("prompt_tokens")
        output_tokens = usage.get("completion_tokens")

        if input_tokens is None:
            input_tokens = data.get("prompt_tokens", usage.get("input_tokens", 0))
        if output_tokens is None:
            output_tokens = data.get("completion_tokens", usage.get("output_tokens", 0))

        return {
            "input_tokens": int(input_tokens or 0),
            "output_tokens": int(output_tokens or 0),
        }

    def _get_stream_tool_calls(self, data: Dict[str, Any]) -> Any:
        tool_calls = data.get("tool_calls")
        if tool_calls is None and isinstance(data.get("message"), dict):
            tool_calls = data["message"].get("tool_calls")
        if tool_calls is None and isinstance(data.get("delta"), dict):
            tool_calls = data["delta"].get("tool_calls")
        return tool_calls

    def _ensure_stream_block(
        self,
        state: Dict[str, Any],
        target_type: str,
    ) -> List[str]:
        events: List[str] = []
        if (
            state["current_block_index"] is not None
            and state["current_block_type"] != target_type
        ):
            events.append(self._stop_content_block_event(state["current_block_index"]))
            state["current_block_index"] = None
            state["current_block_type"] = None

        if state["current_block_index"] is None:
            state["current_block_index"] = state["next_block_index"]
            state["next_block_index"] += 1
            state["current_block_type"] = target_type
            current_block_index = cast(int, state["current_block_index"])
            initial_block = {"type": "text", "text": ""}
            if target_type == "thinking":
                initial_block = {"type": "thinking", "thinking": ""}
            events.append(
                self._start_content_block_event(
                    current_block_index, initial_block
                )
            )

        return events

    def _emit_stream_tool_blocks(
        self,
        state: Dict[str, Any],
        tool_calls: Any,
    ) -> List[str]:
        events: List[str] = []
        converted_tool_calls = self._convert_tool_calls_to_content(tool_calls)
        for tool_block in converted_tool_calls:
            if state["current_block_index"] is not None:
                events.append(
                    self._stop_content_block_event(state["current_block_index"])
                )
                state["current_block_index"] = None
                state["current_block_type"] = None
            tool_block_index = state["next_block_index"]
            state["next_block_index"] += 1
            events.append(self._start_content_block_event(tool_block_index, tool_block))
            events.append(self._stop_content_block_event(tool_block_index))
        return events

    def _finalize_stream_events(
        self,
        state: Dict[str, Any],
        stop_reason: Optional[str],
        stop_sequence: Optional[str],
    ) -> List[str]:
        events: List[str] = []
        if state["current_block_index"] is not None:
            events.append(self._stop_content_block_event(state["current_block_index"]))
            state["current_block_index"] = None
            state["current_block_type"] = None
        events.append(
            self._build_message_delta_event(
                stop_reason=stop_reason,
                stop_sequence=stop_sequence,
                input_tokens=state["usage"]["input_tokens"],
                output_tokens=state["usage"]["output_tokens"],
            )
        )
        events.append(self._build_message_stop_event())
        state["finished"] = True
        return events

    async def _stream_anthropic_messages(
        self,
        model: str,
        httpx_response: httpx.Response,
    ) -> AsyncIterator[str]:
        state: Dict[str, Any] = {
            "message_id": f"msg_{uuid.uuid4().hex}",
            "usage": {"input_tokens": 0, "output_tokens": 0},
            "message_started": False,
            "current_block_index": None,
            "current_block_type": None,
            "next_block_index": 0,
            "event_name": None,
            "finished": False,
        }

        async for line in httpx_response.aiter_lines():
            if not line:
                continue

            if line.startswith("event: "):
                state["event_name"] = line[7:].strip()
                continue

            if not line.startswith("data: "):
                continue

            data_str = line[6:]
            if data_str == "[DONE]":
                break

            try:
                data = json.loads(data_str)
            except json.JSONDecodeError:
                state["event_name"] = None
                continue

            chunk_usage = self._extract_usage(data)
            state["usage"]["input_tokens"] = max(
                state["usage"]["input_tokens"], chunk_usage["input_tokens"]
            )
            state["usage"]["output_tokens"] = max(
                state["usage"]["output_tokens"], chunk_usage["output_tokens"]
            )

            if not state["message_started"]:
                yield self._build_message_start_event(
                    message_id=state["message_id"],
                    model=model,
                    input_tokens=state["usage"]["input_tokens"],
                )
                state["message_started"] = True

            reasoning_content = data.get("reasoning_content", "")
            if reasoning_content:
                for event in self._ensure_stream_block(state, "thinking"):
                    yield event
                yield self._delta_content_block_event(
                    state["current_block_index"],
                    {
                        "type": "thinking_delta",
                        "thinking": reasoning_content,
                    },
                )

            content_text = data.get("response") or data.get("content") or data.get(
                "text", ""
            )
            if content_text:
                for event in self._ensure_stream_block(state, "text"):
                    yield event
                yield self._delta_content_block_event(
                    state["current_block_index"],
                    {
                        "type": "text_delta",
                        "text": content_text,
                    },
                )

            for event in self._emit_stream_tool_blocks(
                state, self._get_stream_tool_calls(data)
            ):
                yield event

            finish_reason = data.get("finish_reason")
            if state["event_name"] == "finish" or finish_reason is not None:
                for event in self._finalize_stream_events(
                    state,
                    stop_reason=finish_reason,
                    stop_sequence=data.get("stop_sequence"),
                ):
                    yield event
                break

            state["event_name"] = None

        if not state["message_started"]:
            yield self._build_message_start_event(
                message_id=state["message_id"],
                model=model,
                input_tokens=state["usage"]["input_tokens"],
            )

        if not state["finished"]:
            for event in self._finalize_stream_events(
                state,
                stop_reason=None,
                stop_sequence=None,
            ):
                yield event

    def get_supported_anthropic_messages_params(self, model: str) -> list:
        """Return list of supported anthropic messages parameters."""
        return [
            "messages",
            "model",
            "system",
            "max_tokens",
            "stop_sequences",
            "temperature",
            "top_p",
            "top_k",
            "tools",
            "tool_choice",
            "thinking",
            "context_management",
            "stream",
        ]

    def validate_anthropic_messages_environment(
        self,
        headers: dict,
        model: str,
        messages: List[Any],
        optional_params: dict,
        litellm_params: dict,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
    ) -> Tuple[dict, Optional[str]]:
        """Validate and prepare headers for Trae API."""
        import logging
        logger = logging.getLogger(__name__)
        logger.warning(f"=== TRAE VALIDATE ENV DEBUG ===")
        logger.warning(f"validate_anthropic_messages_environment called")
        logger.warning(f"Model: {model}")
        logger.warning(f"API Base: {api_base}")
        logger.warning(f"Credentials initialized: {self.credentials_manager._initialized if self.credentials_manager else 'None'}")
        
        # Initialize credentials if needed
        if not self.credentials_manager._initialized:
            try:
                logger.warning(f"Initializing credentials...")
                self.credentials_manager.initialize()
                logger.warning(f"Credentials initialized successfully!")
            except Exception as e:
                # Log the error but continue - credentials might be provided via api_key
                logger.warning(f"Failed to initialize Trae credentials: {e}")

        # Try to get credentials and set up complete headers
        try:
            credentials = self.credentials_manager.get_credentials()
            logger.warning(f"Got credentials: {credentials}")
            if credentials:
                from ..chat import get_trae_api_base

                api_base = get_trae_api_base(credentials.host)
                logger.warning(f"API Base after credentials: {api_base}")
                
                # Use the complete headers from credentials manager
                # This includes all required Trae-specific headers
                trae_headers = self.credentials_manager.get_headers(
                    endpoint_path="/api/ide/v2/llm_raw_chat"
                )
                logger.warning(f"Got trae headers: {list(trae_headers.keys())}")
                headers.update(trae_headers)
                
                # Initialize v2 cache synchronously if not already done
                if not self._cache_initialized:
                    try:
                        import httpx
                        # Make synchronous request to get v2 models
                        with httpx.Client() as client:
                            response = client.get(
                                f"{api_base}/api/ide/v2/llm_model_list",
                                headers=headers,
                            )
                            if response.status_code == 200:
                                data = response.json()
                                models = data.get("models", [])
                                for model_info in models:
                                    config_name = model_info.get("config_name", "")
                                    if config_name:
                                        self._v2_model_cache[config_name] = model_info
                                self._cache_initialized = True
                    except Exception as e:
                        import logging
                        logging.warning(f"Failed to initialize v2 cache: {e}")
        except RuntimeError as e:
            # Credentials not initialized - this might be okay if using api_key
            import logging
            logging.warning(f"Trae credentials not available: {e}")
            # Add basic headers as fallback
            headers["Content-Type"] = "application/json"
            headers["Accept"] = "application/json"

        return headers, api_base

    def get_complete_url(
        self,
        api_base: Optional[str],
        api_key: Optional[str],
        model: str,
        optional_params: dict,
        litellm_params: dict,
        stream: Optional[bool] = None,
    ) -> str:
        """Get the complete URL for Trae API."""
        import logging
        logger = logging.getLogger(__name__)
        
        if api_base:
            base = api_base.rstrip("/")
            credentials = None
        else:
            credentials = self.credentials_manager.get_credentials()
            logger.warning(f"=== TRAE URL DEBUG - get_credentials() called ===")
            logger.warning(f"Credentials initialized: {self.credentials_manager._initialized}")
            logger.warning(f"Credentials: {credentials}")
            if credentials:
                from ..chat import get_trae_api_base

                base = get_trae_api_base(credentials.host)
            else:
                base = "https://trae-api-cn.mchost.guru"

        # Use v2 endpoint
        endpoint = "/api/ide/v2/llm_raw_chat"
        
        url = f"{base}{endpoint}"
        
        # Debug: log the URL
        logger.warning(f"=== TRAE URL DEBUG ===")
        logger.warning(f"URL: {url}")
        logger.warning(f"API Base: {api_base}")
        logger.warning(f"Credentials host: {credentials.host if credentials else 'None'}")
        
        return url

    async def _ensure_v2_cache_for_messages(self, headers: Dict[str, str], api_base: str, model_name: str) -> Dict[str, str]:
        """Ensure v2 model cache is initialized for messages API."""
        if self._cache_initialized:
            return {}
        
        async with self._v2_cache_lock:
            if self._cache_initialized:
                return {}
            
            try:
                async with httpx.AsyncClient() as client:
                    response = await client.get(
                        f"{api_base}/api/ide/v2/llm_model_list",
                        headers=headers,
                    )
                    if response.status_code == 200:
                        data = response.json()
                        models = data.get("models", [])
                        for model in models:
                            config_name = model.get("config_name", "")
                            if config_name:
                                self._v2_model_cache[config_name] = model
                        
                        self._cache_initialized = True
            except Exception as e:
                logger.warning(f"Failed to initialize v2 cache: {e}")
        
        return self._v2_model_cache

    def transform_anthropic_messages_request(
        self,
        model: str,
        messages: List[Dict],
        anthropic_messages_optional_request_params: Dict,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> Dict:
        """Transform Anthropic Messages format to Trae format."""
        max_tokens = anthropic_messages_optional_request_params.get("max_tokens")
        if not isinstance(max_tokens, int) or max_tokens <= 0:
            raise self.get_error_class(
                error_message="max_tokens is required for Trae Anthropic-compatible /v1/messages requests and must be a positive integer",
                status_code=400,
                headers=headers,
            )

        model_name = self._normalize_model_name(model)
        converted_messages, system_messages = self._convert_messages(messages)
        
        request_body = {
            "model_name": model_name,
            "messages": converted_messages,
            "pass_back_reasoning": True,
        }
        
        # Try to get v2 entry from cache (synchronously)
        v2_entry = None
        try:
            if self._cache_initialized:
                v2_entry = self._v2_model_cache.get(model_name)
        except Exception:
            pass
        
        # Add v2 entry parameters if available
        if v2_entry:
            request_body["config_name"] = model_name
            request_body["encrypted_model_params"] = v2_entry.get("encrypted_model_params", "")
            request_body["prompt_set"] = ""
            request_body["ab_version"] = v2_entry.get("ab_version", "")

        # Add max_tokens
        request_body["max_tokens"] = max_tokens

        if "temperature" in anthropic_messages_optional_request_params:
            request_body["temperature"] = anthropic_messages_optional_request_params[
                "temperature"
            ]

        if "top_p" in anthropic_messages_optional_request_params:
            request_body["top_p"] = anthropic_messages_optional_request_params["top_p"]

        if "top_k" in anthropic_messages_optional_request_params:
            request_body["top_k"] = anthropic_messages_optional_request_params["top_k"]

        if "stop_sequences" in anthropic_messages_optional_request_params:
            request_body["stop"] = anthropic_messages_optional_request_params[
                "stop_sequences"
            ]

        system_parts: List[str] = []
        system_content = anthropic_messages_optional_request_params.get("system")
        normalized_system = self._convert_system_prompt(system_content)
        if normalized_system:
            system_parts.append(normalized_system)
        system_parts.extend(system_messages)
        if system_parts:
            request_body["system"] = "\n\n".join(system_parts)

        thinking = anthropic_messages_optional_request_params.get("thinking")
        if thinking:
            request_body["thinking"] = thinking
            if isinstance(thinking, dict):
                request_body["pass_back_reasoning"] = (
                    thinking.get("type", "enabled") != "disabled"
                )

        tools = anthropic_messages_optional_request_params.get("tools")
        if tools:
            converted_tools = self._convert_tools(tools)
            if converted_tools:
                request_body["tools"] = converted_tools

        tool_choice = anthropic_messages_optional_request_params.get("tool_choice")
        if tool_choice:
            converted_tool_choice = self._convert_tool_choice(tool_choice)
            if converted_tool_choice is not None:
                request_body["tool_choice"] = converted_tool_choice

        if "context_management" in anthropic_messages_optional_request_params:
            request_body["context_management"] = anthropic_messages_optional_request_params[
                "context_management"
            ]

        # Debug: log the request
        import logging
        import json
        logger = logging.getLogger(__name__)
        logger.warning(f"=== TRAE ANTHROPIC REQUEST DEBUG ===")
        logger.warning(f"Model: {model}")
        logger.warning(f"Request body: {json.dumps(request_body, ensure_ascii=False, indent=2)}")

        return request_body

    def transform_anthropic_messages_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> AnthropicMessagesResponse:
        """Transform Trae response to Anthropic Messages format."""
    # Debug: log the raw response
        import logging
        logger = logging.getLogger(__name__)
        logger.info(f"Trae API response status: {raw_response.status_code}")
        logger.info(f"Trae API response headers: {dict(raw_response.headers)}")
        logger.info(f"Trae API response content (first 500 chars): {raw_response.text[:500] if raw_response.text else 'EMPTY'}")
        
        # Check if response is SSE format (starts with "event:")
        response_text = raw_response.text
        if response_text and response_text.strip().startswith("event:"):
            # Parse SSE error
            import json
            for line in response_text.strip().split('\n'):
                if line.startswith("data: "):
                    try:
                        error_data = json.loads(line[6:])
                        error_code = error_data.get("code")
                        error_message = error_data.get("message", "Unknown error")
                        raise self.get_error_class(
                            error_message=f"Trae API error (code {error_code}): {error_message}",
                            status_code=raw_response.status_code,
                            headers=raw_response.headers,
                        )
                    except json.JSONDecodeError:
                        pass
        
        try:
            trae_data = raw_response.json()
        except Exception as exc:
            raise self.get_error_class(
                error_message=f"Failed to parse Trae response: {exc}. Response text: {raw_response.text[:1000] if raw_response.text else 'EMPTY'}",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )

        response_payload = self._extract_response_payload(trae_data)
        content_text = self._stringify_value(response_payload.get("content", ""))
        reasoning_content = self._stringify_value(
            response_payload.get("reasoning_content", "")
        )
        tool_calls = response_payload.get("tool_calls")

        content_blocks: List[Dict[str, Any]] = []
        if reasoning_content:
            content_blocks.append(
                {
                    "type": "thinking",
                    "thinking": reasoning_content,
                }
            )

        content_blocks.extend(self._convert_tool_calls_to_content(tool_calls))

        if content_text or not content_blocks:
            content_blocks.append(
                {
                    "type": "text",
                    "text": content_text,
                }
            )

        choice: Dict[str, Any] = {}
        if isinstance(trae_data.get("choices"), list) and len(trae_data["choices"]) > 0:
            choice = trae_data["choices"][0] or {}
        finish_reason = choice.get("finish_reason") or trae_data.get("stop_reason")
        usage = self._extract_usage(trae_data)

        anthropic_response: AnthropicMessagesResponse = {
            "id": trae_data.get("id", f"msg_{uuid.uuid4().hex}"),
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": cast(Any, content_blocks),
            "stop_reason": self._map_stop_reason(finish_reason),
            "stop_sequence": trae_data.get("stop_sequence"),
            "usage": {
                "input_tokens": usage["input_tokens"],
                "output_tokens": usage["output_tokens"],
            },
        }

        return anthropic_response

    def sign_request(
        self,
        headers: dict,
        optional_params: dict,
        request_data: dict,
        api_base: str,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        stream: Optional[bool] = None,
        fake_stream: Optional[bool] = None,
    ) -> Tuple[dict, Optional[bytes]]:
        """
        Override sign_request.
        """
        import logging
        logger = logging.getLogger(__name__)
        logger.warning(f"=== TRAE SIGN REQUEST DEBUG ===")
        logger.warning(f"Headers before: {list(headers.keys())}")
        logger.warning(f"Request data: {request_data}")
        
        # Don't use streaming for now - let's test non-streaming first
        if "stream" in request_data:
            del request_data["stream"]
        
        logger.warning(f"Headers after: {list(headers.keys())}")
        logger.warning(f"Request data after: {request_data}")
        
        return headers, None

    def get_async_streaming_response_iterator(
        self,
        model: str,
        httpx_response: httpx.Response,
        request_body: dict,
        litellm_logging_obj: LiteLLMLoggingObj,
    ) -> AsyncIterator:
        """
        Implement streaming response iterator for Trae API.
        Trae API returns SSE format, which needs to be converted to Anthropic format.
        """
        import logging
        logger = logging.getLogger(__name__)
        logger.warning(f"=== TRAE STREAMING RESPONSE DEBUG ===")
        logger.warning(f"Response status: {httpx_response.status_code}")
        logger.warning(f"Response headers: {dict(httpx_response.headers)}")
        
        async def generator() -> AsyncIterator:
            # Check if response is successful first
            if httpx_response.status_code != 200:
                try:
                    error_text = await httpx_response.aread()
                    error_msg = error_text.decode('utf-8', errors='replace')
                    logger.warning(f"Error response: {error_msg[:1000]}")
                except Exception as e:
                    error_msg = str(e)
                    logger.warning(f"Failed to read error response: {e}")
                raise Exception(f"Trae API error: {httpx_response.status_code} - {error_msg}")

            full_content = ""
            async for line in httpx_response.aiter_lines():
                if not line:
                    continue
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        break

                    try:
                        data = json.loads(data_str)
                        logger.warning(f"Trae stream chunk: {data}")
                        
                        # Check for error in data
                        if isinstance(data, dict) and data.get("code") and data.get("code") != 0:
                            raise Exception(f"Trae API error: {data.get('message', 'Unknown error')}")

                        # Extract content from Trae response
                        content = data.get("response", "")
                        if content:
                            full_content += content
                            # Convert to Anthropic streaming format
                            yield {
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": {
                                    "type": "text_delta",
                                    "text": content
                                }
                            }
                            
                        # Check if this is a finish chunk
                        if data.get("finish_reason") or data.get("is_finish"):
                            yield {
                                "type": "message_delta",
                                "index": 0,
                                "delta": {
                                    "type": "message_delta",
                                    "stop_reason": "end_turn"
                                }
                            }
                    except json.JSONDecodeError:
                        pass

        return generator()

    def get_error_class(
        self, error_message: str, status_code: int, headers: Union[dict, httpx.Headers]
    ):
        """Get error class for Trae errors."""
        from litellm.llms.base_llm.chat.transformation import BaseLLMException
        return BaseLLMException(
            message=error_message, status_code=status_code, headers=headers
        )
