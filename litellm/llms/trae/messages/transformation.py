from typing import Any, Dict, List, Optional, Tuple, Union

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

    def __init__(self):
        super().__init__()
        self._credentials_manager = None

    @property
    def credentials_manager(self):
        if self._credentials_manager is None:
            from ..auth import CredentialsManager
            self._credentials_manager = CredentialsManager.get_instance()
        return self._credentials_manager

    def _get_trae_api_base(self, host=None):
        from ..chat import get_trae_api_base
        return get_trae_api_base(host)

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
        # Initialize credentials if needed
        if not self.credentials_manager._initialized:
            try:
                self.credentials_manager.initialize()
            except Exception:
                pass  # Credentials might be provided via api_key

        credentials = self.credentials_manager.get_credentials()
        if credentials:
            api_base = self._get_trae_api_base(credentials.host)
            headers["Authorization"] = f"Bearer {credentials.ide_token}"

        # Add required Trae headers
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
        if api_base:
            base = api_base.rstrip("/")
        else:
            credentials = self.credentials_manager.get_credentials()
            base = self._get_trae_api_base(credentials.host if credentials else None)

        # Use v2 endpoint if available, otherwise v1
        return f"{base}/api/ide/v2/llm_raw_chat"

    def transform_anthropic_messages_request(
        self,
        model: str,
        messages: List[Dict],
        anthropic_messages_optional_request_params: Dict,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> Dict:
        """Transform Anthropic Messages format to Trae format."""
        # Extract model name (remove trae/ prefix if present)
        model_name = model
        if model_name.startswith("trae/"):
            model_name = model_name.split("/", 1)[1]

        # Convert messages to Trae format
        converted_messages = self._convert_messages(messages)

        # Build request body
        request_body = {
            "model_name": model_name,
            "messages": converted_messages,
            "pass_back_reasoning": True,
        }

        # Add optional parameters
        if "max_tokens" in anthropic_messages_optional_request_params:
            request_body["max_tokens"] = anthropic_messages_optional_request_params["max_tokens"]

        if "temperature" in anthropic_messages_optional_request_params:
            request_body["temperature"] = anthropic_messages_optional_request_params["temperature"]

        if "top_p" in anthropic_messages_optional_request_params:
            request_body["top_p"] = anthropic_messages_optional_request_params["top_p"]

        if "stop_sequences" in anthropic_messages_optional_request_params:
            request_body["stop"] = anthropic_messages_optional_request_params["stop_sequences"]

        # Handle system message
        system_content = anthropic_messages_optional_request_params.get("system")
        if system_content:
            if isinstance(system_content, str):
                request_body["system"] = system_content
            elif isinstance(system_content, list) and len(system_content) > 0:
                # Extract text from system content blocks
                system_texts = []
                for block in system_content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        system_texts.append(block.get("text", ""))
                if system_texts:
                    request_body["system"] = "\n".join(system_texts)

        # Handle thinking parameter
        thinking = anthropic_messages_optional_request_params.get("thinking")
        if thinking:
            request_body["thinking"] = thinking

        # Handle tools
        tools = anthropic_messages_optional_request_params.get("tools")
        if tools:
            request_body["tools"] = tools

        tool_choice = anthropic_messages_optional_request_params.get("tool_choice")
        if tool_choice:
            request_body["tool_choice"] = tool_choice

        return request_body

    def _convert_messages(self, messages: List[Dict]) -> List[Dict]:
        """Convert Anthropic message format to Trae format."""
        converted = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            # Handle content blocks
            if isinstance(content, list):
                text_parts = []
                for block in content:
                    if isinstance(block, dict):
                        if block.get("type") == "text":
                            text_parts.append(block.get("text", ""))
                        elif block.get("type") == "image":
                            # Handle image content if needed
                            pass
                        elif block.get("type") == "tool_use":
                            # Handle tool use
                            pass
                        elif block.get("type") == "tool_result":
                            # Handle tool result
                            pass
                content = "\n".join(text_parts)

            converted.append({
                "role": role,
                "content": content
            })

        return converted

    def transform_anthropic_messages_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> AnthropicMessagesResponse:
        """Transform Trae response to Anthropic Messages format."""
        try:
            trae_data = raw_response.json()
        except Exception as e:
            raise Exception(f"Failed to parse Trae response: {e}")

        # Extract content from Trae response
        content_text = ""
        if "choices" in trae_data and len(trae_data["choices"]) > 0:
            choice = trae_data["choices"][0]
            if "message" in choice:
                content_text = choice["message"].get("content", "")
            elif "delta" in choice:
                content_text = choice["delta"].get("content", "")
        elif "content" in trae_data:
            content_text = trae_data["content"]
        elif "text" in trae_data:
            content_text = trae_data["text"]

        # Build Anthropic format response
        anthropic_response = {
            "id": trae_data.get("id", f"msg_{trae_data.get('created', '0')}"),
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [
                {
                    "type": "text",
                    "text": content_text
                }
            ],
            "stop_reason": trae_data.get("stop_reason", "end_turn"),
            "stop_sequence": trae_data.get("stop_sequence"),
            "usage": {
                "input_tokens": trae_data.get("usage", {}).get("prompt_tokens", 0),
                "output_tokens": trae_data.get("usage", {}).get("completion_tokens", 0),
            }
        }

        return AnthropicMessagesResponse(**anthropic_response)

    def get_async_streaming_response_iterator(
        self,
        model: str,
        httpx_response: httpx.Response,
        request_body: dict,
        litellm_logging_obj: LiteLLMLoggingObj,
    ):
        """Get streaming response iterator."""
        # TODO: Implement streaming support
        raise NotImplementedError("Streaming not yet implemented for Trae")

    def get_error_class(
        self, error_message: str, status_code: int, headers: Union[dict, httpx.Headers]
    ):
        """Get error class for Trae errors."""
        from litellm.llms.base_llm.chat.transformation import BaseLLMException
        return BaseLLMException(
            message=error_message, status_code=status_code, headers=headers
        )
