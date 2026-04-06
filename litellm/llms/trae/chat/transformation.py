"""
Trae OpenAI Chat Completions API transformation.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import httpx

from litellm.llms.openai_like.chat.transformation import OpenAILikeChatConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import ModelResponse


class TraeChatConfig(OpenAILikeChatConfig):
    """
    Trae Chat Completions API transformation.
    Supports OpenAI-compatible chat/completions format for Trae API.
    """

    def __init__(self, app_type: str = "auto"):
        super().__init__()
        self._app_type = app_type
        self._credentials_manager = None

    @property
    def credentials_manager(self):
        if self._credentials_manager is None:
            from ..auth import CredentialsManager
            self._credentials_manager = CredentialsManager.get_instance(self._app_type)
        return self._credentials_manager

    def get_supported_openai_params(self, model: str) -> list:
        """Return list of supported OpenAI parameters."""
        return [
            "messages",
            "model",
            "max_tokens",
            "max_completion_tokens",
            "temperature",
            "top_p",
            "stop",
            "stream",
            "tools",
            "tool_choice",
            "response_format",
            "presence_penalty",
            "frequency_penalty",
            "seed",
            "user",
            "extra_headers",
            "extra_body",
        ]

    def validate_environment(
        self,
        headers: dict,
        model: str,
        messages: List[AllMessageValues],
        optional_params: dict,
        litellm_params: GenericLiteLLMParams,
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
            from ..chat import get_trae_api_base

            api_base = get_trae_api_base(credentials.host)
            headers["Authorization"] = f"Bearer {credentials.ide_token}"

        # Add required headers
        headers["Content-Type"] = "application/json"
        headers["Accept"] = "application/json"

        return headers, api_base

    def get_complete_url(
        self,
        api_base: Optional[str],
        api_key: Optional[str],
        model: str,
        optional_params: dict,
        litellm_params: GenericLiteLLMParams,
        stream: Optional[bool] = None,
    ) -> str:
        """Get the complete URL for Trae API."""
        if api_base:
            base = api_base.rstrip("/")
        else:
            credentials = self.credentials_manager.get_credentials()
            if credentials:
                from ..chat import get_trae_api_base

                base = get_trae_api_base(credentials.host)
            else:
                base = "https://trae-api-cn.mchost.guru"

        # Use v2 endpoint for models that support it
        return f"{base}/api/ide/v2/llm_raw_chat"

    def map_openai_params(
        self,
        non_default_params: dict,
        optional_params: dict,
        model: str,
        drop_params: bool,
        replace_max_completion_tokens_with_max_tokens: bool = True,
    ) -> dict:
        """Map OpenAI params to Trae format."""
        # Start with parent mapping
        optional_params = super().map_openai_params(
            non_default_params,
            optional_params,
            model,
            drop_params,
            replace_max_completion_tokens_with_max_tokens,
        )

        # Trae-specific parameter handling
        # Convert max_completion_tokens to max_tokens if needed
        if "max_completion_tokens" in optional_params:
            optional_params["max_tokens"] = optional_params.pop("max_completion_tokens")

        # Handle thinking parameter if present
        if "thinking" in optional_params:
            thinking = optional_params.pop("thinking")
            if isinstance(thinking, dict):
                optional_params["pass_back_reasoning"] = thinking.get("type") == "enabled"

        # Always pass back reasoning for Trae
        if "pass_back_reasoning" not in optional_params:
            optional_params["pass_back_reasoning"] = True

        return optional_params

    def transform_request(
        self,
        model: str,
        messages: List[AllMessageValues],
        optional_params: dict,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> Dict:
        """Transform OpenAI request to Trae format."""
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
            "pass_back_reasoning": optional_params.get("pass_back_reasoning", True),
        }

        # Add optional parameters
        if "max_tokens" in optional_params:
            request_body["max_tokens"] = optional_params["max_tokens"]

        if "temperature" in optional_params:
            request_body["temperature"] = optional_params["temperature"]

        if "top_p" in optional_params:
            request_body["top_p"] = optional_params["top_p"]

        if "stop" in optional_params:
            request_body["stop"] = optional_params["stop"]

        if "stream" in optional_params:
            request_body["stream"] = optional_params["stream"]

        # Handle tools
        if "tools" in optional_params:
            request_body["tools"] = optional_params["tools"]

        if "tool_choice" in optional_params:
            request_body["tool_choice"] = optional_params["tool_choice"]

        # Handle response_format
        if "response_format" in optional_params:
            request_body["response_format"] = optional_params["response_format"]

        # Add extra_body if present
        if "extra_body" in optional_params:
            extra_body = optional_params["extra_body"]
            if isinstance(extra_body, dict):
                request_body.update(extra_body)

        # Debug: log the request
        import logging
        import json
        logger = logging.getLogger(__name__)
        logger.warning(f"=== TRAE OPENAI REQUEST DEBUG ===")
        logger.warning(f"Request body: {json.dumps(request_body, ensure_ascii=False, indent=2)}")

        return request_body

    def _convert_messages(
        self, messages: List[AllMessageValues]
    ) -> List[Dict[str, Any]]:
        """Convert OpenAI messages to Trae format."""
        result: List[Dict[str, Any]] = []

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            final_content = []

            if isinstance(content, str):
                final_content.append({"type": "text", "text": content})
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict):
                        if part.get("type") == "text":
                            final_content.append(
                                {"type": "text", "text": part.get("text", "")}
                            )
                        elif part.get("type") == "image_url":
                            url = part.get("image_url", {}).get("url", "")
                            final_content.append({"type": "text", "text": f"[Image: {url}]"})

            if not final_content:
                final_content = [{"type": "text", "text": " "}]

            result.append({"role": role, "content": final_content})

        return result

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: Any,
        request_data: dict,
        messages: List[AllMessageValues],
        optional_params: dict,
        litellm_params: GenericLiteLLMParams,
        encoding: Any,
        api_key: Optional[str] = None,
        json_mode: Optional[bool] = None,
    ) -> ModelResponse:
        """Transform Trae response to OpenAI format."""
        try:
            trae_data = raw_response.json()
        except Exception as e:
            raise Exception(f"Failed to parse Trae response: {e}")

        # Log the response
        if logging_obj:
            logging_obj.post_call(
                original_response=raw_response.text,
                additional_args={"complete_input_dict": request_data},
            )

        # Extract content from Trae response
        content_text = ""
        reasoning_content = ""

        if "choices" in trae_data and len(trae_data["choices"]) > 0:
            choice = trae_data["choices"][0]
            if "message" in choice:
                content_text = choice["message"].get("content", "")
            elif "delta" in choice:
                content_text = choice["delta"].get("content", "")

            # Extract reasoning if present
            if "message" in choice and isinstance(choice["message"], dict):
                reasoning_content = choice["message"].get("reasoning_content", "")
            if not reasoning_content and "delta" in choice:
                reasoning_content = choice["delta"].get("reasoning_content", "")

        # Handle tool calls if present
        tool_calls = None
        if "choices" in trae_data and len(trae_data["choices"]) > 0:
            choice = trae_data["choices"][0]
            if "message" in choice and isinstance(choice["message"], dict):
                if "tool_calls" in choice["message"]:
                    tool_calls = choice["message"]["tool_calls"]

        # Build OpenAI-compatible response
        model_response.id = trae_data.get("id", f"chatcmpl-trae-{hash(raw_response.text) % 1000000}")
        model_response.object = "chat.completion"
        model_response.created = trae_data.get("created", 0)
        model_response.model = model

        # Build message
        message_dict = {
            "role": "assistant",
            "content": content_text,
        }

        if reasoning_content:
            message_dict["reasoning_content"] = reasoning_content

        if tool_calls:
            message_dict["tool_calls"] = tool_calls

        # Build choice
        choice_dict = {
            "index": 0,
            "message": message_dict,
            "finish_reason": trae_data.get("choices", [{}])[0].get("finish_reason", "stop"),
        }

        model_response.choices = [choice_dict]

        # Build usage
        usage_data = trae_data.get("usage", {})
        model_response.usage = {
            "prompt_tokens": usage_data.get("prompt_tokens", 0),
            "completion_tokens": usage_data.get("completion_tokens", 0),
            "total_tokens": usage_data.get("total_tokens", 0),
        }

        return model_response
