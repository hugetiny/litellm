"""
Translates from OpenAI's `/v1/chat/completions` to Kimi Coding's `/v1/chat/completions`

Kimi Coding Plan API uses OAuth tokens from ~/.kimi/credentials/kimi-code.json
API Base URL: https://api.kimi.com/coding/v1
"""

import json
import os
from pathlib import Path
from typing import Any, Coroutine, List, Literal, Optional, Tuple, Union, overload

from litellm.litellm_core_utils.prompt_templates.common_utils import (
    handle_messages_with_content_list_to_str_conversion,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues

from ...openai.chat.gpt_transformation import OpenAIGPTConfig


def load_kimi_coding_token() -> Optional[str]:
    """
    Load OAuth token from kimi-cli credentials file.
    Token location: ~/.kimi/credentials/kimi-code.json
    """
    token_path = Path.home() / ".kimi" / "credentials" / "kimi-code.json"
    
    if not token_path.exists():
        return None
    
    try:
        data = json.loads(token_path.read_text())
        return data.get("access_token")
    except Exception:
        return None


class KimiCodingChatConfig(OpenAIGPTConfig):
    """
    Kimi Coding Plan API configuration.
    
    This provider uses OAuth tokens from kimi-cli instead of API keys.
    To use this provider:
    1. Install kimi-cli: pip install kimi-cli
    2. Login with coding plan: kimi login
    3. Use model="kimi-coding/kimi-for-coding" or any kimi-for-coding model
    """
    
    @overload
    def _transform_messages(
        self, messages: List[AllMessageValues], model: str, is_async: Literal[True]
    ) -> Coroutine[Any, Any, List[AllMessageValues]]:
        ...

    @overload
    def _transform_messages(
        self,
        messages: List[AllMessageValues],
        model: str,
        is_async: Literal[False] = False,
    ) -> List[AllMessageValues]:
        ...

    def _transform_messages(
        self, messages: List[AllMessageValues], model: str, is_async: bool = False
    ) -> Union[List[AllMessageValues], Coroutine[Any, Any, List[AllMessageValues]]]:
        """
        Kimi Coding API does not support content in list format.
        """
        messages = handle_messages_with_content_list_to_str_conversion(messages)
        if is_async:
            return super()._transform_messages(
                messages=messages, model=model, is_async=True
            )
        else:
            return super()._transform_messages(
                messages=messages, model=model, is_async=False
            )

    def _get_openai_compatible_provider_info(
        self, api_base: Optional[str], api_key: Optional[str]
    ) -> Tuple[Optional[str], Optional[str]]:
        """
        Get API base and key for Kimi Coding.
        
        api_key can be:
        1. Provided directly (as OAuth token)
        2. Loaded from KIMI_CODING_API_KEY env var
        3. Loaded from ~/.kimi/credentials/kimi-code.json
        """
        api_base = (
            api_base
            or get_secret_str("KIMI_CODING_API_BASE")
            or "https://api.kimi.com/coding/v1"
        )
        
        # Try to get token from various sources
        dynamic_api_key = (
            api_key 
            or get_secret_str("KIMI_CODING_API_KEY")
            or load_kimi_coding_token()
        )
        
        return api_base, dynamic_api_key

    def get_complete_url(
        self,
        api_base: Optional[str],
        api_key: Optional[str],
        model: str,
        optional_params: dict,
        litellm_params: dict,
        stream: Optional[bool] = None,
    ) -> str:
        """
        If api_base is not provided, use the default Kimi Coding /chat/completions endpoint.
        """
        if not api_base:
            api_base = "https://api.kimi.com/coding/v1"

        if not api_base.endswith("/chat/completions"):
            api_base = f"{api_base}/chat/completions"

        return api_base

    def get_supported_openai_params(self, model: str) -> list:
        """
        Get the supported OpenAI params for Kimi Coding models
        
        Kimi Coding limitations:
        - functions parameter is not supported (use tools instead)
        - tool_choice doesn't support "required" value
        - kimi-for-coding supports thinking mode
        """
        excluded_params: List[str] = ["functions"]
        
        base_openai_params = super().get_supported_openai_params(model=model)
        final_params: List[str] = []
        for param in base_openai_params:
            if param not in excluded_params:
                final_params.append(param)
        
        # Kimi Coding supports thinking parameter
        if "thinking" not in final_params:
            final_params.append("thinking")
        
        return final_params

    def map_openai_params(
        self,
        non_default_params: dict,
        optional_params: dict,
        model: str,
        drop_params: bool,
    ) -> dict:
        """
        Map OpenAI parameters to Kimi Coding parameters
        
        Handles Kimi Coding specific features:
        - thinking mode support
        - Temperature [0, 1] limitation
        """
        supported_openai_params = self.get_supported_openai_params(model)
        
        for param, value in non_default_params.items():
            if param == "max_completion_tokens":
                optional_params["max_tokens"] = value
            elif param == "thinking":
                # Enable thinking mode via extra_body
                if "extra_body" not in optional_params:
                    optional_params["extra_body"] = {}
                optional_params["extra_body"]["thinking"] = {
                    "type": "enabled" if value else "disabled"
                }
            elif param in supported_openai_params:
                optional_params[param] = value

        ##########################################
        # temperature limitations
        # Kimi API temperature is [0, 1] but OpenAI is [0, 2]
        ##########################################
        if "temperature" in optional_params:
            if optional_params["temperature"] > 1:
                optional_params["temperature"] = 1
            if optional_params["temperature"] < 0.3 and optional_params.get("n", 1) > 1:
                optional_params["temperature"] = 0.3
                
        return optional_params
    
    def validate_environment(
        self,
        headers: dict,
        model: str,
        messages: List[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
    ) -> dict:
        """
        Validate the environment and add necessary headers.
        
        Kimi Coding requires specific User-Agent header.
        """
        # Get token if not provided
        if not api_key:
            api_key = load_kimi_coding_token()
        
        if not api_key:
            raise ValueError(
                "Kimi Coding API key not found. Please:\n"
                "1. Install kimi-cli: pip install kimi-cli\n"
                "2. Login with coding plan: kimi login\n"
                "3. Or set KIMI_CODING_API_KEY environment variable"
            )
        
        # Set headers
        headers["Authorization"] = f"Bearer {api_key}"
        headers["Content-Type"] = "application/json"
        
        # Kimi Coding requires specific User-Agent
        headers["User-Agent"] = "Kimi-CLI/1.17.0 (macOS; Darwin; arm64) Python/3.12"
        
        return headers

    def transform_request(
        self,
        model: str,
        messages: List[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        headers: dict,
    ) -> dict:
        """
        Transform the overall request to be sent to the API.
        """
        # Handle thinking parameter
        if optional_params.get("thinking"):
            if "extra_body" not in optional_params:
                optional_params["extra_body"] = {}
            optional_params["extra_body"]["thinking"] = {
                "type": "enabled"
            }
            # Remove thinking from top level as it's handled in extra_body
            optional_params.pop("thinking", None)

        # Add tool_choice="required" message if needed
        if optional_params.get("tool_choice", None) == "required":
            messages = self._add_tool_choice_required_message(
                messages=messages,
                optional_params=optional_params,
            )

        # Call parent transform_request which handles _transform_messages
        return super().transform_request(
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )
    

    def _add_tool_choice_required_message(self, messages: List[AllMessageValues], optional_params: dict) -> List[AllMessageValues]:
        """
        Add a message to the messages list to indicate that the tool choice is required.
        """
        messages.append({
            "role": "user",
            "content": "Please select a tool to handle the current issue.",
        })
        optional_params.pop("tool_choice")
        return messages
