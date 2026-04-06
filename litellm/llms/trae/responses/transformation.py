"""
Trae OpenAI Responses API transformation.
"""

from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
    Union,
)

import httpx

from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import (
    ResponseInputParam,
    ResponsesAPIOptionalRequestParams,
    ResponsesAPIResponse,
    ResponsesAPIStreamingResponse,
)
from litellm.types.responses.main import DeleteResponseResult
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any


class TraeResponsesAPIConfig(OpenAIResponsesAPIConfig):
    """
    Trae Responses API transformation.
    Supports OpenAI-compatible Responses API format for Trae.
    """

    _SUPPORTED_OPTIONAL_PARAMS: List[str] = [
        "instructions",
        "max_output_tokens",
        "previous_response_id",
        "store",
        "reasoning",
        "stream",
        "temperature",
        "top_p",
        "text",
        "tools",
        "tool_choice",
        "thinking",
        "context_management",
        # LiteLLM-internal metadata (not sent to provider)
        "metadata",
        # Request plumbing helpers
        "extra_headers",
        "extra_query",
        "extra_body",
        "timeout",
    ]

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

    @property
    def custom_llm_provider(self) -> LlmProviders:
        return LlmProviders.TRAE

    def get_supported_openai_params(self, model: str) -> list:
        """Return supported OpenAI params for Trae Responses API."""
        supported = ["input", "model"] + list(self._SUPPORTED_OPTIONAL_PARAMS)
        # Do not advertise internal-only metadata to callers
        if "metadata" in supported:
            supported.remove("metadata")
        return supported

    def validate_environment(
        self,
        headers: dict,
        model: str,
        litellm_params: Optional[GenericLiteLLMParams],
    ) -> dict:
        """Build auth headers for Trae Responses API."""
        if litellm_params is None:
            litellm_params = GenericLiteLLMParams()
        elif isinstance(litellm_params, dict):
            litellm_params = GenericLiteLLMParams(**litellm_params)

        # Initialize credentials if needed
        if not self.credentials_manager._initialized:
            try:
                self.credentials_manager.initialize()
            except Exception:
                pass

        credentials = self.credentials_manager.get_credentials()
        if credentials:
            headers["Authorization"] = f"Bearer {credentials.ide_token}"

        headers["Content-Type"] = "application/json"
        headers["Accept"] = "application/json"

        return headers

    def get_complete_url(
        self,
        api_base: Optional[str],
        litellm_params: dict,
    ) -> str:
        """Construct Trae Responses API endpoint."""
        if api_base:
            base = api_base.rstrip("/")
        else:
            credentials = self.credentials_manager.get_credentials()
            if credentials:
                from ..chat import get_trae_api_base

                base = get_trae_api_base(credentials.host)
            else:
                base = "https://trae-api-cn.mchost.guru"

        # Trae doesn't have a native responses endpoint, we map to chat endpoint
        return f"{base}/api/ide/v2/llm_raw_chat"

    def map_openai_params(
        self,
        response_api_optional_params: ResponsesAPIOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> Dict:
        """Map OpenAI Responses API params to Trae format."""
        params = {
            key: value
            for key, value in dict(response_api_optional_params).items()
            if key in self._SUPPORTED_OPTIONAL_PARAMS
        }

        # LiteLLM metadata is internal-only; don't send to provider
        params.pop("metadata", None)

        return params

    def transform_responses_api_request(
        self,
        model: str,
        input: Union[str, ResponseInputParam],
        response_api_optional_request_params: Dict,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> Dict:
        """Transform OpenAI Responses API request to Trae format."""
        allowed = set(self._SUPPORTED_OPTIONAL_PARAMS)

        sanitized_optional = {
            k: v for k, v in response_api_optional_request_params.items() if k in allowed
        }
        # Ensure metadata never reaches provider
        sanitized_optional.pop("metadata", None)

        # If extra_body is provided, filter its keys
        if isinstance(sanitized_optional.get("extra_body"), dict):
            filtered_body = {
                k: v for k, v in sanitized_optional["extra_body"].items() if k in allowed
            }
            if filtered_body:
                sanitized_optional["extra_body"] = filtered_body
            else:
                sanitized_optional.pop("extra_body", None)

        # Convert input to Trae messages format
        messages = self._convert_input_to_messages(input)

        # Extract model name (remove trae/ prefix if present)
        model_name = model
        if model_name.startswith("trae/"):
            model_name = model_name.split("/", 1)[1]

        # Build Trae request body
        request_body = {
            "model_name": model_name,
            "messages": messages,
            "pass_back_reasoning": True,
        }

        # Add optional parameters
        if "max_output_tokens" in sanitized_optional:
            request_body["max_tokens"] = sanitized_optional["max_output_tokens"]

        if "temperature" in sanitized_optional:
            request_body["temperature"] = sanitized_optional["temperature"]

        if "top_p" in sanitized_optional:
            request_body["top_p"] = sanitized_optional["top_p"]

        if "reasoning" in sanitized_optional:
            request_body["pass_back_reasoning"] = sanitized_optional["reasoning"]

        if "thinking" in sanitized_optional:
            thinking = sanitized_optional["thinking"]
            if isinstance(thinking, dict):
                request_body["pass_back_reasoning"] = thinking.get("type") == "enabled"

        # Handle tools
        if "tools" in sanitized_optional:
            request_body["tools"] = sanitized_optional["tools"]

        if "tool_choice" in sanitized_optional:
            request_body["tool_choice"] = sanitized_optional["tool_choice"]

        # Handle instructions as system message
        if "instructions" in sanitized_optional:
            instructions = sanitized_optional["instructions"]
            if instructions:
                # Prepend system message
                system_msg = {"role": "system", "content": [{"type": "text", "text": instructions}]}
                request_body["messages"].insert(0, system_msg)

        # Add extra_body if present
        if "extra_body" in sanitized_optional:
            extra_body = sanitized_optional["extra_body"]
            if isinstance(extra_body, dict):
                request_body.update(extra_body)

        return request_body

    def _convert_input_to_messages(
        self, input: Union[str, ResponseInputParam]
    ) -> List[Dict[str, Any]]:
        """Convert OpenAI Responses API input to Trae messages format."""
        messages: List[Dict[str, Any]] = []

        if isinstance(input, str):
            messages.append({
                "role": "user",
                "content": [{"type": "text", "text": input}]
            })
        elif isinstance(input, list):
            for item in input:
                if isinstance(item, dict):
                    role = item.get("role", "user")
                    content = item.get("content", "")

                    if isinstance(content, str):
                        content = [{"type": "text", "text": content}]
                    elif isinstance(content, list):
                        converted_content = []
                        for c in content:
                            if isinstance(c, dict):
                                if c.get("type") == "input_text":
                                    converted_content.append({"type": "text", "text": c.get("text", "")})
                                elif c.get("type") == "input_image":
                                    converted_content.append({"type": "text", "text": "[Image]"})
                                elif c.get("type") == "text":
                                    converted_content.append({"type": "text", "text": c.get("text", "")})
                                else:
                                    converted_content.append(c)
                            else:
                                converted_content.append({"type": "text", "text": str(c)})
                        content = converted_content

                    messages.append({"role": role, "content": content})

        return messages

    def transform_streaming_response(
        self,
        model: str,
        parsed_chunk: dict,
        logging_obj: LiteLLMLoggingObj,
    ) -> ResponsesAPIStreamingResponse:
        """Transform Trae streaming response to OpenAI Responses API format."""
        # Use parent transformation with any Trae-specific patches
        chunk = parsed_chunk

        # Patch missing fields if needed
        if isinstance(chunk, dict):
            if "response" in chunk and isinstance(chunk["response"], dict):
                resp = chunk["response"]
                if "output" not in resp:
                    resp["output"] = []
                if "status" not in resp:
                    resp["status"] = "in_progress"

        return super().transform_streaming_response(model, chunk, logging_obj)

    def transform_response_api_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> ResponsesAPIResponse:
        """Transform Trae response to OpenAI Responses API format."""
        try:
            logging_obj.post_call(
                original_response=raw_response.text,
                additional_args={"complete_input_dict": {}},
            )
            raw_response_json = raw_response.json()
        except Exception:
            raise Exception(f"Trae API error: {raw_response.text}")

        # Convert Trae chat response to Responses API format
        content_text = ""
        reasoning_content = ""

        if "choices" in raw_response_json and len(raw_response_json["choices"]) > 0:
            choice = raw_response_json["choices"][0]
            if "message" in choice:
                content_text = choice["message"].get("content", "")
                reasoning_content = choice["message"].get("reasoning_content", "")
            elif "delta" in choice:
                content_text = choice["delta"].get("content", "")
                reasoning_content = choice["delta"].get("reasoning_content", "")

        # Build Responses API format
        response_id = raw_response_json.get("id", f"resp_{hash(raw_response.text) % 1000000}")

        response_output = []
        if content_text:
            response_output.append({
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": content_text}]
            })

        responses_api_response = {
            "id": response_id,
            "object": "response",
            "created_at": raw_response_json.get("created", 0),
            "status": "completed",
            "model": model,
            "output": response_output,
            "usage": {
                "input_tokens": raw_response_json.get("usage", {}).get("prompt_tokens", 0),
                "output_tokens": raw_response_json.get("usage", {}).get("completion_tokens", 0),
                "total_tokens": raw_response_json.get("usage", {}).get("total_tokens", 0),
            }
        }

        if reasoning_content:
            responses_api_response["reasoning"] = {"content": reasoning_content}

        return ResponsesAPIResponse(**responses_api_response)

    #########################################################
    ########## DELETE RESPONSE API TRANSFORMATION ##############
    #########################################################
    def transform_delete_response_api_request(
        self,
        response_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> Tuple[str, Dict]:
        """Transform delete request."""
        url = f"{api_base}/responses/{response_id}"
        data: Dict = {}
        return url, data

    def transform_delete_response_api_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> DeleteResponseResult:
        """Transform delete response."""
        try:
            raw_response_json = raw_response.json()
        except Exception:
            raise Exception(f"Trae API error: {raw_response.text}")

        return DeleteResponseResult(**raw_response_json)

    #########################################################
    ########## GET RESPONSE API TRANSFORMATION ###############
    #########################################################
    def transform_get_response_api_request(
        self,
        response_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> Tuple[str, Dict]:
        """Transform get request."""
        url = f"{api_base}/responses/{response_id}"
        data: Dict = {}
        return url, data

    def transform_get_response_api_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> ResponsesAPIResponse:
        """Transform get response."""
        return self.transform_response_api_response(
            "", raw_response, logging_obj
        )

    #########################################################
    ########## LIST INPUT ITEMS TRANSFORMATION ##############
    #########################################################
    def transform_list_input_items_request(
        self,
        response_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
        after: Optional[str] = None,
        before: Optional[str] = None,
        include: Optional[List[str]] = None,
        limit: int = 20,
        order: Literal["asc", "desc"] = "desc",
    ) -> Tuple[str, Dict]:
        """Transform list input items request."""
        url = f"{api_base}/responses/{response_id}/input_items"
        params: Dict[str, Any] = {}
        if after is not None:
            params["after"] = after
        if before is not None:
            params["before"] = before
        if include:
            params["include"] = ",".join(include)
        if limit is not None:
            params["limit"] = limit
        if order is not None:
            params["order"] = order
        return url, params

    def transform_list_input_items_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> Dict:
        """Transform list input items response."""
        try:
            return raw_response.json()
        except Exception:
            raise Exception(f"Trae API error: {raw_response.text}")

    #########################################################
    ########## CANCEL RESPONSE API TRANSFORMATION ##########
    #########################################################
    def transform_cancel_response_api_request(
        self,
        response_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> Tuple[str, Dict]:
        """Transform cancel request."""
        url = f"{api_base}/responses/{response_id}/cancel"
        data: Dict = {}
        return url, data

    def transform_cancel_response_api_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> ResponsesAPIResponse:
        """Transform cancel response."""
        return self.transform_response_api_response(
            "", raw_response, logging_obj
        )

    def should_fake_stream(
        self,
        model: Optional[str],
        stream: Optional[bool],
        custom_llm_provider: Optional[str] = None,
    ) -> bool:
        """Trae supports native streaming; never fall back to fake stream."""
        return False
