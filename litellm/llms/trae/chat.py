
import json
import logging
import asyncio
from typing import Optional, Union, List, Dict, Any, AsyncIterator
import httpx
from ..base import BaseLLM
from litellm.utils import ModelResponse, Choices, Message, Usage, CustomStreamWrapper

logger = logging.getLogger("litellm.llms.trae.chat")

TRAE_API_BASE = "https://trae-api-cn.mchost.guru"

def get_trae_api_base(host: Optional[str]) -> str:
    """Helper to determine correct API base based on host."""
    if host:
        if "api-sg-central.trae.ai" in host or "coresg-normal.trae.ai" in host:
            return "https://trae-api-sg.mchost.guru"
        if "api.trae.com.cn" in host or "api.trae.cn" in host:
            return "https://trae-api-cn.mchost.guru"
        return host
    return TRAE_API_BASE

class TraeChat(BaseLLM):
    def __init__(self) -> None:
        # print("DEBUG: TraeChat initialized")
        super().__init__()
        from .auth import CredentialsManager
        self.credentials_manager = CredentialsManager.get_instance()
        self._v2_model_cache: Dict[str, Dict[str, str]] = {}
        self._v2_cache_lock = asyncio.Lock()
        self._cache_initialized = False

    def _get_api_base(self, credentials) -> str:
        return get_trae_api_base(credentials.host)

    async def _ensure_v2_cache(self, headers: Dict[str, str], api_base: str):
        if self._cache_initialized:
            return
            
        async with self._v2_cache_lock:
            if self._cache_initialized:
                return
                
            try:
                # We need a probe model to fetch V2 configs. 
                async with httpx.AsyncClient(timeout=30.0) as client:
                    # Always try hardcoded probe first as it is reliable
                    # For Trae CN, 'seed_m8' is a common preset
                    configs = await self._fetch_single_model_config(client, headers, "seed_m8", api_base)
                    self._v2_model_cache.update(configs)
                    
                    if not self._v2_model_cache:
                         # Fallback to international probe
                         configs = await self._fetch_single_model_config(client, headers, "claude3.5", api_base)
                         self._v2_model_cache.update(configs)
                        
                self._cache_initialized = True
                # logger.info(f"Initialized Trae model cache with {len(self._v2_model_cache)} models")
            except Exception as e:
                logger.error(f"Failed to initialize Trae model cache: {e}")

    async def _fetch_single_model_config(
        self,
        client: httpx.AsyncClient,
        headers: Dict[str, str],
        config_name: str,
        api_base: str,
    ) -> Dict[str, Dict[str, str]]:
        body = {
            "function": "chat_v3",
            "need_prompt": True,
            "current_config_info": {
                "config_name": config_name,
                "is_custom_model": False,
            },
            "poly_prompt": True,
            "agent_type": "builder_with_mcp_v3",
        }

        try:
            response = await client.post(
                f"{api_base}/api/ide/v1/get_detail_param",
                headers=headers,
                json=body,
            )
            if response.status_code != 200:
                return {}

            data = response.json()
            
            ab_versions = data.get("metadata", {}).get("ab_versions", [])
            ab_version = ab_versions[0] if ab_versions else ""

            configs: Dict[str, Dict[str, str]] = {}
            for cfg in data.get("config_info_list", []):
                c_name = cfg.get("config_name", "")
                model_details = cfg.get("model_detail_list", [])
                if not c_name or not model_details:
                    continue
                md = model_details[0]
                configs[c_name] = {
                    "model_name": md.get("model_name", ""),
                    "encrypted_model_params": md.get("encrypted_model_params", ""),
                    "ab_version": ab_version,
                }
            return configs
        except Exception as e:
            logger.error(f"Error fetching config for {config_name}: {e}")
            return {}

    def _convert_messages(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        # Convert standard OpenAI messages to Trae format
        # Trae expects content to be a list of dicts for some reason, or at least supports it
        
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
                            final_content.append({"type": "text", "text": part.get("text", "")})
                        elif part.get("type") == "image_url":
                            url = part.get("image_url", {}).get("url", "")
                            final_content.append({"type": "text", "text": f"[Image: {url}]"})
            
            if not final_content:
                final_content = [{"type": "text", "text": " "}]
            
            result.append({
                "role": role,
                "content": final_content
            })
        return result

    def completion(self, *args, **kwargs):
        from litellm.litellm_core_utils.asyncify import run_async_function
        return run_async_function(self.acompletion, *args, **kwargs)

    async def acompletion(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        model_response: ModelResponse,
        print_verbose: Optional[bool] = False,
        encoding=None,
        api_key: Optional[str] = None,
        logging_obj=None,
        optional_params: Optional[dict] = None,
        litellm_params=None,
        logger_fn=None,
        headers: Optional[dict] = None,
    ) -> Union[ModelResponse, CustomStreamWrapper]:
        
        credentials = await self.credentials_manager.ensure_valid_credentials()
        api_base = self._get_api_base(credentials)
        
        converted_messages = self._convert_messages(messages)
        
        # Strip trae/ prefix if present
        model_name = model
        if model.startswith("trae/"):
            model_name = model.split("/", 1)[1]
        
        v2_entry = self._v2_model_cache.get(model_name)
        
        # print(f"DEBUG: Checking V2 cache for {model_name}. Cache size: {len(self._v2_model_cache)}. Found: {v2_entry is not None}")
        
        request_pin = None
        request_at = None
        if v2_entry:
            endpoint = "/api/ide/v2/llm_raw_chat"
        else:
            endpoint = "/api/ide/v1/llm_raw_chat"

        # Use credentials manager to get base headers with correct endpoint
        req_headers = self.credentials_manager.get_headers(endpoint_path=endpoint)
        
        # Add Authorization header
        req_headers["Authorization"] = f"Bearer {credentials.ide_token}"

        # Initialize V2 cache if not already done (using the headers we just built)
        await self._ensure_v2_cache(req_headers, api_base)
        
        # Re-check v2 cache after potential initialization
        v2_entry = self._v2_model_cache.get(model_name)
        if v2_entry and endpoint == "/api/ide/v1/llm_raw_chat":
             # If it's V2, we need to update endpoint and headers
             endpoint = "/api/ide/v2/llm_raw_chat"
             req_headers = self.credentials_manager.get_headers(endpoint_path=endpoint)
             req_headers["Authorization"] = f"Bearer {credentials.ide_token}"

        if v2_entry:
            url = f"{api_base}{endpoint}"
            encrypted_model_params = v2_entry["encrypted_model_params"]
            if encrypted_model_params:
                try:
                    parsed_params = json.loads(encrypted_model_params)
                    if isinstance(parsed_params, dict):
                        request_pin = parsed_params.get("RequestPin") or parsed_params.get("request_pin")
                        request_at = parsed_params.get("RequestAt") or parsed_params.get("request_at")
                        pass
                except Exception:
                    pass
            payload = {
                "model_name": v2_entry["model_name"],
                "config_name": model_name,
                "messages": converted_messages,
                "encrypted_model_params": encrypted_model_params,
                "prompt_set": "",
                "ab_version": v2_entry["ab_version"],
                "pass_back_reasoning": True,
            }
        else:
            # Fallback to V1
            endpoint = "/api/ide/v1/llm_raw_chat"
            url = f"{api_base}{endpoint}"
            payload = {
                "model_name": model_name,
                "messages": converted_messages,
                "stream": True, # Always stream
            }
            
        # Add per-request headers
        per_req_headers = self.credentials_manager.get_per_request_headers(endpoint)
        req_headers.update(per_req_headers)
        if request_pin:
            req_headers["x-request-pin"] = str(request_pin)
            req_headers["X-Request-Pin"] = str(request_pin)
        if request_at:
            req_headers["x-request-at"] = str(request_at)
            req_headers["X-Request-At"] = str(request_at)
        
        if v2_entry:
            req_headers["x-ide-function"] = "chat_v3"

        logger.debug(f"Sending payload to {url}: {json.dumps(payload)}")
        stream_wrapper = await self._streaming_request(url, req_headers, payload, model_response, logging_obj)
        
        if optional_params.get("stream", False):
            return stream_wrapper
        
        # Aggregate chunks for non-streaming request
        full_content = ""
        finish_reason = None
        usage = None
        
        async for chunk in stream_wrapper:
            if chunk.choices and len(chunk.choices) > 0:
                delta = chunk.choices[0].delta
                if delta.content:
                    full_content += delta.content
                if chunk.choices[0].finish_reason:
                    finish_reason = chunk.choices[0].finish_reason
            
            if hasattr(chunk, "usage") and chunk.usage:
                usage = chunk.usage

        # Construct final response
        message = Message(content=full_content, role="assistant")
        choice = Choices(finish_reason=finish_reason, index=0, message=message)
        model_response.choices = [choice]
        if usage:
            model_response.usage = usage
            
        return model_response

    async def _streaming_request(
        self,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        model_response: ModelResponse,
        logging_obj: Any,
    ) -> CustomStreamWrapper:
        async def generator():
            async with httpx.AsyncClient(timeout=60.0) as client:
                async with client.stream("POST", url, json=payload, headers=headers) as response:
                    if response.status_code != 200:
                        # Consume error body if possible
                        try:
                            error_text = await response.aread()
                            error_msg = error_text.decode('utf-8', errors='replace')
                        except:
                            error_msg = ""
                        raise Exception(f"Trae API error: {response.status_code} - {error_msg}")
                    
                    event = None
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        if line.startswith("event: "):
                            event = line[7:].strip()
                            continue
                        if line.startswith("data: "):
                            data_str = line[6:]
                            if data_str == "[DONE]":
                                yield model_response
                                break
                            
                            try:
                                data = json.loads(data_str)
                                
                                # Check for error in data
                                if isinstance(data, dict) and data.get("code") and data.get("code") != 0:
                                     logger.error(f"Trae API returned error data: {data}")
                                     pass

                                chunk = self._convert_chunk(data, model_response, event)
                                
                                # Skip chunks without choices (unless it's usage chunk)
                                # if "choices" not in chunk:
                                #     continue
                                    
                                yield chunk
                            except json.JSONDecodeError:
                                continue
                            finally:
                                # Reset event after data
                                event = None

        return CustomStreamWrapper(
            completion_stream=generator(),
            model=model_response.model,
            custom_llm_provider="trae",
            logging_obj=logging_obj
        )

    def _convert_chunk(self, data: Dict[str, Any], model_response: ModelResponse, event: Optional[str] = None) -> Any:
        # Convert Trae chunk to OpenAI chunk
        
        # 1. Usage chunk
        if event == "usage" or "prompt_tokens" in data:
            return ModelResponse(
                id="usage",
                object="chat.completion.chunk",
                created=0,
                model=model_response.model,
                choices=[],
                usage=Usage(**data),
                stream=True
            )
            
        # 2. Finish chunk
        if event == "finish" or "finish_reason" in data:
             return ModelResponse(
                id="finish",
                object="chat.completion.chunk",
                created=0,
                model=model_response.model,
                choices=[{
                    "index": 0,
                    "delta": {},
                    "finish_reason": data.get("finish_reason", "stop")
                }],
                stream=True
            )

        # 3. Content chunk
        content = data.get("response", "")
        reasoning = data.get("reasoning_content", "")
        
        delta = {}
        if content:
            delta["content"] = content
        if reasoning:
            delta["reasoning_content"] = reasoning
            
        return ModelResponse(
            id="chatcmpl-trae",
            object="chat.completion.chunk",
            created=0,
            model=model_response.model,
            choices=[{
                "index": 0,
                "delta": delta,
                "finish_reason": None
            }],
            stream=True
        )
