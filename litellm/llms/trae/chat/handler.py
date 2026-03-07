
import json
import logging
import asyncio
import re
import uuid
from typing import Optional, Union, List, Dict, Any, AsyncIterator
import httpx
from ...base import BaseLLM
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
    def __init__(self, app_type: str = "auto") -> None:
        """
        Initialize TraeChat handler.

        Args:
            app_type: "cn" for Trae CN (国内版), "intl" for Trae International, "auto" to auto-detect
        """
        super().__init__()
        from ..auth import CredentialsManager
        self.credentials_manager = CredentialsManager.get_instance(app_type)
        self._app_type = app_type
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

    def _build_tool_system_prompt(self, tools: List[Dict[str, Any]]) -> str:
        """Build system prompt to enable tool calling for Trae models."""
        if not tools:
            return ""

        tool_descriptions = []
        for tool in tools:
            if isinstance(tool, dict) and "function" in tool:
                fn = tool["function"]
                name = fn.get("name", "unknown")
                desc = fn.get("description", "")
                params = fn.get("parameters", {})

                # Build parameter description
                param_desc = ""
                if isinstance(params, dict) and "properties" in params:
                    props = params["properties"]
                    param_list = []
                    for param_name, param_info in props.items():
                        param_type = param_info.get("type", "string") if isinstance(param_info, dict) else "string"
                        param_list.append(f"{param_name} ({param_type})")
                    if param_list:
                        param_desc = ", ".join(param_list)

                tool_desc = f"- {name}"
                if desc:
                    tool_desc += f": {desc}"
                if param_desc:
                    tool_desc += f". Parameters: {param_desc}"
                tool_descriptions.append(tool_desc)

        if not tool_descriptions:
            return ""

        prompt = """You are an AI assistant with tool calling capabilities. When you need to perform actions like reading files, running commands, searching the web, or other operations, use the following XML format:

<tool>tool_name</tool>
<parameter1>value1</parameter1>
<parameter2>value2</parameter2>

Available tools:
"""
        prompt += "\n".join(tool_descriptions)
        prompt += """

Important:
- Use the exact tool name from the list above
- Include all required parameters
- Do not add extra text when using tools, just the XML format
- Only use tools when necessary

Example:
<tool>bash</tool>
<command>ls -la</command>

Remember: When you need to take action, output ONLY the XML format shown above."""

        return prompt

    def _convert_messages(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        # Convert standard OpenAI messages to Trae format
        # Trae expects content to be a list of dicts for some reason, or at least supports it

        result: List[Dict[str, Any]] = []

        # Add tool system prompt if tools are provided
        if tools:
            tool_prompt = self._build_tool_system_prompt(tools)
            if tool_prompt:
                # Check if there's already a system message
                has_system = any(msg.get("role") == "system" for msg in messages)
                if has_system:
                    # Prepend to existing system message
                    for msg in messages:
                        if msg.get("role") == "system":
                            content = msg.get("content", "")
                            msg["content"] = tool_prompt + "\n\n" + content
                            break
                else:
                    # Insert system message at the beginning
                    result.append({
                        "role": "system",
                        "content": [{"type": "text", "text": tool_prompt}]
                    })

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

    def _normalize_path(self, raw_path: str) -> str:
        return raw_path.strip().strip("`\"' ").rstrip("。,.")

    def _get_forced_tool_name(self, optional_params: Optional[dict]) -> Optional[str]:
        if not optional_params:
            return None
        tool_choice = optional_params.get("tool_choice")
        if isinstance(tool_choice, dict):
            fn = tool_choice.get("function", {})
            if isinstance(fn, dict):
                name = fn.get("name")
                if isinstance(name, str) and name:
                    return name
        if isinstance(tool_choice, str) and tool_choice not in ("auto", "none", "required"):
            return tool_choice
        return None

    def _extract_user_hints(self, user_text: str) -> Dict[str, Any]:
        hints: Dict[str, Any] = {}
        if not user_text:
            return hints

        path_match = re.search(r"(/[^`\s\"']+)", user_text)
        if path_match:
            hints["path"] = self._normalize_path(path_match.group(1))

        quoted = re.search(r"[`\"']([^`\"']+)[`\"']\s*写入", user_text)
        if quoted:
            hints["content"] = quoted.group(1)
        else:
            plain = re.search(r"把\s*([^\s]+)\s*写入", user_text)
            if plain:
                hints["content"] = plain.group(1).strip("`\"'")

        search_match = re.search(r"(?:搜索|search)\s*([^\n]+)", user_text, flags=re.I)
        if search_match:
            hints["query"] = search_match.group(1).strip().rstrip("。")

        return hints

    def _coerce_tool_args(
        self,
        tool_name: str,
        args: Dict[str, Any],
        optional_params: Optional[dict],
        user_text: str,
    ) -> Dict[str, Any]:
        coerced = dict(args) if isinstance(args, dict) else {}
        user_hints = self._extract_user_hints(user_text)

        if tool_name == "write_file":
            if "content" not in coerced and "data" in coerced:
                coerced["content"] = coerced["data"]
            if "content" not in coerced and "text" in coerced:
                coerced["content"] = coerced["text"]

        if "path" in coerced and isinstance(coerced["path"], str):
            coerced["path"] = self._normalize_path(coerced["path"])
        if "path" not in coerced and "path" in user_hints:
            coerced["path"] = user_hints["path"]
        if "content" not in coerced and "content" in user_hints:
            coerced["content"] = user_hints["content"]
        if "query" not in coerced and "query" in user_hints:
            coerced["query"] = user_hints["query"]

        # keep only fields from declared schema when available
        if optional_params:
            for tool in optional_params.get("tools", []):
                fn = tool.get("function", {}) if isinstance(tool, dict) else {}
                if fn.get("name") == tool_name:
                    props = (
                        fn.get("parameters", {}).get("properties", {})
                        if isinstance(fn.get("parameters"), dict)
                        else {}
                    )
                    if isinstance(props, dict) and props:
                        coerced = {k: v for k, v in coerced.items() if k in props}
                    required = (
                        fn.get("parameters", {}).get("required", [])
                        if isinstance(fn.get("parameters"), dict)
                        else []
                    )
                    for r in required if isinstance(required, list) else []:
                        if r not in coerced and r in user_hints:
                            coerced[r] = user_hints[r]
                    break

        return coerced

    def _extract_tool_call_from_text(
        self, text: str, optional_params: Optional[dict], user_text: str
    ) -> Optional[Dict[str, Any]]:
        if not text or not optional_params:
            return None
        tools = optional_params.get("tools") or []
        if not tools:
            return None

        tool_names = {
            t.get("function", {}).get("name")
            for t in tools
            if isinstance(t, dict)
        }
        tool_names = {n for n in tool_names if n}
        if not tool_names:
            return None

        forced_tool = self._get_forced_tool_name(optional_params)

        def _build_call(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
            final_name = forced_tool or name
            final_args = self._coerce_tool_args(
                tool_name=final_name,
                args=args,
                optional_params=optional_params,
                user_text=user_text,
            )
            return {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": final_name,
                    "arguments": json.dumps(final_args, ensure_ascii=False),
                },
            }

        # Case 1: fenced json {"name":"...","arguments":"{...}"}
        fenced = re.search(r"```json\s*(\{.*?\})\s*```", text, flags=re.S)
        if fenced:
            try:
                parsed = json.loads(fenced.group(1))
                name = parsed.get("name")
                raw_args = parsed.get("arguments", "{}")
                if isinstance(raw_args, str):
                    args = json.loads(raw_args)
                else:
                    args = raw_args if isinstance(raw_args, dict) else {}
                if name in tool_names:
                    return _build_call(name, args)
            except Exception:
                pass

        # Case 2: XML invoke format
        # <invoke name="read_file"><arg name="path">/tmp/a</arg></invoke>
        invoke = re.search(r'<invoke\s+name="([^"]+)">(.*?)</invoke>', text, flags=re.S)
        if invoke:
            name = invoke.group(1).strip()
            if name in tool_names:
                args: Dict[str, Any] = {}
                for m in re.finditer(
                    r'<arg\s+name="([^"]+)">(.*?)</arg>', invoke.group(2), flags=re.S
                ):
                    args[m.group(1).strip()] = m.group(2).strip()
                return _build_call(name, args)

        # Case 3: tag format
        # <tool>web_search</tool><query>LiteLLM</query>
        tool_tag = re.search(r"<tool>\s*([^<]+)\s*</tool>", text, flags=re.S)
        if tool_tag:
            name = tool_tag.group(1).strip()
            if name in tool_names:
                args: Dict[str, Any] = {}
                query_tag = re.search(r"<query>\s*(.*?)\s*</query>", text, flags=re.S)
                if query_tag:
                    args["query"] = query_tag.group(1).strip()
                return _build_call(name, args)

        # Case 4: heuristic parse from natural language text
        if "read_file" in tool_names and ("read_file" in text or "读取" in text):
            m = re.search(r"(/[^`\"\\s]+)", text)
            if m:
                return _build_call("read_file", {"path": m.group(1).strip()})

        if "write_file" in tool_names and ("write_file" in text or "写入" in text):
            p = re.search(r"写入\s*[`\"]?([^`\"\s]+)[`\"]?", text)
            c = re.search(r"[`\"]([^`\"]+)[`\"]\s*写入", text)
            args: Dict[str, Any] = {}
            if p:
                args["path"] = p.group(1).strip()
            if c:
                args["content"] = c.group(1).strip()
            if args:
                return _build_call("write_file", args)

        if "web_search" in tool_names and ("web_search" in text or "搜索" in text):
            q = re.search(r"(?:搜索|search)\s*([A-Za-z0-9_\-\.]+)", text)
            if q:
                return _build_call("web_search", {"query": q.group(1).strip()})

        # Case 5: forced tool fallback from user hints
        if forced_tool and forced_tool in tool_names:
            return _build_call(forced_tool, {})

        return None

    def completion(self, *args, **kwargs):
        from litellm.litellm_core_utils.asyncify import run_async_function
        optional_params = kwargs.get('optional_params', {})
        is_stream = optional_params.get('stream', False) if optional_params else False

        if is_stream:
            # For streaming, we need to handle the async generator specially
            # Run acompletion in an event loop and yield from the result synchronously
            import concurrent.futures

            def run_async_stream():
                """Run acompletion in a new event loop and return the stream wrapper."""
                new_loop = asyncio.new_event_loop()
                try:
                    asyncio.set_event_loop(new_loop)
                    result = new_loop.run_until_complete(self.acompletion(*args, **kwargs))
                    return result
                finally:
                    new_loop.close()
                    asyncio.set_event_loop(None)

            # Run in a separate thread to avoid blocking
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(run_async_stream)
                stream_wrapper = future.result()

            # Return a synchronous wrapper that consumes the async stream
            return self._wrap_async_stream(stream_wrapper)
        else:
            return run_async_function(self.acompletion, *args, **kwargs)

    def _wrap_async_stream(self, stream_wrapper):
        """Convert an async CustomStreamWrapper to a synchronous one."""
        import concurrent.futures
        import queue
        import threading

        result_queue = queue.Queue()
        exception_queue = queue.Queue()

        def consume_stream():
            """Consume the async stream in a separate thread."""
            async def async_consume():
                try:
                    async for chunk in stream_wrapper:
                        result_queue.put(chunk)
                except Exception as e:
                    exception_queue.put(e)
                finally:
                    result_queue.put(None)  # Sentinel

            loop = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(loop)
                loop.run_until_complete(async_consume())
            finally:
                loop.close()

        # Start consumer thread
        consumer_thread = threading.Thread(target=consume_stream)
        consumer_thread.daemon = True
        consumer_thread.start()

        # Synchronous generator
        def sync_generator():
            while True:
                chunk = result_queue.get()
                if chunk is None:
                    break
                yield chunk
            # Check for exceptions
            if not exception_queue.empty():
                raise exception_queue.get()

        # Create a new CustomStreamWrapper with the sync generator
        return CustomStreamWrapper(
            completion_stream=sync_generator(),
            model=stream_wrapper.model,
            custom_llm_provider=stream_wrapper.custom_llm_provider,
            logging_obj=stream_wrapper.logging_obj,
        )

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
        
        converted_messages = self._convert_messages(messages, optional_params.get("tools") if optional_params else None)
        
        # Strip trae/ or trae_intl/ prefix if present
        model_name = model
        if model.startswith("trae/"):
            model_name = model.split("/", 1)[1]
        elif model.startswith("trae_intl/"):
            model_name = model.split("/", 1)[1]

        # Model name mapping for Trae International
        # Map common names to Trae's internal model names
        model_name_map = {
            "gemini-3-flash": "gemini-2.0-flash",
            "gemini-3-pro": "gemini-2.0-pro",
            "gpt-5.2-codex": "claude-3-5-sonnet",
        }

        # Apply mapping if the model is in the map
        trae_model_name = model_name_map.get(model_name, model_name)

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

        # Use optional_params from acompletion parameter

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
            # Use mapped model name for Trae API
            payload = {
                "model_name": trae_model_name,
                "messages": converted_messages,
                "stream": True, # Always stream
            }

        # Note: Trae API doesn't accept tools in the payload (causes 400 error)
        # Tools are handled via system prompt injection in _convert_messages
        # and tool calls are extracted from model's XML response
            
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

        # Extract user text for tool call detection
        user_text = ""
        if messages and len(messages) > 0:
            last_user = next((m for m in reversed(messages) if m.get("role") == "user"), None)
            if last_user is not None:
                c = last_user.get("content", "")
                if isinstance(c, str):
                    user_text = c

        logger.debug(f"Sending payload to {url}: {json.dumps(payload)}")
        stream_wrapper = await self._streaming_request(
            url, req_headers, payload, model_response, logging_obj,
            optional_params=optional_params, user_text=user_text
        )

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

        # Construct final response (user_text already computed above)
        extracted_tool_call = self._extract_tool_call_from_text(
            full_content, optional_params, user_text
        )
        if extracted_tool_call is not None:
            message = Message(content=None, role="assistant", tool_calls=[extracted_tool_call])
            finish_reason = "tool_calls"
        else:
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
        optional_params: Optional[dict] = None,
        user_text: str = "",
    ) -> CustomStreamWrapper:
        # Track accumulated content for tool call detection in streaming mode
        accumulated_content = []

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
                                # Check for tool calls in accumulated content
                                if optional_params and accumulated_content:
                                    full_content = "".join(accumulated_content)
                                    extracted_tool = self._extract_tool_call_from_text(
                                        full_content, optional_params, user_text
                                    )
                                    if extracted_tool:
                                        # Return final chunk with tool_calls
                                        yield ModelResponse(
                                            id="chatcmpl-trae",
                                            object="chat.completion.chunk",
                                            created=0,
                                            model=model_response.model,
                                            choices=[{
                                                "index": 0,
                                                "delta": {
                                                    "tool_calls": [extracted_tool]
                                                },
                                                "finish_reason": "tool_calls"
                                            }],
                                            stream=True
                                        )
                                        yield model_response
                                        break
                                yield model_response
                                break

                            try:
                                data = json.loads(data_str)

                                # Check for error in data
                                if isinstance(data, dict) and data.get("code") and data.get("code") != 0:
                                     logger.error(f"Trae API returned error data: {data}")
                                     pass

                                # Check if this is a finish chunk
                                is_finish = event == "finish" or "finish_reason" in data

                                # Accumulate content for tool call detection
                                content = data.get("response", "")
                                if content:
                                    accumulated_content.append(content)

                                # If this is a finish chunk, check for tool calls
                                if is_finish and optional_params and accumulated_content:
                                    full_content = "".join(accumulated_content)
                                    extracted_tool = self._extract_tool_call_from_text(
                                        full_content, optional_params, user_text
                                    )
                                    if extracted_tool:
                                        # Return chunk with tool_calls instead of normal finish
                                        yield ModelResponse(
                                            id="chatcmpl-trae",
                                            object="chat.completion.chunk",
                                            created=0,
                                            model=model_response.model,
                                            choices=[{
                                                "index": 0,
                                                "delta": {
                                                    "tool_calls": [extracted_tool]
                                                },
                                                "finish_reason": "tool_calls"
                                            }],
                                            stream=True
                                        )
                                        continue  # Skip the normal finish chunk

                                chunk = self._convert_chunk(data, model_response, event)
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
