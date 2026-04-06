"""
Sider.ai chat completion handler.

Handles sync and async chat completion requests to the Sider API,
including streaming support.
"""
import json
from typing import Any, Callable, Optional, Union

import httpx
from httpx._config import Timeout

import litellm
from litellm._logging import verbose_logger
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.sider.chat.transformation import SiderChatConfig
from litellm.llms.sider.common_utils import SiderError, build_sider_headers
from litellm.types.utils import CustomStreamingDecoder, ModelResponse
from litellm.utils import CustomStreamWrapper, ModelResponse as LiteLLMModelResponse


class SiderChatCompletion:
    """Sider.ai chat completion handler."""

    def __init__(self, **kwargs):
        pass

    def _prepare_request(
        self,
        model: str,
        messages: list,
        api_key: Optional[str],
        api_base: Optional[str],
        optional_params: dict,
        headers: Optional[dict],
    ) -> tuple:
        """Prepare the Sider API request."""
        config = SiderChatConfig()

        # Get API key
        if api_key is None:
            api_key = config._get_api_key()

        # Get API base
        if api_base is None:
            api_base = config._get_api_base()

        # Build headers
        if headers is None:
            headers = build_sider_headers(api_key)

        # Convert OpenAI input to Sider payload
        payload = config.convert_openai_input_to_sider(
            model=model,
            messages=messages,
            optional_params=optional_params,
        )

        return api_base, headers, payload

    def completion(
        self,
        *,
        model: str,
        messages: list,
        api_base: Optional[str] = None,
        custom_llm_provider: str,
        custom_prompt_dict: dict,
        model_response: LiteLLMModelResponse,
        print_verbose: Callable,
        encoding,
        api_key: Optional[str] = None,
        logging_obj,
        optional_params: dict,
        acompletion=None,
        litellm_params=None,
        logger_fn=None,
        headers: Optional[dict] = None,
        timeout: Optional[Union[float, Timeout]] = None,
        client: Optional[Union[HTTPHandler, AsyncHTTPHandler]] = None,
        custom_endpoint: Optional[bool] = None,
        streaming_decoder: Optional[CustomStreamingDecoder] = None,
        fake_stream: bool = False,
    ):
        """Sync completion call to Sider API."""
        stream = optional_params.get("stream", False)

        api_base, headers, payload = self._prepare_request(
            model=model,
            messages=messages,
            api_key=api_key,
            api_base=api_base,
            optional_params=optional_params,
            headers=headers,
        )

        ## LOGGING
        logging_obj.pre_call(
            input=messages,
            api_key=api_key,
            additional_args={
                "complete_input_dict": payload,
                "api_base": api_base,
                "headers": headers,
            },
        )

        if acompletion is True:
            return self.acompletion(
                model=model,
                messages=messages,
                api_base=api_base,
                custom_llm_provider=custom_llm_provider,
                custom_prompt_dict=custom_prompt_dict,
                model_response=model_response,
                print_verbose=print_verbose,
                encoding=encoding,
                api_key=api_key,
                logging_obj=logging_obj,
                optional_params=optional_params,
                litellm_params=litellm_params,
                logger_fn=logger_fn,
                headers=headers,
                timeout=timeout,
                client=client,
                streaming_decoder=streaming_decoder,
                fake_stream=fake_stream,
            )

        if stream:
            return self._sync_stream(
                url=api_base,
                headers=headers,
                payload=payload,
                model=model,
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
                client=client,
                timeout=timeout,
            )
        else:
            return self._sync_non_stream(
                url=api_base,
                headers=headers,
                payload=payload,
                model=model,
                model_response=model_response,
                logging_obj=logging_obj,
                optional_params=optional_params,
                client=client,
                timeout=timeout,
            )

    async def acompletion(
        self,
        *,
        model: str,
        messages: list,
        api_base: Optional[str] = None,
        custom_llm_provider: str,
        custom_prompt_dict: dict,
        model_response: LiteLLMModelResponse,
        print_verbose: Callable,
        encoding,
        api_key: Optional[str] = None,
        logging_obj,
        optional_params: dict,
        litellm_params=None,
        logger_fn=None,
        headers: Optional[dict] = None,
        timeout: Optional[Union[float, Timeout]] = None,
        client: Optional[Union[HTTPHandler, AsyncHTTPHandler]] = None,
        streaming_decoder: Optional[CustomStreamingDecoder] = None,
        fake_stream: bool = False,
    ):
        """Async completion call to Sider API."""
        stream = optional_params.get("stream", False)

        api_base, headers, payload = self._prepare_request(
            model=model,
            messages=messages,
            api_key=api_key,
            api_base=api_base,
            optional_params=optional_params,
            headers=headers,
        )

        if stream:
            return await self._async_stream(
                url=api_base,
                headers=headers,
                payload=payload,
                model=model,
                logging_obj=logging_obj,
                custom_llm_provider=custom_llm_provider,
                client=client,
                timeout=timeout,
            )
        else:
            return await self._async_non_stream(
                url=api_base,
                headers=headers,
                payload=payload,
                model=model,
                model_response=model_response,
                logging_obj=logging_obj,
                optional_params=optional_params,
                client=client,
                timeout=timeout,
            )

    def _sync_stream(
        self,
        url: str,
        headers: dict,
        payload: dict,
        model: str,
        logging_obj,
        custom_llm_provider: str,
        client: Optional[HTTPHandler] = None,
        timeout: Optional[Union[float, Timeout]] = None,
    ):
        """Sync streaming response from Sider API."""
        if client is None:
            client = litellm.module_level_client or HTTPHandler()

        try:
            response = client.post(
                url=url,
                headers=headers,
                json=payload,
                stream=True,
                timeout=timeout,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise SiderError(
                status_code=e.response.status_code,
                message=e.response.text[:500],
                response=e.response,
            )
        except httpx.TimeoutException:
            raise SiderError(status_code=408, message="Timeout error occurred.")
        except Exception as e:
            raise SiderError(status_code=500, message=str(e))

        # LOGGING
        logging_obj.post_call(
            input=[],
            api_key="",
            original_response="streaming started",
            additional_args={"complete_input_dict": payload},
        )

        config = SiderChatConfig()
        stream_handler = config.get_model_response_iterator(
            streaming_response=response.iter_lines(),
            sync_stream=True,
            json_mode=False,
        )

        return CustomStreamWrapper(
            completion_stream=stream_handler,
            model=model,
            custom_llm_provider=custom_llm_provider,
            logging_obj=logging_obj,
        )

    async def _async_stream(
        self,
        url: str,
        headers: dict,
        payload: dict,
        model: str,
        logging_obj,
        custom_llm_provider: str,
        client: Optional[AsyncHTTPHandler] = None,
        timeout: Optional[Union[float, Timeout]] = None,
    ):
        """Async streaming response from Sider API."""
        if client is None:
            client = litellm.module_level_aclient

        try:
            response = await client.post(
                url=url,
                headers=headers,
                json=payload,
                stream=True,
                timeout=timeout,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise SiderError(
                status_code=e.response.status_code,
                message=e.response.text[:500],
                response=e.response,
            )
        except httpx.TimeoutException:
            raise SiderError(status_code=408, message="Timeout error occurred.")
        except Exception as e:
            raise SiderError(status_code=500, message=str(e))

        logging_obj.post_call(
            input=[],
            api_key="",
            original_response="streaming started",
            additional_args={"complete_input_dict": payload},
        )

        config = SiderChatConfig()
        stream_handler = config.get_model_response_iterator(
            streaming_response=response.aiter_lines(),
            sync_stream=False,
            json_mode=False,
        )

        return CustomStreamWrapper(
            completion_stream=stream_handler,
            model=model,
            custom_llm_provider=custom_llm_provider,
            logging_obj=logging_obj,
        )

    def _sync_non_stream(
        self,
        url: str,
        headers: dict,
        payload: dict,
        model: str,
        model_response: LiteLLMModelResponse,
        logging_obj,
        optional_params: dict,
        client: Optional[HTTPHandler] = None,
        timeout: Optional[Union[float, Timeout]] = None,
    ):
        """Sync non-streaming response from Sider API."""
        # Always use streaming internally to capture events
        payload["stream"] = True

        if client is None:
            client = litellm.module_level_client or HTTPHandler()

        try:
            response = client.post(
                url=url,
                headers=headers,
                json=payload,
                stream=True,
                timeout=timeout,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise SiderError(
                status_code=e.response.status_code,
                message=e.response.text[:500],
                response=e.response,
            )
        except httpx.TimeoutException:
            raise SiderError(status_code=408, message="Timeout error occurred.")
        except Exception as e:
            raise SiderError(status_code=500, message=str(e))

        config = SiderChatConfig()
        return config._transform_response(
            model=model,
            response=response,
            model_response=model_response,
            logging_obj=logging_obj,
            request_data=payload,
            messages=[],
            optional_params=optional_params,
            litellm_params={},
            encoding=None,
        )

    async def _async_non_stream(
        self,
        url: str,
        headers: dict,
        payload: dict,
        model: str,
        model_response: LiteLLMModelResponse,
        logging_obj,
        optional_params: dict,
        client: Optional[AsyncHTTPHandler] = None,
        timeout: Optional[Union[float, Timeout]] = None,
    ):
        """Async non-streaming response from Sider API."""
        payload["stream"] = True

        if client is None:
            client = litellm.module_level_aclient

        try:
            response = await client.post(
                url=url,
                headers=headers,
                json=payload,
                stream=True,
                timeout=timeout,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise SiderError(
                status_code=e.response.status_code,
                message=e.response.text[:500],
                response=e.response,
            )
        except httpx.TimeoutException:
            raise SiderError(status_code=408, message="Timeout error occurred.")
        except Exception as e:
            raise SiderError(status_code=500, message=str(e))

        config = SiderChatConfig()
        return config._transform_response(
            model=model,
            response=response,
            model_response=model_response,
            logging_obj=logging_obj,
            request_data=payload,
            messages=[],
            optional_params=optional_params,
            litellm_params={},
            encoding=None,
        )
