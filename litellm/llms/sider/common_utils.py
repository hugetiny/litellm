"""
Sider.ai common utilities - error handling, model info, headers.
"""
import os
import uuid
from typing import Optional

import httpx

from litellm.llms.base_llm.chat.transformation import BaseLLMException


class SiderError(BaseLLMException):
    """Custom exception for Sider API errors."""

    def __init__(
        self,
        status_code: int,
        message: str,
        headers: Optional[httpx.Headers] = None,
        request: Optional[httpx.Request] = None,
        response: Optional[httpx.Response] = None,
        body: Optional[dict] = None,
    ):
        super().__init__(
            status_code=status_code,
            message=message,
            headers=headers,
            request=request,
            response=response,
            body=body,
        )


def build_sider_headers(api_key: str) -> dict:
    """Build headers for Sider API requests (/api/chat/v1/completions)."""
    return {
        "Accept": "*/*",
        "Accept-Encoding": "gzip, deflate, br, zstd",
        "Accept-Language": "zh-CN,zh;q=0.9,en,en-US;q=0.8",
        "Cache-Control": "no-cache",
        "Origin": "chrome-extension://dhoenijjpgpeimemopealfcbiecgceod",
        "Pragma": "no-cache",
        "Sec-Fetch-Dest": "empty",
        "Sec-Fetch-Mode": "cors",
        "Sec-Fetch-Site": "none",
        "sec-ch-ua": '"Chromium";v="146", "Not-A.Brand";v="24", "Microsoft Edge";v="146"',
        "sec-ch-ua-mobile": "?0",
        "sec-ch-ua-platform": '"Windows"',
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/146.0.0.0 Safari/537.36 Edg/146.0.0.0"
        ),
        "x-app-name": "ChitChat_Web",
        "x-app-version": "1.0.0",
        "x-time-zone": "Asia/Shanghai",
        "x-trace-id": str(uuid.uuid4()),
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


def estimate_tokens(text: str) -> int:
    """Estimate token count using a 4:1 character-to-token ratio."""
    return max(1, len(text) // 4)
