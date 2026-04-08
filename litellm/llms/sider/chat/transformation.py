"""
Translate from OpenAI's `/v1/chat/completions` to Sider.ai's completion API.

Sider.ai provides access to multiple LLMs (GPT, Claude, Gemini, etc.) through
a single unified API endpoint. This provider transforms OpenAI-format requests
into Sider's native format and converts responses back to OpenAI format.
"""
import json
import re
import uuid
from contextvars import ContextVar
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import httpx

import litellm
from litellm._logging import verbose_logger
from litellm.llms.base_llm.base_model_iterator import BaseModelResponseIterator
from litellm.llms.base_llm.chat.transformation import BaseConfig, BaseLLMException
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionToolCallChunk,
    ChatCompletionToolCallFunctionChunk,
)
from litellm.types.utils import (
    GenericStreamingChunk,
    ModelResponse,
    ModelResponseStream,
    Usage,
)
from litellm.utils import ModelResponse as LiteLLMModelResponse

from ..common_utils import SiderError, build_sider_headers, estimate_tokens

# Tool call emulation tags — Claude naturally understands this XML-ish format
TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"

# Sider API configuration
SIDER_API_BASE = "https://sider.ai/api/chat/v1/completions"
SIDER_APP_NAME = "ChitChat_Web"
SIDER_APP_VERSION = "1.0.0"
SIDER_TIMEZONE = "Asia/Shanghai"
SIDER_ORIGIN = "https://sider.ai"
SIDER_PROMPT_BUDGET = 39_000
SIDER_TOTAL_PROMPT_CHAR_LIMIT = 44_000
SIDER_TOTAL_PROMPT_WORD_LIMIT = 6_000
SIDER_MAX_SYSTEM_CHARS = 3_000
SIDER_MAX_SYSTEM_WORDS = 500
SIDER_USER_INPUT_CHAR_LIMIT = 8_000
SIDER_USER_INPUT_WORD_LIMIT = 1_500
SIDER_TOOL_RESULT_CHAR_LIMIT = 20_000
SIDER_TOOL_RESULT_WORD_LIMIT = 2_000

# Claude Code drives the Anthropic Messages bridge with large system prompts,
# tool schemas, and tool results. Keep this path materially below Sider's
# undocumented word-count rejection threshold.
SIDER_CLAUDE_PROMPT_BUDGET = 26_000
SIDER_CLAUDE_TOTAL_PROMPT_CHAR_LIMIT = 30_000
SIDER_CLAUDE_TOTAL_PROMPT_WORD_LIMIT = 4_000
SIDER_CLAUDE_MAX_SYSTEM_CHARS = 1_500
SIDER_CLAUDE_MAX_SYSTEM_WORDS = 250
SIDER_CLAUDE_USER_INPUT_CHAR_LIMIT = 6_000
SIDER_CLAUDE_USER_INPUT_WORD_LIMIT = 900
SIDER_CLAUDE_TOOL_RESULT_CHAR_LIMIT = 8_000
SIDER_CLAUDE_TOOL_RESULT_WORD_LIMIT = 1_000

# Sider rejects dense code/log prompts by word count before hitting its raw
# character ceiling, so enforce a separate non-whitespace token budget.
_NON_WHITESPACE_TOKEN_PATTERN = re.compile(r"\S+")
_TRANSCRIPT_MARKER_PREFIX = re.compile(r"^[⏺⎿]\s*")
_NOISY_TOOL_RESULT_LINE_PATTERNS = (
    re.compile(r"^\(No output\)$", re.IGNORECASE),
    re.compile(r"^Entered plan mode$", re.IGNORECASE),
    re.compile(
        r"^Claude is now exploring and designing an implementation approach\.$",
        re.IGNORECASE,
    ),
    re.compile(r"^Invalid tool parameters$", re.IGNORECASE),
    re.compile(r"^Cancelled: parallel tool call .+$", re.IGNORECASE),
    re.compile(r"^Bash\(.+\)$", re.IGNORECASE),
    re.compile(
        r"^Read \d+ files?(?:, listed \d+ directories?)?(?: \(ctrl\+o to expand\))?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^Listed \d+ directories?(?: \(ctrl\+o to expand\))?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^Searched for \d+ patterns?(?:, read \d+ files?)?(?:, listed \d+ directories?)?(?: \(ctrl\+o to expand\))?$",
        re.IGNORECASE,
    ),
)
SIDER_EMPTY_TOOL_RESULT_PLACEHOLDER = "[Tool completed with no textual output.]"

# Anthropic model ID -> Sider model ID
# Sider's available model names verified against their API
MODEL_MAP: Dict[str, str] = {
    # Claude Haiku
    "claude-3-haiku-20240307": "claude-3-haiku",
    "claude-3.5-haiku-latest": "claude-3.5-haiku",
    "claude-haiku-4-5-latest": "claude-haiku-4.5",
    "claude-haiku-4-5-20251015": "claude-haiku-4.5",
    # Claude Sonnet
    "claude-3.5-sonnet-20241022": "claude-3.5-sonnet",
    "claude-sonnet-4-20250514": "claude-sonnet-4",
    "claude-sonnet-4.5-latest": "claude-sonnet-4.6",
    "claude-sonnet-4-5-latest": "claude-sonnet-4.6",
    "claude-sonnet-4.6": "claude-sonnet-4.6",
    "claude-sonnet-4.6-latest": "claude-sonnet-4.6",
    "claude-sonnet-4-6-latest": "claude-sonnet-4.6",
    # Claude Opus
    "claude-opus-4-20250414": "claude-opus-4",
    "claude-opus-4.5-latest": "claude-opus-4.6",
    "claude-opus-4-5-latest": "claude-opus-4.6",
    "claude-opus-4.6": "claude-opus-4.6",
    "claude-opus-4.6-latest": "claude-opus-4.6",
    "claude-opus-4-6-latest": "claude-opus-4.6",
    "claude-3-opus-20240229": "claude-opus-4.6",
    # GPT
    "gpt-4o": "gpt-4o",
    "gpt-4o-2024-05-13": "gpt-4o",
    "gpt-4.1": "gpt-4.1",
    "gpt-4.1-2025-04-14": "gpt-4.1",
    "gpt-4.1-mini": "gpt-4.1-mini",
    "gpt-4.1-mini-2025-04-14": "gpt-4.1-mini",
    "gpt-4.1-nano": "gpt-4.1-nano",
    "gpt-4.1-nano-2025-04-14": "gpt-4.1-nano",
    "gpt-5": "gpt-5",
    "gpt-5-2025-08-07": "gpt-5",
    "gpt-5-mini": "gpt-5-mini",
    "gpt-5-mini-2025-08-07": "gpt-5-mini",
    "gpt-5-nano": "gpt-5-nano",
    "gpt-5-nano-2025-08-07": "gpt-5-nano",
    "gpt-5.4-mini": "gpt-5.4-mini",
    # Gemini
    "gemini-2.0-flash-001": "gemini-2.0-flash",
    "gemini-2.5-pro": "gemini-2.5-pro",
    "gemini-2.5-flash": "gemini-2.5-flash",
    "gemini-2.5-flash-2025-07-23": "gemini-2.5-flash",
}

# Short model name mapping
SHORT_MODEL_MAP: Dict[str, str] = {
    "claude-3-haiku": "claude-3-haiku",
    "claude-3.5-haiku": "claude-3.5-haiku",
    "claude-haiku-4-5": "claude-haiku-4.5",
    "claude-haiku-4.5-latest": "claude-haiku-4.5",
    "claude-3.5-sonnet": "claude-3.5-sonnet",
    "claude-sonnet-4": "claude-sonnet-4",
    "claude-sonnet-4.5": "claude-sonnet-4.6",
    "claude-sonnet-4.5-latest": "claude-sonnet-4.6",
    "claude-sonnet-4-5": "claude-sonnet-4.6",
    "claude-sonnet-4-5-latest": "claude-sonnet-4.6",
    "claude-sonnet-4.6": "claude-sonnet-4.6",
    "claude-sonnet-4.6-latest": "claude-sonnet-4.6",
    "claude-sonnet-4-6": "claude-sonnet-4.6",
    "claude-sonnet-4-6-latest": "claude-sonnet-4.6",
    "claude-opus-4": "claude-opus-4",
    "claude-opus-4.5": "claude-opus-4.6",
    "claude-opus-4.5-latest": "claude-opus-4.6",
    "claude-opus-4-5": "claude-opus-4.6",
    "claude-opus-4-5-latest": "claude-opus-4.6",
    "claude-opus-4.6": "claude-opus-4.6",
    "claude-opus-4.6-latest": "claude-opus-4.6",
    "claude-opus-4-6": "claude-opus-4.6",
    "claude-opus-4-6-latest": "claude-opus-4.6",
    "gpt-4o": "gpt-4o",
    "gpt-4.1": "gpt-4.1",
    "gpt-4.1-mini": "gpt-4.1-mini",
    "gpt-4.1-nano": "gpt-4.1-nano",
    "gpt-5": "gpt-5",
    "gpt-5-mini": "gpt-5-mini",
    "gpt-5-nano": "gpt-5-nano",
    "gpt-5.4-mini": "gpt-5.4-mini",
    "gemini-2.0-flash": "gemini-2.0-flash",
    "gemini-2.5-pro": "gemini-2.5-pro",
    "gemini-2.5-flash": "gemini-2.5-flash",
}

# Sider native models (basic + advanced)
SIDER_BASIC_MODELS = [
    "sider",  # Sider Fusion
    "gpt-4o-mini",
    "claude-3-haiku",
    "claude-3.5-haiku",
    "gemini-1.5-flash",
    "gemini-2.0-flash",
    "llama-3",
    "llama-3.3-70b",
    "deepseek-chat",
    "deepseek-r1-distill-llama-70b",
]

SIDER_ADVANCED_MODELS = [
    "gpt-4o",
    "claude-3.5-sonnet",
    "gemini-1.5-pro",
    "llama-3.1-405b",
    "o1-mini",
    "o1",
    "deepseek-reasoner",
    "claude-sonnet-4",
    "claude-opus-4",
    "gemini-2.5-pro",
    "claude-haiku-4.5",
    "claude-sonnet-4.6",
    "claude-opus-4.6",
    "gpt-4.1",
    "gpt-4.1-mini",
    "gpt-4.1-nano",
    "gpt-5",
    "gpt-5-mini",
    "gpt-5-nano",
    "gpt-5.4-mini",
    "gemini-2.5-flash",
]


def model_to_sider(model: str) -> str:
    """Convert an OpenAI/Anthropic model ID to a Sider model ID."""
    return MODEL_MAP.get(model) or SHORT_MODEL_MAP.get(model) or model


def extract_text_content(content: Any) -> str:
    """Extract plain text from message content."""
    if isinstance(content, str):
        return _sanitize_tool_result_text_for_prompt(content)
    if isinstance(content, list):
        parts = []
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type", "")
            if btype == "text":
                parts.append(block.get("text", ""))
            elif btype == "tool_result":
                result_text = block.get("content", "")
                if isinstance(result_text, str):
                    parts.append(result_text)
                elif isinstance(result_text, list):
                    for tb in result_text:
                        if not isinstance(tb, dict):
                            continue
                        if tb.get("type") == "text":
                            parts.append(tb.get("text", ""))
        return _sanitize_tool_result_text_for_prompt("\n".join(parts))
    return _sanitize_tool_result_text_for_prompt(str(content))


def extract_latest_text_block_content(content: Any) -> str:
    """Extract the most recent text block from mixed content, falling back to tool results."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        latest_text = ""
        tool_result_parts: List[str] = []
        for block in content:
            if not isinstance(block, dict):
                continue

            btype = block.get("type", "")
            if btype == "text":
                text = block.get("text", "")
                if text:
                    latest_text = text
            elif btype == "tool_result":
                result_text = block.get("content", "")
                if isinstance(result_text, str):
                    tool_result_parts.append(result_text)
                elif isinstance(result_text, list):
                    for tb in result_text:
                        if not isinstance(tb, dict):
                            continue
                        if tb.get("type") == "text":
                            tool_result_parts.append(tb.get("text", ""))

        if latest_text:
            return latest_text
        return _sanitize_tool_result_text_for_prompt("\n".join(tool_result_parts))
    return str(content)


def _normalize_prompt_transcript_line(line: str) -> str:
    """Collapse UI marker prefixes so transcript summary lines match reliably."""
    normalized_line = line.strip()
    while normalized_line:
        updated_line = _TRANSCRIPT_MARKER_PREFIX.sub("", normalized_line, count=1)
        if updated_line == normalized_line:
            break
        normalized_line = updated_line.strip()
    return " ".join(normalized_line.split())


def _strip_prompt_transcript_noise(text: str) -> str:
    """Remove CLI transcript scaffolding while preserving meaningful content."""
    filtered_lines: List[str] = []
    for raw_line in text.splitlines():
        if _is_noisy_tool_result_line(raw_line):
            continue
        filtered_lines.append(raw_line.rstrip())
    return "\n".join(filtered_lines).strip()


def _is_noisy_tool_result_line(line: str) -> bool:
    """Detect transcript summary lines that add no useful tool context."""
    normalized_line = _normalize_prompt_transcript_line(line)
    if not normalized_line:
        return False
    return any(
        pattern.match(normalized_line)
        for pattern in _NOISY_TOOL_RESULT_LINE_PATTERNS
    )


def _sanitize_tool_result_text_for_prompt(text: str) -> str:
    """Drop non-semantic CLI transcript noise from tool results."""
    if not text or not text.strip():
        return SIDER_EMPTY_TOOL_RESULT_PLACEHOLDER

    filtered_text = _strip_prompt_transcript_noise(text)
    if filtered_text:
        return filtered_text

    return SIDER_EMPTY_TOOL_RESULT_PLACEHOLDER


def _sanitize_assistant_text_for_prompt(text: str) -> str:
    """Remove Claude Code UI transcript lines from assistant history turns."""
    if not text or not text.strip():
        return ""
    return _strip_prompt_transcript_noise(text)


def _summarize_tool_argument_value(value: Any, *, max_chars: int = 80) -> str:
    """Render a compact tool argument value for prompt history."""
    if isinstance(value, str):
        compact = " ".join(value.split())
        return json.dumps(
            _truncate_text_keep_edges(compact, max_chars), ensure_ascii=False
        )
    if isinstance(value, (int, float, bool)) or value is None:
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        if not value:
            return "[]"
        if all(not isinstance(item, (dict, list)) for item in value[:3]):
            items = [
                _summarize_tool_argument_value(item, max_chars=max_chars // 2)
                for item in value[:3]
            ]
            if len(value) > 3:
                items.append("...")
            return "[" + ", ".join(items) + "]"
        return f"[{len(value)} items]"
    if isinstance(value, dict):
        return "{}" if not value else "{...}"
    return json.dumps(
        _truncate_text_keep_edges(str(value), max_chars), ensure_ascii=False
    )


def _summarize_tool_arguments_for_prompt(arguments: Any) -> str:
    """Compress tool-call arguments so history keeps intent, not raw payloads."""
    parsed_arguments = arguments
    if isinstance(parsed_arguments, str):
        stripped_arguments = parsed_arguments.strip()
        if not stripped_arguments:
            return ""
        try:
            parsed_arguments = _load_json_lenient(stripped_arguments)
        except json.JSONDecodeError:
            return _truncate_text_keep_edges(" ".join(stripped_arguments.split()), 160)

    if isinstance(parsed_arguments, dict):
        parts: List[str] = []
        for index, (key, value) in enumerate(parsed_arguments.items()):
            if index >= 4:
                parts.append("...")
                break
            parts.append(f"{key}={_summarize_tool_argument_value(value)}")
        return _truncate_text_keep_edges(", ".join(parts), 240)

    if isinstance(parsed_arguments, list):
        return _truncate_text_keep_edges(
            _summarize_tool_argument_value(parsed_arguments, max_chars=160),
            160,
        )

    return _truncate_text_keep_edges(str(parsed_arguments), 160)


def _format_tool_call_for_prompt(name: str, arguments: Any) -> str:
    """Render prior tool calls as compact conversational context."""
    tool_name = name or "tool"
    argument_summary = _summarize_tool_arguments_for_prompt(arguments)
    if argument_summary:
        return f"[Tool call: {tool_name}({argument_summary})]"
    return f"[Tool call: {tool_name}]"


def _format_tool_result_turn_content(
    tool_call_id: str,
    raw_text: str,
    *,
    tool_result_char_limit: int,
    tool_result_word_limit: int,
) -> str:
    """Sanitize and bound serialized tool results before they enter prompt history."""
    cleaned_text = _sanitize_tool_result_text_for_prompt(raw_text)
    if (
        len(cleaned_text) > tool_result_char_limit
        or _count_text_words(cleaned_text) > tool_result_word_limit
    ):
        original_chars = len(cleaned_text)
        cleaned_text = _enforce_sider_text_limits(
            cleaned_text,
            max_chars=tool_result_char_limit,
            max_words=tool_result_word_limit,
            preserve_edges=True,
            label="tool result",
        )
        omitted = max(original_chars - len(cleaned_text), 0)
        cleaned_text += (
            f"\n\n[... {omitted} characters truncated to fit context limit ...]"
        )
        verbose_logger.warning(
            "Sider: tool result truncated (%d chars omitted). "
            "File is too large for Sider's context limit.",
            omitted,
        )

    return f"[Tool result ({tool_call_id})]: {cleaned_text}"


def _load_json_lenient(value: str) -> Any:
    """Parse a JSON value while tolerating harmless trailing characters."""
    decoder = json.JSONDecoder()
    parsed, _ = decoder.raw_decode(value.strip())
    return parsed


def _truncate_text_keep_end(text: str, max_chars: int) -> str:
    """Truncate text while preserving the most recent content."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text

    marker = "[...] "
    if max_chars <= len(marker):
        return text[-max_chars:]
    return marker + text[-(max_chars - len(marker)) :]


def _truncate_text_keep_edges(text: str, max_chars: int) -> str:
    """Truncate text while preserving both the start and end of the content."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text

    marker = "\n[...]\n"
    if max_chars <= len(marker) + 2:
        return _truncate_text_keep_end(text, max_chars)

    remaining_chars = max_chars - len(marker)
    prefix_chars = remaining_chars // 2
    suffix_chars = remaining_chars - prefix_chars
    return text[:prefix_chars] + marker + text[-suffix_chars:]


def _count_text_words(text: str) -> int:
    """Count non-whitespace tokens to approximate Sider's word limit."""
    if not text:
        return 0
    return len(_NON_WHITESPACE_TOKEN_PATTERN.findall(text))


def _truncate_text_keep_end_by_words(text: str, max_words: int) -> str:
    """Truncate text while preserving the most recent word-dense content."""
    if max_words <= 0:
        return ""

    matches = list(_NON_WHITESPACE_TOKEN_PATTERN.finditer(text))
    if len(matches) <= max_words:
        return text

    marker = "[...] "
    marker_words = _count_text_words(marker)
    if max_words <= marker_words:
        start_index = matches[-max_words].start()
        return text[start_index:].lstrip()

    kept_words = max_words - marker_words
    start_index = matches[-kept_words].start()
    truncated = text[start_index:].lstrip()
    if len(marker) + len(truncated) <= len(text):
        return marker + truncated
    return truncated


def _truncate_text_keep_edges_by_words(text: str, max_words: int) -> str:
    """Truncate text while preserving both the start and end by word count."""
    if max_words <= 0:
        return ""

    matches = list(_NON_WHITESPACE_TOKEN_PATTERN.finditer(text))
    if len(matches) <= max_words:
        return text

    marker = "\n[...]\n"
    marker_words = _count_text_words(marker)
    available_words = max_words - marker_words
    if available_words <= 1:
        return _truncate_text_keep_end_by_words(text, max_words)

    prefix_words = available_words // 2
    suffix_words = available_words - prefix_words
    prefix_end = matches[prefix_words - 1].end()
    suffix_start = matches[-suffix_words].start()
    prefix = text[:prefix_end].rstrip()
    suffix = text[suffix_start:].lstrip()
    return prefix + marker + suffix


def _enforce_sider_text_limits(
    text: str,
    *,
    max_chars: int,
    max_words: int,
    preserve_edges: bool,
    label: str,
) -> str:
    """Apply both character and word budgets to a Sider text field."""
    if not text:
        return text

    original_chars = len(text)
    original_words = _count_text_words(text)
    limited = text
    char_truncator = _truncate_text_keep_edges if preserve_edges else _truncate_text_keep_end
    word_truncator = (
        _truncate_text_keep_edges_by_words
        if preserve_edges
        else _truncate_text_keep_end_by_words
    )

    if len(limited) > max_chars:
        limited = char_truncator(limited, max_chars)

    if _count_text_words(limited) > max_words:
        limited = word_truncator(limited, max_words)

    if len(limited) > max_chars:
        limited = char_truncator(limited, max_chars)

    final_chars = len(limited)
    final_words = _count_text_words(limited)
    if final_chars != original_chars or final_words != original_words:
        verbose_logger.warning(
            "Sider: truncated %s from %d chars/%d words to %d chars/%d words to stay within provider limits.",
            label,
            original_chars,
            original_words,
            final_chars,
            final_words,
        )

    return limited


def _is_reasoning_effort_enabled(reasoning_effort: Any) -> bool:
    """Treat any non-disabled reasoning effort as a request for Sider think mode."""
    if isinstance(reasoning_effort, str):
        return reasoning_effort.lower() not in ("", "none", "disabled")

    if isinstance(reasoning_effort, dict):
        if not reasoning_effort:
            return False
        effort_value = reasoning_effort.get("effort") or reasoning_effort.get("level")
        if isinstance(effort_value, str):
            return effort_value.lower() not in ("", "none", "disabled")
        return True

    return False


def _get_sider_context_limits(sider_model: str) -> Dict[str, int]:
    """Return prompt budgets tuned for the target Sider model family."""
    if sider_model.startswith("claude-"):
        return {
            "prompt_budget": SIDER_CLAUDE_PROMPT_BUDGET,
            "total_prompt_char_limit": SIDER_CLAUDE_TOTAL_PROMPT_CHAR_LIMIT,
            "total_prompt_word_limit": SIDER_CLAUDE_TOTAL_PROMPT_WORD_LIMIT,
            "max_system_chars": SIDER_CLAUDE_MAX_SYSTEM_CHARS,
            "max_system_words": SIDER_CLAUDE_MAX_SYSTEM_WORDS,
            "user_input_char_limit": SIDER_CLAUDE_USER_INPUT_CHAR_LIMIT,
            "user_input_word_limit": SIDER_CLAUDE_USER_INPUT_WORD_LIMIT,
            "tool_result_char_limit": SIDER_CLAUDE_TOOL_RESULT_CHAR_LIMIT,
            "tool_result_word_limit": SIDER_CLAUDE_TOOL_RESULT_WORD_LIMIT,
        }

    return {
        "prompt_budget": SIDER_PROMPT_BUDGET,
        "total_prompt_char_limit": SIDER_TOTAL_PROMPT_CHAR_LIMIT,
        "total_prompt_word_limit": SIDER_TOTAL_PROMPT_WORD_LIMIT,
        "max_system_chars": SIDER_MAX_SYSTEM_CHARS,
        "max_system_words": SIDER_MAX_SYSTEM_WORDS,
        "user_input_char_limit": SIDER_USER_INPUT_CHAR_LIMIT,
        "user_input_word_limit": SIDER_USER_INPUT_WORD_LIMIT,
        "tool_result_char_limit": SIDER_TOOL_RESULT_CHAR_LIMIT,
        "tool_result_word_limit": SIDER_TOOL_RESULT_WORD_LIMIT,
    }


def _make_example_value(schema: dict) -> Any:
    """Build a Python value that matches *schema*, for use in JSON examples."""
    t = schema.get("type", "object")
    if t == "string":
        enums = schema.get("enum")
        return enums[0] if enums else "..."
    elif t in ("number", "integer"):
        return 0
    elif t == "boolean":
        return True
    elif t == "null":
        return None
    elif t == "array":
        return [_make_example_value(schema.get("items", {}))]
    elif t == "object":
        return {k: _make_example_value(v) for k, v in schema.get("properties", {}).items()}
    return "..."


def _describe_schema_lines(schema: dict, indent: int = 0) -> List[str]:
    """Recursively produce human-readable bullet lines describing a schema."""
    lines: List[str] = []
    pad = "  " * indent
    props = schema.get("properties", {})
    required_set = set(schema.get("required", []))
    for pname, pinfo in props.items():
        req_label = "[REQUIRED]" if pname in required_set else "[optional]"
        ptype = pinfo.get("type", "string")
        pdesc = pinfo.get("description", "")
        desc_str = f": {pdesc}" if pdesc else ""
        lines.append(f"{pad}  - {pname} {req_label} ({ptype}){desc_str}")
        if ptype == "object" and pinfo.get("properties"):
            lines.extend(_describe_schema_lines(pinfo, indent + 1))
        elif ptype == "array":
            items_schema = pinfo.get("items", {})
            itype = items_schema.get("type", "object")
            lines.append(f"{pad}    Each item is an ({itype}):")
            if itype == "object" and items_schema.get("properties"):
                lines.extend(_describe_schema_lines(items_schema, indent + 2))
    return lines


def _make_schema_default(ptype: str) -> Any:
    """Return a zero-value for the given JSON schema type."""
    if ptype == "string":
        return ""
    elif ptype in ("number", "integer"):
        return 0
    elif ptype == "boolean":
        return False
    elif ptype == "array":
        return []
    elif ptype == "object":
        return {}
    return ""


def _summarize_schema_signature(schema: dict, max_fields: int = 6) -> str:
    """Summarize the top-level schema fields into a compact signature string."""
    props = schema.get("properties", {})
    if not props:
        return ""

    required_set = set(schema.get("required", []))
    parts: List[str] = []
    for index, (name, info) in enumerate(props.items()):
        if index >= max_fields:
            parts.append("...")
            break
        ptype = info.get("type", "string")
        marker = "*" if name in required_set else "?"
        parts.append(f"{name}{marker}:{ptype}")
    return ", ".join(parts)


def _format_tools_for_system_prompt_compact(tools: List[dict]) -> str:
    """Build a compact tool instruction block for large or verbose tool sets."""
    lines = [
        "You can call tools by outputting exactly one XML block:",
        "  <tool_call>",
        '  {"name": "tool_name", "arguments": { ... }}',
        "  </tool_call>",
        "",
        "Rules:",
        "1. Output only the <tool_call> block when using a tool.",
        "2. Use the exact tool name.",
        "3. Provide required top-level arguments marked with *.",
        "4. Use valid JSON for arguments.",
        "5. Call one tool at a time and wait for the result.",
        "",
        "Available tools:",
    ]

    for tool in tools:
        normalized = _normalize_tool(tool)
        name = normalized["name"]
        if not name:
            continue

        description = " ".join(normalized["description"].split())
        if len(description) > 140:
            description = description[:137] + "..."

        signature = _summarize_schema_signature(normalized["parameters"])
        summary = f"- {name}"
        if signature:
            summary += f"({signature})"
        if description:
            summary += f": {description}"
        lines.append(summary)

    return "\n".join(lines)


def _coerce_value_to_schema(value: Any, schema: dict, field_name: str = "", parent_args: Optional[dict] = None) -> Any:
    """Recursively coerce *value* so it satisfies *schema*.

    Handles the common model mistakes:
    - String provided where object expected → wrap in first string property.
    - String items in an array-of-objects → wrap each in first string property.
    - Missing required / string-typed fields in nested objects → add defaults.
    """
    t = schema.get("type", "object")

    if t == "string":
        if isinstance(value, str):
            return value
        return str(value) if value is not None else ""

    elif t in ("number", "integer"):
        if isinstance(value, (int, float)):
            return value
        try:
            return int(value) if t == "integer" else float(value)
        except (TypeError, ValueError):
            return 0

    elif t == "boolean":
        return value if isinstance(value, bool) else bool(value)

    elif t == "array":
        if not isinstance(value, list):
            return []
        items_schema = schema.get("items", {})
        if not items_schema:
            return value
        return [_coerce_value_to_schema(item, items_schema) for item in value]

    elif t == "object":
        props = schema.get("properties", {})
        required_set = set(schema.get("required", []))

        # Model returned a string where an object was expected → wrap it
        if isinstance(value, str):
            first_str_key = next(
                (k for k, v in props.items() if v.get("type", "string") == "string"),
                None,
            )
            value = {first_str_key: value} if first_str_key else {}

        if not isinstance(value, dict):
            value = {}

        result: Dict[str, Any] = {}
        # Recursively coerce every key already present
        for k, v in value.items():
            if k in props:
                result[k] = _coerce_value_to_schema(v, props[k], field_name=k, parent_args=value)
            else:
                result[k] = v  # preserve unknown keys

        # Fill missing required and string-typed fields with sensible defaults.
        # Non-required STRING fields without enum are added for opencode compatibility
        # (Zod marks them required even when not listed in required[]).
        # Fields with enum constraints must use an enum value — never "".
        for field, pinfo in props.items():
            if field in result:
                continue
            ptype = pinfo.get("type", "string")
            enum_vals = pinfo.get("enum")
            is_required = field in required_set
            # Skip non-required non-string fields entirely.
            # Also skip non-required string fields that have an enum constraint
            # — omitting them is preferable to injecting an invalid value.
            if not is_required:
                if ptype != "string" or enum_vals:
                    continue
            # Prefer a descriptive default for well-known fields
            if field == "description" and "command" in result:
                default: Any = f"Run: {result['command']}"
            elif field == "description" and parent_args and "command" in parent_args:
                default = f"Run: {parent_args['command']}"
            elif ptype == "string" and enum_vals:
                # Use first valid enum value instead of empty string
                default = enum_vals[0]
            else:
                default = _make_schema_default(ptype)
            result[field] = default
            verbose_logger.debug(
                "Sider schema coercion: added missing '%s' (type=%s) to nested object",
                field, ptype,
            )

        return result

    return value


def format_tools_for_system_prompt(tools: List[dict]) -> str:
    """Convert OpenAI or Anthropic tool definitions into a system-prompt instruction block.

    Teaches the model to emit ``<tool_call>`` XML when it wants to use a tool.
    Shows nested schemas with concrete full examples so the model knows the
    exact JSON structure required.

    Supports both OpenAI ({type:function, function:{...}}) and
    Anthropic ({name:..., input_schema:{...}}) tool formats.
    """
    estimated_chars = 0
    for tool in tools:
        normalized = _normalize_tool(tool)
        estimated_chars += len(normalized["description"])
        estimated_chars += len(
            json.dumps(normalized["parameters"], ensure_ascii=False)
        )

    if len(tools) > 6 or estimated_chars > 6_000:
        return _format_tools_for_system_prompt_compact(tools)

    lines = [
        "You have access to the following tools.",
        "",
        "TOOL CALLING FORMAT — follow exactly:",
        "  <tool_call>",
        '  {"name": "tool_name", "arguments": { ... }}',
        "  </tool_call>",
        "",
        "CRITICAL RULES:",
        "1. Include EVERY parameter marked [REQUIRED] — never omit them.",
        "2. For array-of-objects, each item MUST be a JSON object with the listed fields.",
        "3. Output the <tool_call> block alone, with no text before or after it.",
        "4. Use valid JSON inside the block — double-quoted strings, proper nesting.",
        "5. Call only one tool at a time; wait for the result before calling another.",
        "",
        "Available tools:",
    ]
    for tool in tools:
        normalized = _normalize_tool(tool)
        name = normalized["name"]
        desc = normalized["description"]
        params = normalized["parameters"]
        if not name:
            continue
        lines.append(f"\n### {name}")
        if desc:
            lines.append(desc)
        props = params.get("properties", {})
        if props:
            lines.append("Parameters:")
            lines.extend(_describe_schema_lines(params))
        # Build and append a concrete JSON example for each tool
        example_args = {k: _make_example_value(v) for k, v in props.items()}
        example_json = json.dumps({"name": name, "arguments": example_args}, indent=2, ensure_ascii=False)
        lines.append(f"Example call:\n{example_json}")
    return "\n".join(lines)


# ContextVar propagates correctly across asyncio tasks and thread-pool hops,
# unlike threading.local() which breaks when LiteLLM dispatches sync code
# via run_in_executor.

_current_tools_var: ContextVar[List[dict]] = ContextVar("sider_current_tools", default=[])


def _store_tools_for_thread(tools: Optional[List[dict]]) -> None:
    """Save the current request's tools so the streaming handler can access them."""
    _current_tools_var.set(tools or [])


def _get_tools_for_thread() -> List[dict]:
    """Retrieve tools stored for the current async context."""
    return _current_tools_var.get()


def _normalize_tool(tool: dict) -> Dict[str, Any]:
    """Normalize either OpenAI or Anthropic tool format to a common structure.

    OpenAI:    {"type": "function", "function": {"name": ..., "description": ..., "parameters": {...}}}
    Anthropic: {"name": ..., "description": ..., "input_schema": {...}}

    Returns: {"name": str, "description": str, "parameters": dict}
    """
    if "function" in tool:
        func = tool["function"]
        return {
            "name": func.get("name", ""),
            "description": func.get("description", ""),
            "parameters": func.get("parameters", {}),
        }
    # Anthropic format: name at root level, schema under input_schema
    return {
        "name": tool.get("name", ""),
        "description": tool.get("description", ""),
        "parameters": tool.get("input_schema", tool.get("parameters", {})),
    }


def fill_missing_required_args(
    tool_calls: List[dict], tools: List[dict]
) -> List[dict]:
    """Coerce tool call arguments to satisfy their JSON schemas.

    Recursively fixes the model output:
    - Adds missing required / string-typed fields with sensible defaults.
    - Converts string items to objects when the schema expects array-of-objects.
    - Wraps a bare string in the first string property when an object is expected.

    This covers the Zod validation failures seen with opencode, where every
    ``z.string()`` field is non-optional even when not listed in ``required[]``.

    Supports both OpenAI ({type:function, function:{...}}) and
    Anthropic ({name:..., input_schema:{...}}) tool formats.
    """
    schemas: Dict[str, dict] = {}
    for tool in tools:
        normalized = _normalize_tool(tool)
        if normalized["name"]:
            schemas[normalized["name"]] = normalized["parameters"]

    result = []
    for tc in tool_calls:
        func_info = tc.get("function", {})
        name = func_info.get("name", "")
        raw_args = func_info.get("arguments", "{}")
        try:
            args = _load_json_lenient(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError:
            result.append(tc)
            continue

        if not isinstance(args, dict):
            result.append(tc)
            continue

        schema = schemas.get(name, {})
        if not schema:
            result.append(tc)
            continue

        coerced = _coerce_value_to_schema(args, schema)
        if coerced != args:
            verbose_logger.debug(
                "Sider tool-call coercion: fixed args for %s: %s -> %s",
                name, args, coerced,
            )
            tc = {**tc, "function": {**func_info, "arguments": json.dumps(coerced)}}
        result.append(tc)
    return result


def parse_tool_calls_from_text(text: str) -> Tuple[str, List[dict]]:
    """Extract ``<tool_call>`` blocks from model output.

    Returns ``(clean_text, tool_calls)`` where *clean_text* has the tool-call
    XML removed and *tool_calls* is a list of dicts with OpenAI tool_call shape::

        [{"id": "call_xxx", "type": "function",
          "function": {"name": "...", "arguments": "..."}}]
    """
    tool_calls: List[dict] = []
    clean_parts: List[str] = []
    last_end = 0

    pattern = re.compile(
        r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE
    )
    for match in pattern.finditer(text):
        before = text[last_end : match.start()].strip()
        if before:
            clean_parts.append(before)
        try:
            call_json = _load_json_lenient(match.group(1))
            name = call_json.get("name", "")
            args = call_json.get("arguments", {})
            tool_calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:24]}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(args) if isinstance(args, dict) else str(args),
                    },
                }
            )
        except (json.JSONDecodeError, AttributeError):
            # Malformed — keep as text
            clean_parts.append(match.group(0))
        last_end = match.end()

    remaining = text[last_end:].strip()
    if remaining:
        clean_parts.append(remaining)
    clean_text = "\n".join(clean_parts).strip()
    return clean_text, tool_calls


def _split_tool_argument_chunks(arguments: str, chunk_size: int = 256) -> List[str]:
    """Split tool-call JSON into deltas for Anthropic-compatible streaming."""
    if not arguments:
        return []
    return [arguments[i : i + chunk_size] for i in range(0, len(arguments), chunk_size)]


def build_prompt_from_messages(
    messages: List[dict],
    *,
    prompt_budget: int = SIDER_PROMPT_BUDGET,
    tool_result_char_limit: int = SIDER_TOOL_RESULT_CHAR_LIMIT,
    tool_result_word_limit: int = SIDER_TOOL_RESULT_WORD_LIMIT,
) -> Tuple[str, Optional[str]]:
    """Convert OpenAI messages array to Sider prompt + system text.

    Tool calls and results are rendered as part of the conversation turns so the
    model understands the full context of prior tool use.

    Returns: (prompt, system_text)
    """
    system_parts: List[str] = []
    # Ordered conversation turns for multi-turn reconstruction
    turns: List[dict] = []  # {"role": "user"|"assistant"|"tool_result", "content": str}

    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")

        if role == "system":
            if isinstance(content, str):
                system_parts.append(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        system_parts.append(block.get("text", ""))
            continue

        if role == "tool":
            # Tool result from a prior assistant tool call
            tid = msg.get("tool_call_id", "")
            c = extract_text_content(content)
            turns.append(
                {
                    "role": "tool_result",
                    "content": _format_tool_result_turn_content(
                        tid,
                        c,
                        tool_result_char_limit=tool_result_char_limit,
                        tool_result_word_limit=tool_result_word_limit,
                    ),
                }
            )
            continue

        if role == "assistant":
            # May have tool_calls (OpenAI format), tool_use blocks (Anthropic format),
            # text content, or any combination.
            parts: List[str] = []
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type", "")
                    if btype == "text":
                        sanitized_text = _sanitize_assistant_text_for_prompt(
                            block.get("text", "")
                        )
                        if sanitized_text:
                            parts.append(sanitized_text)
                    elif btype in ("thinking", "redacted_thinking"):
                        # Anthropic extended thinking block — include thinking text
                        # in the conversation so the model has context on prior reasoning.
                        thinking_text = block.get("thinking", "")
                        if thinking_text:
                            parts.append(f"<think>{thinking_text}</think>")
                    elif btype == "tool_use":
                        name = block.get("name", "")
                        parts.append(
                            _format_tool_call_for_prompt(name, block.get("input", {}))
                        )
            elif isinstance(content, str):
                sanitized_text = _sanitize_assistant_text_for_prompt(content)
                if sanitized_text:
                    parts.append(sanitized_text)
            # OpenAI format: tool_calls array on the message
            if msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", {})
                    name = fn.get("name", "")
                    args = fn.get("arguments", "")
                    parts.append(_format_tool_call_for_prompt(name, args))
            if parts:
                turns.append({"role": "assistant", "content": "\n".join(parts)})
            continue

        # user role (possibly with mixed content blocks)
        if isinstance(content, list):
            text_blocks: List[str] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type", "")
                if btype == "text":
                    text_blocks.append(block.get("text", ""))
                elif btype == "image_url":
                    # Sider requires images to be uploaded separately via its REST
                    # endpoint first — inline base64 is not supported.  Insert a
                    # descriptive placeholder so the model knows an image was
                    # provided even though it cannot be processed here.
                    url = block.get("image_url", {}).get("url", "")
                    if url.startswith("data:"):
                        media = url.split(";")[0].replace("data:", "") if ";" in url else "image"
                        text_blocks.append(f"[Image attachment: {media} — inline images are not supported by this provider]")
                    elif url:
                        text_blocks.append(f"[Image URL: {url}]")
                elif btype == "tool_result":
                    # Support both Anthropic (tool_use_id) and OpenAI (tool_call_id) field names
                    tid = block.get("tool_use_id") or block.get("tool_call_id", "")
                    c = block.get("content", "")
                    if isinstance(c, list):
                        c = extract_text_content(c)
                    turns.append(
                        {
                            "role": "tool_result",
                            "content": _format_tool_result_turn_content(
                                tid,
                                str(c),
                                tool_result_char_limit=tool_result_char_limit,
                                tool_result_word_limit=tool_result_word_limit,
                            ),
                        }
                    )
            if text_blocks:
                turns.append({"role": "user", "content": "\n".join(text_blocks)})
        elif isinstance(content, str) and content.strip():
            turns.append({"role": "user", "content": content})

    def _turns_to_str(turn_list: List[dict]) -> str:
        if len(turn_list) == 1 and turn_list[0]["role"] == "user":
            return turn_list[0]["content"]
        parts_list: List[str] = []
        for turn in turn_list:
            r = turn["role"]
            c = turn["content"]
            if r == "user":
                parts_list.append(f"Human: {c}")
            elif r == "assistant":
                parts_list.append(f"Assistant: {c}")
            elif r == "tool_result":
                parts_list.append(f"Tool: {c}")
        return "\n\n".join(parts_list)

    # Trim old turns while preserving the latest user intent and latest turn.
    # If we drop the current user request, Sider responds with generic
    # "message got cut off" / "message came through empty" replies.
    latest_turn = turns[-1] if turns else None
    latest_user_turn = next(
        (turn for turn in reversed(turns) if turn["role"] == "user"),
        None,
    )

    while len(turns) > 1 and len(_turns_to_str(turns)) > prompt_budget:
        drop_index: Optional[int] = None
        for index, turn in enumerate(turns):
            if turn is latest_turn or turn is latest_user_turn:
                continue
            drop_index = index
            break

        if drop_index is None:
            break

        dropped = turns.pop(drop_index)
        verbose_logger.warning(
            "Sider: dropped old conversation turn (role=%s, %d chars) to fit "
            "prompt budget (%d chars).",
            dropped["role"],
            len(dropped["content"]),
            prompt_budget,
        )

    if latest_user_turn is not None:
        while (
            len(_turns_to_str(turns)) > prompt_budget
            and len(latest_user_turn["content"]) > 512
        ):
            overage = len(_turns_to_str(turns)) - prompt_budget
            new_max = max(len(latest_user_turn["content"]) - overage - 64, 512)
            original_len = len(latest_user_turn["content"])
            latest_user_turn["content"] = _truncate_text_keep_edges(
                latest_user_turn["content"],
                new_max,
            )
            verbose_logger.warning(
                "Sider: truncated latest user turn from %d to %d chars to fit prompt budget.",
                original_len,
                len(latest_user_turn["content"]),
            )

    if latest_turn is not None:
        while len(_turns_to_str(turns)) > prompt_budget and len(latest_turn["content"]) > 512:
            overage = len(_turns_to_str(turns)) - prompt_budget
            new_max = max(len(latest_turn["content"]) - overage - 64, 512)
            truncate_latest_turn = (
                _truncate_text_keep_edges
                if latest_turn["role"] == "user"
                else _truncate_text_keep_end
            )
            latest_turn["content"] = truncate_latest_turn(latest_turn["content"], new_max)

    prompt = _turns_to_str(turns)

    if latest_turn is not None and latest_turn["role"] == "tool_result":
        continuation_cue = (
            "Human: Continue the assistant response using the tool result above."
        )
        if len(prompt) + len(continuation_cue) + 2 > prompt_budget:
            prompt = _truncate_text_keep_end(
                prompt,
                max(prompt_budget - len(continuation_cue) - 2, 512),
            )
        prompt = f"{prompt}\n\n{continuation_cue}"

    system = "\n".join(system_parts) if system_parts else None
    return prompt, system


class SiderChatConfig(BaseConfig):
    """Sider.ai chat completion configuration.

    Reference: https://github.com/qfcy/sider-ai-api
    """

    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    stop: Optional[Union[str, List[str]]] = None

    # Last tool definitions received from the caller — used by the streaming
    # handler to post-process missing required arguments.  For a single-user
    # proxy this is safe; for multi-user add proper per-request isolation.
    _last_openai_tools: Optional[List[dict]] = None

    @property
    def custom_llm_provider(self) -> Optional[str]:
        return "sider"

    @classmethod
    def get_config(cls):
        return super().get_config()

    def _get_api_key(self) -> str:
        """Get Sider API key from environment or token file.

        Lookup order:
        1. ``SIDER_API_KEY`` env var (plain token or ``Bearer <token>``)
        2. JSON file at ``SIDER_TOKEN_FILE`` env var (default: ``_token.json``
           in the current working directory).  The file must contain
           ``{"token": "Bearer <token>"}`` or ``{"token": "<token>"}``.
        """
        import json
        import os

        api_key = get_secret_str("SIDER_API_KEY")
        if not api_key:
            # Fallback: load from token JSON file
            token_file = os.environ.get("SIDER_TOKEN_FILE", "_token.json")
            if os.path.isfile(token_file):
                try:
                    with open(token_file, encoding="utf-8") as f:
                        data = json.load(f)
                    api_key = data.get("token", "")
                except Exception as exc:
                    verbose_logger.warning(
                        f"Sider: failed to read token file {token_file!r}: {exc}"
                    )

        if not api_key:
            raise SiderError(
                status_code=401,
                message=(
                    "Sider API key required. Set SIDER_API_KEY environment variable "
                    "or place a token file at SIDER_TOKEN_FILE (default: _token.json)."
                ),
            )
        if api_key.startswith("Bearer "):
            api_key = api_key[7:]
        return api_key

    def _get_api_base(self) -> str:
        """Get Sider API base URL."""
        return get_secret_str("SIDER_API_BASE") or SIDER_API_BASE

    def convert_openai_input_to_sider(
        self,
        model: str,
        messages: List[AllMessageValues],
        optional_params: dict,
    ) -> dict:
        """Convert OpenAI-format input to Sider API payload (new /api/chat/v1/completions format)."""
        sider_model = model_to_sider(model)
        context_limits = _get_sider_context_limits(sider_model)
        prompt, system_text = build_prompt_from_messages(
            [dict(m) for m in messages],
            prompt_budget=context_limits["prompt_budget"],
            tool_result_char_limit=context_limits["tool_result_char_limit"],
            tool_result_word_limit=context_limits["tool_result_word_limit"],
        )

        # Build Sider tools.auto from OpenAI tool definitions
        sider_tools = self._convert_tools(optional_params.get("tools"))

        thinking_param = optional_params.get("thinking") or {}
        # Support both snake_case (thinking_level) and camelCase (thinkingLevel) —
        # opencode's @ai-sdk/openai-compatible may send either form as an extra param.
        raw_level = (
            optional_params.get("thinking_level")
            or optional_params.get("thinkingLevel")
        )
        reasoning_effort = optional_params.get("reasoning_effort")
        thinking_requested = (
            (isinstance(thinking_param, dict) and thinking_param.get("type") in ("enabled", "adaptive"))
            or bool(raw_level)
            or _is_reasoning_effort_enabled(reasoning_effort)
        )

        want_thinking = thinking_requested

        # When the caller passes OpenAI tools, inject their definitions into the system
        # prompt so the model knows how to call them using our <tool_call> emulation format.
        openai_tools: Optional[List[dict]] = optional_params.get("tools")
        # Store tools on self (reliable) and in ContextVar (async fallback) so
        # the streaming handler can post-process missing required arguments.
        self._last_openai_tools = openai_tools or []
        _store_tools_for_thread(openai_tools)
        tool_instructions = ""
        if openai_tools:
            tool_instructions = format_tools_for_system_prompt(openai_tools)

        # Budget priority: tool_instructions (kept whole) > user system_text (capped)
        # > conversation prompt (trimmed from front — oldest turns dropped first).
        # Trim user's own system prompt (never trim tool instructions).
        if system_text:
            system_text = _enforce_sider_text_limits(
                system_text,
                max_chars=context_limits["max_system_chars"],
                max_words=context_limits["max_system_words"],
                preserve_edges=True,
                label="system prompt",
            )

        # Assemble: tool instructions first, then user system prompt.
        system_parts = [p for p in [tool_instructions, system_text] if p]
        combined_system = "\n\n".join(system_parts) if system_parts else ""

        # Trim prompt from the front to keep the most recent turns, using the
        # actual combined-system length so the latest user request is never
        # squeezed out by large tool instructions.
        join_overhead = 2 if combined_system and prompt else 0
        max_prompt_len = max(
            context_limits["total_prompt_char_limit"]
            - len(combined_system)
            - join_overhead,
            512,
        )
        if prompt and len(prompt) > max_prompt_len:
            prompt = prompt[len(prompt) - max_prompt_len:]

        if combined_system and prompt:
            optimized_prompt = f"{combined_system}\n\n{prompt}"
        elif combined_system:
            optimized_prompt = combined_system
        else:
            optimized_prompt = prompt

        optimized_prompt = _enforce_sider_text_limits(
            optimized_prompt,
            max_chars=context_limits["total_prompt_char_limit"],
            max_words=context_limits["total_prompt_word_limit"],
            preserve_edges=True,
            label="request prompt",
        )

        # Anthropic tool loops arrive in two shapes by the time they reach this
        # provider: either a raw user message containing tool_result blocks or
        # an OpenAI-style role="tool" follow-up message after Anthropic/OpenAI
        # translation. Preserve the latest concrete input/result content instead
        # of falling back to the full prompt, otherwise Sider may treat the
        # follow-up as empty.
        last_user_text = ""
        tool_result_follow_up = False
        for msg in reversed(messages):
            role = msg.get("role", "")
            if role not in ("user", "tool"):
                continue
            extractor = (
                extract_latest_text_block_content if role == "user" else extract_text_content
            )
            last_user_text = extractor(msg.get("content", "")).strip()
            tool_result_follow_up = role == "tool"
            break

        if not tool_result_follow_up:
            for msg in reversed(messages):
                if msg.get("role", "") != "user":
                    continue
                content = msg.get("content", "")
                if not isinstance(content, list):
                    break
                block_types = {
                    block.get("type", "")
                    for block in content
                    if isinstance(block, dict)
                }
                if block_types and block_types.issubset({"tool_result"}):
                    tool_result_follow_up = True
                break

        if not last_user_text:
            last_user_text = (prompt or optimized_prompt or "").strip()

        if tool_result_follow_up and last_user_text:
            last_user_text = (
                "Continue the assistant response using this tool result:\n"
                f"{last_user_text}"
            )

        last_user_text = _enforce_sider_text_limits(
            last_user_text,
            max_chars=context_limits["user_input_char_limit"],
            max_words=context_limits["user_input_word_limit"],
            preserve_edges=True,
            label="user_input_text",
        )

        payload: Dict[str, Any] = {
            "cid": optional_params.get("extra_body", {}).get("cid", ""),
            "parent_message_id": "",
            "model": sider_model,
            "from": "chat",
            "client_prompt": {},
            "multi_content": [
                {
                    "type": "text",
                    "text": optimized_prompt,
                    "user_input_text": last_user_text,
                }
            ],
            "prompt_templates": [],
            "tools": {"auto": sider_tools if sider_tools else []},
            "think_mode": {"enable": want_thinking},
        }

        verbose_logger.debug("Sider payload: %s", json.dumps(payload, ensure_ascii=False)[:500])
        return payload

    def _convert_tools(self, tools: Optional[List[dict]]) -> List[str]:
        """Convert OpenAI or Anthropic tool definitions to Sider's tools.auto format.

        Sider's tools.auto only accepts: "search", "data_analysis", "artifact".
        Supports both OpenAI ({type:function, function:{name:...}}) and
        Anthropic ({name:..., input_schema:{...}}) tool formats.
        """
        if not tools:
            return []

        sider_valid_tools = {
            "web_search": "search",
            "search": "search",
            "data_analysis": "data_analysis",
            "artifact": "artifact",
        }

        sider_tools: List[str] = []
        for tool in tools:
            normalized = _normalize_tool(tool)
            name = normalized["name"].lower()
            sider_name = sider_valid_tools.get(name)
            if sider_name and sider_name not in sider_tools:
                sider_tools.append(sider_name)

        return sider_tools

    # ------------------------------------------------------------------
    # Abstract method implementations required by BaseConfig
    # ------------------------------------------------------------------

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
        """Build and return Sider request headers."""
        resolved_key = api_key or self._get_api_key()
        if resolved_key.startswith("Bearer "):
            resolved_key = resolved_key[7:]
        return build_sider_headers(resolved_key)

    def get_complete_url(
        self,
        api_base: Optional[str],
        api_key: Optional[str],
        model: str,
        optional_params: dict,
        litellm_params: dict,
        stream: Optional[bool] = None,
    ) -> str:
        """Return the Sider API endpoint URL."""
        return api_base or self._get_api_base()

    def transform_request(
        self,
        model: str,
        messages: List[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        headers: dict,
    ) -> dict:
        """Convert OpenAI-formatted request to Sider payload.

        The new /api/chat/v1/completions endpoint streams by default; no
        ``stream`` field is included in the payload.
        """
        payload = self.convert_openai_input_to_sider(
            model=model,
            messages=messages,
            optional_params=optional_params,
        )
        return payload

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: LiteLLMModelResponse,
        logging_obj: Any,
        request_data: dict,
        messages: List[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        encoding: Any,
        api_key: Optional[str] = None,
        json_mode: Optional[bool] = None,
    ) -> LiteLLMModelResponse:
        """Transform a (internally-streamed) Sider response to OpenAI ModelResponse."""
        return self._transform_response(
            model=model,
            response=raw_response,
            model_response=model_response,
            logging_obj=logging_obj,
            request_data=request_data,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            encoding=encoding,
            api_key=api_key,
            json_mode=json_mode,
        )

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: Union[dict, httpx.Headers],
    ) -> BaseLLMException:
        """Return a SiderError for the given status code and message."""
        return SiderError(
            status_code=status_code,
            message=error_message,
            headers=headers if isinstance(headers, httpx.Headers) else None,
        )

    # ------------------------------------------------------------------

    @property
    def supports_stream_param_in_request_body(self) -> bool:
        """Sider's API does not accept a 'stream' field in the request body."""
        return False

    def get_supported_openai_params(self, model: str) -> List[str]:
        """Return supported OpenAI params for Sider."""
        return [
            "stream",
            "temperature",
            "top_p",
            "top_k",
            "max_tokens",
            "max_completion_tokens",
            "stop",
            "tools",
            "tool_choice",
            "thinking",
            "thinking_level",
            "thinkingLevel",
            "reasoning_effort",
            "extra_body",
        ]

    def map_openai_params(
        self,
        non_default_params: dict,
        optional_params: dict,
        model: str,
        drop_params: bool = False,
    ) -> dict:
        """Map OpenAI params to Sider params."""
        mapped = {}
        if "max_tokens" in non_default_params:
            mapped["max_tokens"] = non_default_params["max_tokens"]
        if "max_completion_tokens" in non_default_params:
            mapped["max_completion_tokens"] = non_default_params["max_completion_tokens"]
        if "temperature" in non_default_params:
            mapped["temperature"] = non_default_params["temperature"]
        if "top_p" in non_default_params:
            mapped["top_p"] = non_default_params["top_p"]
        if "top_k" in non_default_params:
            mapped["top_k"] = non_default_params["top_k"]
        if "stop" in non_default_params:
            mapped["stop"] = non_default_params["stop"]
        if "tools" in non_default_params:
            mapped["tools"] = non_default_params["tools"]
        if "extra_body" in non_default_params:
            mapped["extra_body"] = non_default_params["extra_body"]
        if "thinking" in non_default_params:
            mapped["thinking"] = non_default_params["thinking"]
        if "thinking_level" in non_default_params:
            mapped["thinking_level"] = non_default_params["thinking_level"]
        if "thinkingLevel" in non_default_params:
            mapped["thinkingLevel"] = non_default_params["thinkingLevel"]
        return mapped

    def _transform_response(
        self,
        model: str,
        response: httpx.Response,
        model_response: LiteLLMModelResponse,
        logging_obj: Any,
        request_data: dict,
        messages: List[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        encoding: Any,
        api_key: Optional[str] = None,
        json_mode: Optional[bool] = None,
    ) -> LiteLLMModelResponse:
        """Transform Sider API response to OpenAI ModelResponse (non-streaming)."""
        # For non-streaming, we still use streaming internally to capture events
        content_text = ""
        thinking_text = ""
        finish_reason = "stop"

        raw_text = response.text
        for line in raw_text.split("\n"):
            line = line.strip()
            if not line or line == "[DONE]":
                continue
            if line.startswith("data:"):
                line = line[5:].strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                parsed = self._parse_sider_event(data)
                if parsed["event_type"] == "text":
                    content_text += parsed["text"]
                elif parsed["event_type"] == "thinking":
                    thinking_text += parsed.get("thinking_text", "")
                elif parsed["event_type"] == "error":
                    content_text += f"\n[Error: {parsed['error_msg']}]"
            except json.JSONDecodeError:
                continue

        prompt_tokens = estimate_tokens(
            request_data.get("multi_content", [{}])[0].get("text", "")
            or request_data.get("prompt", "")
        )

        # Parse tool calls from accumulated text (tool call emulation)
        clean_text, tool_calls = parse_tool_calls_from_text(content_text)
        current_tools = _get_tools_for_thread()
        if tool_calls and current_tools:
            tool_calls = fill_missing_required_args(tool_calls, current_tools)
        if tool_calls:
            from litellm.types.utils import (  # noqa: PLC0415
                ChatCompletionMessageToolCall,
                Function,
            )

            model_response.choices[0].message.content = clean_text or None
            model_response.choices[0].message.tool_calls = [
                ChatCompletionMessageToolCall(
                    id=tc["id"],
                    type="function",
                    function=Function(
                        name=tc["function"]["name"],
                        arguments=tc["function"]["arguments"],
                    ),
                )
                for tc in tool_calls
            ]
            finish_reason = "tool_calls"
        else:
            model_response.choices[0].message.content = clean_text or content_text

        # Expose thinking/reasoning content so clients that understand it can display it
        if thinking_text:
            model_response.choices[0].message.reasoning_content = thinking_text  # type: ignore[attr-defined]

        completion_tokens = estimate_tokens(content_text)
        model_response.choices[0].finish_reason = finish_reason
        model_response.model = model
        model_response.usage = Usage(  # type: ignore[attr-defined]
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
        return model_response

    def _parse_sider_event(self, raw_data: dict) -> dict:
        """Parse a single Sider streaming data object."""
        result: Dict[str, Any] = {"event_type": "", "text": "", "error_msg": ""}
        data = raw_data.get("data", {})
        if not data or not isinstance(data, dict):
            # data["data"] is null — check for error via msg or non-zero code
            msg = raw_data.get("msg", "")
            code = raw_data.get("code", 0)
            if msg or code not in (0, None):
                result["event_type"] = "error"
                result["error_msg"] = msg or f"Sider error code {code}"
            return result

        event_type = data.get("type", "")

        if event_type == "tool_call":
            tc = data.get("tool_call", {})
            if isinstance(tc, dict):
                result["event_type"] = (
                    "tool_call_start" if tc.get("status") == "start" else "tool_call_finish"
                )
                result["tool_call"] = tc
        elif event_type == "reasoning_content":
            rc = data.get("reasoning_content", {})
            status = rc.get("status", "")
            text = rc.get("text", "")
            if text:
                result["event_type"] = "thinking"
                result["thinking_text"] = text
            elif status == "finish":
                result["event_type"] = "thinking_done"
        elif event_type == "text":
            result["event_type"] = "text"
            result["text"] = data.get("text", "")
        elif event_type in ("quota", "feature_used", "credit_info", "message_start"):
            result["event_type"] = "quota"
        elif "search_result" in data or "search_snippets" in data:
            result["event_type"] = "search_result"
        elif "cid" in data and not data.get("text"):
            result["event_type"] = "quota"
        else:
            text = data.get("text", "")
            if raw_data.get("msg"):
                result["event_type"] = "error"
                result["error_msg"] = raw_data["msg"]
            elif text:
                result["event_type"] = "text"
                result["text"] = text
            elif raw_data.get("code", 0) != 0:
                result["event_type"] = "error"
                result["error_msg"] = raw_data.get("msg", "Unknown error")

        return result

    def get_model_response_iterator(
        self,
        streaming_response: Any,
        sync_stream: bool,
        json_mode: Optional[bool] = False,
    ) -> Any:
        """Return an iterator for streaming responses."""
        return SiderStreamingHandler(
            streaming_response=streaming_response,
            sync_stream=sync_stream,
            json_mode=json_mode,
            tools=self._last_openai_tools or [],
        )


class SiderStreamingHandler(BaseModelResponseIterator):
    """Parses Sider SSE chunks into LiteLLM GenericStreamingChunk format.

    Tool call emulation
    -------------------
    Sider's underlying models (Claude, GPT, etc.) don't expose native OpenAI
    function-calling through Sider's API.  We emulate it by:

    1. Injecting tool definitions into the system prompt as ``<tool_call>`` XML
       instructions (done in ``SiderChatConfig.convert_openai_input_to_sider``).
    2. Accumulating the full streaming response text here.
    3. At stream end, parsing ``<tool_call>...</tool_call>`` blocks from the text.
    4. Emitting proper ``GenericStreamingChunk`` objects with ``tool_use`` set
       and ``finish_reason="tool_calls"`` when tool calls are found.

    This means text appears all at once at the end (no incremental streaming),
    which is acceptable for agentic tool-use loops.
    """

    def __init__(
        self,
        streaming_response: Any,
        sync_stream: bool,
        json_mode: Optional[bool] = False,
        tools: Optional[List[dict]] = None,
    ):
        super().__init__(
            streaming_response=streaming_response,
            sync_stream=sync_stream,
            json_mode=json_mode,
        )
        self._config = SiderChatConfig()
        # Tools are passed directly from get_model_response_iterator (most reliable)
        # with ContextVar as a fallback for code paths that bypass that method.
        self._tools: List[dict] = tools if tools is not None else _get_tools_for_thread()
        self._accumulated_text: str = ""
        self._accumulated_thinking: str = ""
        self._pending_chunks: List[GenericStreamingChunk] = []
        self._stream_done: bool = False
        # When tools are present, we must buffer the full response to detect
        # <tool_call> blocks. When no tools, we stream text incrementally.
        self._has_tools: bool = bool(self._tools)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _parse_raw_line(self, raw_chunk: Any) -> Optional[dict]:
        """Decode an SSE line and return the parsed JSON dict, or None."""
        if isinstance(raw_chunk, bytes):
            str_line = raw_chunk.decode("utf-8")
            idx = str_line.find("data:")
            if idx != -1:
                str_line = str_line[idx:]
        else:
            str_line = str(raw_chunk)
        return self._string_to_dict_parser(str_line)

    def _is_done_line(self, raw_chunk: Any) -> bool:
        line = raw_chunk.decode("utf-8") if isinstance(raw_chunk, bytes) else str(raw_chunk)
        return "[DONE]" in line

    def _finalize(self) -> None:
        """Parse accumulated text for tool calls and populate ``_pending_chunks``."""
        text = self._accumulated_text
        clean_text, tool_calls = parse_tool_calls_from_text(text)
        if tool_calls and self._tools:
            tool_calls = fill_missing_required_args(tool_calls, self._tools)

        thinking_chunks: List[GenericStreamingChunk] = []
        if self._accumulated_thinking:
            thinking_chunks.append(
                GenericStreamingChunk(
                    text="",
                    is_finished=False,
                    finish_reason="",
                    usage=None,
                    index=0,
                    tool_use=None,
                    reasoning_content=self._accumulated_thinking,
                )
            )

        content_chunks: List[GenericStreamingChunk] = []
        if tool_calls:
            # Emit text preamble (if any) before the tool calls
            if clean_text:
                content_chunks.append(
                    GenericStreamingChunk(
                        text=clean_text,
                        is_finished=False,
                        finish_reason="",
                        usage=None,
                        index=0,
                        tool_use=None,
                    )
                )
            # Emit OpenAI-style tool-call deltas so Anthropic pass-through can
            # convert them into content_block_start + input_json_delta events.
            for i, tc in enumerate(tool_calls):
                tool_use_chunk: ChatCompletionToolCallChunk = {
                    "id": tc["id"],
                    "type": "function",
                    "function": ChatCompletionToolCallFunctionChunk(
                        name=tc["function"]["name"],
                        arguments="",
                    ),
                    "index": i,
                }
                content_chunks.append(
                    GenericStreamingChunk(
                        text="",
                        is_finished=False,
                        finish_reason="",
                        usage=None,
                        index=0,
                        tool_use=tool_use_chunk,
                    )
                )

                for arguments_delta in _split_tool_argument_chunks(
                    tc["function"]["arguments"]
                ):
                    content_chunks.append(
                        GenericStreamingChunk(
                            text="",
                            is_finished=False,
                            finish_reason="",
                            usage=None,
                            index=0,
                            tool_use={
                                "id": None,
                                "type": "function",
                                "function": ChatCompletionToolCallFunctionChunk(
                                    name=None,
                                    arguments=arguments_delta,
                                ),
                                "index": i,
                            },
                        )
                    )

            content_chunks.append(
                GenericStreamingChunk(
                    text="",
                    is_finished=True,
                    finish_reason="tool_calls",
                    usage=None,
                    index=0,
                    tool_use=None,
                )
            )
        else:
            # No tool calls — emit full text and signal end
            content_chunks.append(
                GenericStreamingChunk(
                    text=clean_text or text,
                    is_finished=True,
                    finish_reason="stop",
                    usage=None,
                    index=0,
                    tool_use=None,
                )
            )

        # thinking → content (in order)
        self._pending_chunks = thinking_chunks + content_chunks

    # ------------------------------------------------------------------
    # Sync iterator — override __next__ for full-response buffering
    # ------------------------------------------------------------------

    def __next__(self) -> GenericStreamingChunk:  # type: ignore[override]
        # Drain any pending chunks queued from _finalize()
        if self._pending_chunks:
            return self._pending_chunks.pop(0)

        if self._stream_done:
            raise StopIteration

        # Consume SSE lines until the stream ends
        while True:
            try:
                raw_chunk = self.response_iterator.__next__()
            except StopIteration:
                self._stream_done = True
                if self._has_tools:
                    self._finalize()
                    if self._pending_chunks:
                        return self._pending_chunks.pop(0)
                raise StopIteration

            if self._is_done_line(raw_chunk):
                self._stream_done = True
                if self._has_tools:
                    self._finalize()
                    if self._pending_chunks:
                        return self._pending_chunks.pop(0)
                return GenericStreamingChunk(
                    text="",
                    is_finished=True,
                    finish_reason="stop",
                    usage=None,
                    index=0,
                    tool_use=None,
                )

            parsed_dict = self._parse_raw_line(raw_chunk)
            if parsed_dict is None:
                continue

            parsed = self._config._parse_sider_event(parsed_dict)

            if self._has_tools:
                # Buffered path: accumulate everything and emit only finalized chunks.
                if parsed["event_type"] == "thinking":
                    self._accumulated_thinking += parsed.get("thinking_text", "")
                elif parsed["event_type"] == "text":
                    self._accumulated_text += parsed["text"]
                elif parsed["event_type"] == "error":
                    self._accumulated_text += f"\n[Error: {parsed['error_msg']}]"
                continue

            # No-tools path: stream incrementally
            if parsed["event_type"] == "thinking":
                thinking_text = parsed.get("thinking_text", "")
                if thinking_text:
                    return GenericStreamingChunk(
                        text="",
                        is_finished=False,
                        finish_reason="",
                        usage=None,
                        index=0,
                        tool_use=None,
                        reasoning_content=thinking_text,
                    )
                continue
            elif parsed["event_type"] == "thinking_done":
                continue
            elif parsed["event_type"] == "text":
                return GenericStreamingChunk(
                    text=parsed["text"],
                    is_finished=False,
                    finish_reason="",
                    usage=None,
                    index=0,
                    tool_use=None,
                )
            elif parsed["event_type"] == "error":
                return GenericStreamingChunk(
                    text=f"\n[Error: {parsed['error_msg']}]",
                    is_finished=False,
                    finish_reason="",
                    usage=None,
                    index=0,
                    tool_use=None,
                )
            # Skip quota / search_result / unknown events
            continue

    # ------------------------------------------------------------------
    # Async iterator
    # ------------------------------------------------------------------

    async def __anext__(self) -> GenericStreamingChunk:  # type: ignore[override]
        if self._pending_chunks:
            return self._pending_chunks.pop(0)

        if self._stream_done:
            raise StopAsyncIteration

        while True:
            try:
                raw_chunk = await self.async_response_iterator.__anext__()
            except StopAsyncIteration:
                self._stream_done = True
                if self._has_tools:
                    self._finalize()
                    if self._pending_chunks:
                        return self._pending_chunks.pop(0)
                raise StopAsyncIteration

            if self._is_done_line(raw_chunk):
                self._stream_done = True
                if self._has_tools:
                    self._finalize()
                    if self._pending_chunks:
                        return self._pending_chunks.pop(0)
                return GenericStreamingChunk(
                    text="",
                    is_finished=True,
                    finish_reason="stop",
                    usage=None,
                    index=0,
                    tool_use=None,
                )

            parsed_dict = self._parse_raw_line(raw_chunk)
            if parsed_dict is None:
                continue

            parsed = self._config._parse_sider_event(parsed_dict)

            if self._has_tools:
                # Buffered path: accumulate everything and emit only finalized chunks.
                if parsed["event_type"] == "thinking":
                    self._accumulated_thinking += parsed.get("thinking_text", "")
                elif parsed["event_type"] == "text":
                    self._accumulated_text += parsed["text"]
                elif parsed["event_type"] == "error":
                    self._accumulated_text += f"\n[Error: {parsed['error_msg']}]"
                continue

            # No-tools path: stream incrementally
            if parsed["event_type"] == "thinking":
                thinking_text = parsed.get("thinking_text", "")
                if thinking_text:
                    return GenericStreamingChunk(
                        text="",
                        is_finished=False,
                        finish_reason="",
                        usage=None,
                        index=0,
                        tool_use=None,
                        reasoning_content=thinking_text,
                    )
                continue
            elif parsed["event_type"] == "thinking_done":
                continue
            elif parsed["event_type"] == "text":
                return GenericStreamingChunk(
                    text=parsed["text"],
                    is_finished=False,
                    finish_reason="",
                    usage=None,
                    index=0,
                    tool_use=None,
                )
            elif parsed["event_type"] == "error":
                return GenericStreamingChunk(
                    text=f"\n[Error: {parsed['error_msg']}]",
                    is_finished=False,
                    finish_reason="",
                    usage=None,
                    index=0,
                    tool_use=None,
                )
            # Skip quota / search_result / unknown events
            continue

    # chunk_parser kept for compatibility but not used by the overridden __next__
    def chunk_parser(self, chunk: dict) -> GenericStreamingChunk:
        parsed = self._config._parse_sider_event(chunk)
        if parsed["event_type"] == "thinking":
            self._accumulated_thinking += parsed.get("thinking_text", "")
        elif parsed["event_type"] == "text":
            self._accumulated_text += parsed["text"]
        elif parsed["event_type"] == "error":
            self._accumulated_text += f"\n[Error: {parsed['error_msg']}]"
        return GenericStreamingChunk(
            text="",
            is_finished=False,
            finish_reason="",
            usage=None,
            index=0,
            tool_use=None,
        )
