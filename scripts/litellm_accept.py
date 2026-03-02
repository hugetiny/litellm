#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_BASE_URL = "http://127.0.0.1:4000"


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str


def _read_env_file(path: str) -> Dict[str, str]:
    env: Dict[str, str] = {}
    if not os.path.exists(path):
        return env
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            env[k] = v
    return env


def _http_json(
    method: str,
    url: str,
    headers: Dict[str, str],
    payload: Optional[Dict[str, Any]] = None,
    timeout: int = 300,
) -> Dict[str, Any]:
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url=url, method=method, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw)


def _http_sse(
    url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: int = 300
) -> Tuple[bool, str, bool]:
    req = urllib.request.Request(
        url=url,
        method="POST",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
    )
    done = False
    content_parts: List[str] = []
    reasoning_seen = False
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                done = True
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            if isinstance(delta, dict):
                c = delta.get("content")
                if isinstance(c, str) and c:
                    content_parts.append(c)
                if delta.get("reasoning_content") is not None:
                    reasoning_seen = True
                if delta.get("thinking_blocks") is not None:
                    reasoning_seen = True
    return done, "".join(content_parts), reasoning_seen


def _extract_assistant_message(resp: Dict[str, Any]) -> Dict[str, Any]:
    choices = resp.get("choices") or []
    if not choices:
        return {}
    return choices[0].get("message") or {}


def _extract_tool_call(resp: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    choices = resp.get("choices") or []
    if not choices:
        return None, None
    choice = choices[0]
    msg = choice.get("message") or {}
    tool_calls = msg.get("tool_calls") or []
    if not tool_calls:
        return None, choice.get("finish_reason")
    return tool_calls[0], choice.get("finish_reason")


def _safe_json_loads(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, str):
        return {}
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _tool_payload(model: str, user_text: str, forced_tool: str) -> Dict[str, Any]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search web",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        },
    ]
    return {
        "model": model,
        "messages": [{"role": "user", "content": user_text}],
        "tools": tools,
        "tool_choice": {"type": "function", "function": {"name": forced_tool}},
        "stream": False,
    }


def _run_model_checks(
    model: str, base_url: str, headers: Dict[str, str], timeout: int
) -> List[CheckResult]:
    results: List[CheckResult] = []
    chat_url = f"{base_url}/v1/chat/completions"

    # 1) basic
    token = f"BASIC_OK_{model.replace('/', '_')}"
    basic_payload = {
        "model": model,
        "messages": [{"role": "user", "content": f"Only reply: {token}"}],
        "stream": False,
    }
    try:
        basic = _http_json("POST", chat_url, headers, basic_payload, timeout=timeout)
        msg = _extract_assistant_message(basic).get("content", "")
        ok = isinstance(msg, str) and token in msg
        results.append(CheckResult("basic", ok, str(msg)[:200]))
    except Exception as e:
        results.append(CheckResult("basic", False, f"{type(e).__name__}: {e}"))

    # 2) stream
    stream_token = f"STREAM_OK_{model.replace('/', '_')}"
    stream_payload = {
        "model": model,
        "messages": [{"role": "user", "content": f"Only reply: {stream_token}"}],
        "stream": True,
    }
    try:
        done, content, _ = _http_sse(chat_url, headers, stream_payload, timeout=timeout)
        ok = done and (stream_token in content)
        results.append(CheckResult("stream", ok, content[:200]))
    except Exception as e:
        results.append(CheckResult("stream", False, f"{type(e).__name__}: {e}"))

    # 3) reasoning
    reasoning_payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": "Think step by step, then answer only number: 12*12"}
        ],
        "stream": True,
    }
    try:
        done, content, reasoning_seen = _http_sse(
            chat_url, headers, reasoning_payload, timeout=timeout
        )
        ok = done and ("144" in content)
        detail = f"content={content[:120]} reasoning_field={reasoning_seen}"
        results.append(CheckResult("reasoning", ok, detail))
    except Exception as e:
        results.append(CheckResult("reasoning", False, f"{type(e).__name__}: {e}"))

    # 4) tools: read
    try:
        read = _http_json(
            "POST",
            chat_url,
            headers,
            _tool_payload(model, "请调用read_file工具读取 /tmp/demo.txt", "read_file"),
            timeout=timeout,
        )
        tc, fr = _extract_tool_call(read)
        fn = (tc or {}).get("function", {})
        args = _safe_json_loads(fn.get("arguments"))
        ok = (
            fr == "tool_calls"
            and fn.get("name") == "read_file"
            and isinstance(args.get("path"), str)
            and args.get("path", "").startswith("/")
        )
        results.append(CheckResult("tool_read", ok, json.dumps(args, ensure_ascii=False)))
    except Exception as e:
        results.append(CheckResult("tool_read", False, f"{type(e).__name__}: {e}"))

    # 5) tools: write
    try:
        write = _http_json(
            "POST",
            chat_url,
            headers,
            _tool_payload(model, "请调用write_file工具把 hello 写入 /tmp/out.txt", "write_file"),
            timeout=timeout,
        )
        tc, fr = _extract_tool_call(write)
        fn = (tc or {}).get("function", {})
        args = _safe_json_loads(fn.get("arguments"))
        ok = (
            fr == "tool_calls"
            and fn.get("name") == "write_file"
            and isinstance(args.get("path"), str)
            and args.get("path", "").startswith("/")
            and isinstance(args.get("content"), str)
            and len(args.get("content", "")) > 0
        )
        results.append(CheckResult("tool_write", ok, json.dumps(args, ensure_ascii=False)))
    except Exception as e:
        results.append(CheckResult("tool_write", False, f"{type(e).__name__}: {e}"))

    # 6) tools: search
    try:
        search = _http_json(
            "POST",
            chat_url,
            headers,
            _tool_payload(model, "请调用web_search工具搜索 LiteLLM", "web_search"),
            timeout=timeout,
        )
        tc, fr = _extract_tool_call(search)
        fn = (tc or {}).get("function", {})
        args = _safe_json_loads(fn.get("arguments"))
        ok = (
            fr == "tool_calls"
            and fn.get("name") == "web_search"
            and isinstance(args.get("query"), str)
            and len(args.get("query", "")) > 0
        )
        results.append(CheckResult("tool_search", ok, json.dumps(args, ensure_ascii=False)))
    except Exception as e:
        results.append(CheckResult("tool_search", False, f"{type(e).__name__}: {e}"))

    return results


def _list_models(base_url: str, headers: Dict[str, str], timeout: int) -> List[str]:
    resp = _http_json("GET", f"{base_url}/v1/models", headers, None, timeout=timeout)
    data = resp.get("data") or []
    return [m.get("id") for m in data if isinstance(m, dict) and m.get("id")]


def _wait_ready(base_url: str, headers: Dict[str, str], timeout_sec: int) -> bool:
    end = time.time() + timeout_sec
    while time.time() < end:
        try:
            _list_models(base_url, headers, timeout=10)
            return True
        except Exception:
            time.sleep(2)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="LiteLLM unified acceptance runner")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--master-key", default=None)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--wait-seconds", type=int, default=1800)
    parser.add_argument("--auto-start", action="store_true")
    parser.add_argument("--models", default=None, help="Comma-separated model ids")
    args = parser.parse_args()

    repo_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    env_file_vals = _read_env_file(os.path.join(repo_dir, ".env"))
    master_key = (
        args.master_key
        or os.environ.get("LITELLM_MASTER_KEY")
        or env_file_vals.get("LITELLM_MASTER_KEY")
        or "admin"
    )
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {master_key}",
    }

    if args.auto_start:
        subprocess.run(["litellm-ui", "daemon"], check=False)

    if not _wait_ready(args.base_url, headers, args.wait_seconds):
        print("ERROR: LiteLLM not ready within wait timeout", file=sys.stderr)
        return 2

    models: List[str]
    if args.models:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
    else:
        models = _list_models(args.base_url, headers, timeout=args.timeout)

    if not models:
        print("ERROR: no models found", file=sys.stderr)
        return 2

    any_fail = False
    print(f"Acceptance target models ({len(models)}): {', '.join(models)}")
    for m in models:
        checks = _run_model_checks(m, args.base_url, headers, timeout=args.timeout)
        print(f"\n[{m}]")
        for c in checks:
            status = "PASS" if c.ok else "FAIL"
            print(f"- {c.name:11s} {status} | {c.detail}")
            if not c.ok:
                any_fail = True

    print("\nFinal:", "FAIL" if any_fail else "PASS")
    return 1 if any_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
