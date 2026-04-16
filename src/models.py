"""Model configuration for XPU_Agents monitor workflow.

Primary path: local llama.cpp SYCL server with Qwen3.5 2B.
Fallback path: Gemini API (optional) when local inference is unavailable.
"""

import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import requests
from smolagents import OpenAIServerModel, Tool
from smolagents.models import (
    ChatMessage,
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
    MessageRole,
    TokenUsage,
    get_tool_json_schema,
)

# ── Model-family sampling defaults ────────────────────────────────────────────
# Qwen3.5: official recommended non-thinking tool-calling params
QWEN_TOOL_PARAMS = {
    "temperature": 0.7,
    "top_p": 0.8,
    "presence_penalty": 1.5,
    "max_tokens": 1024,  # Per-step cap (server context is 65536)
}

# LFM2.5: official recommended generation params (low temp for precision)
LFM_TOOL_PARAMS = {
    "temperature": 0.1,
    "top_k": 50,
    "repetition_penalty": 1.05,
    "max_tokens": 1024,
}

# Gemma 4: Google recommended params for instruction-following
GEMMA4_TOOL_PARAMS = {
    "temperature": 0.7,
    "top_p": 0.95,
    "max_tokens": 1024,
}

# Backward-compat alias — callers that import TOOL_CALLING_PARAMS still work
TOOL_CALLING_PARAMS = QWEN_TOOL_PARAMS

# Sampling for reasoning tasks (non-thinking)
REASONING_PARAMS = {
    "temperature": 1.0,
    "top_p": 0.95,
    "presence_penalty": 1.5,
    "max_tokens": 1024,
}

LLAMA_CPP_BASE = "http://localhost:8080/v1"

# Default model for the primary agent pipeline (Qwen3.5 family)
DEFAULT_MODEL_SIZE = "qwen"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash-lite"


def _resolve_gemini_model(model_size: str | None) -> str:
    """Resolve Gemini model aliases and environment override.

    Accepted aliases:
    - gemini, flash-lite, gemini-lite -> gemini-2.5-flash-lite
    - flash, gemini-flash -> gemini-2.5-flash

    Environment override:
    - XPUAGENTS_GEMINI_MODEL
    """
    env_model = (os.environ.get("XPUAGENTS_GEMINI_MODEL") or "").strip()
    value = (model_size or "").strip()
    norm = value.lower()

    if not value:
        return env_model or DEFAULT_GEMINI_MODEL

    if norm in {"gemini", "flash-lite", "gemini-lite"}:
        return env_model or DEFAULT_GEMINI_MODEL

    if norm in {"flash", "gemini-flash"}:
        return "gemini-2.5-flash"

    if "gemini" in norm:
        return value

    return env_model or DEFAULT_GEMINI_MODEL


# ── Plain-text → final_answer fallback ────────────────────────────────────────
def _parse_tool_calls_with_fallback(message: ChatMessage, tool_name_key: str, tool_arguments_key: str) -> ChatMessage:
    """parse_tool_calls that wraps bare text in a final_answer call.

    Small models often produce a perfectly good answer as plain text instead of
    calling the final_answer tool.  The default smolagents parse_tool_calls raises
    AgentParsingError in that case, wasting a step.  This override:

    1. Tries the standard JSON-in-text parse ({"name": ..., "arguments": ...}).
    2. On failure, wraps the entire text content in a final_answer tool call so
       the agent can finish normally.
    """
    message.role = MessageRole.ASSISTANT
    if not message.tool_calls:
        raw_content = message.content if message.content is not None else ""
        # Try standard parse first
        try:
            from smolagents.models import get_tool_call_from_text, parse_json_if_needed
            message.tool_calls = [
                get_tool_call_from_text(raw_content, tool_name_key, tool_arguments_key)
            ]
            for tc in message.tool_calls:
                tc.function.arguments = parse_json_if_needed(tc.function.arguments)
            return message
        except (ValueError, KeyError, IndexError):
            pass
        # Fallback: treat text as a direct answer
        answer_text = raw_content.strip() or "Model produced no content; retry or fallback is required."
        message.tool_calls = [
            ChatMessageToolCall(
                id=str(uuid.uuid4()),
                type="function",
                function=ChatMessageToolCallFunction(
                    name="final_answer",
                    arguments={"answer": answer_text},
                ),
            )
        ]
        return message
    # If tool_calls already present, just parse arguments
    for tc in (message.tool_calls or []):
        from smolagents.models import parse_json_if_needed
        tc.function.arguments = parse_json_if_needed(tc.function.arguments)
    return message


# ── Model family detection ────────────────────────────────────────────────────
def _detect_family(model_id: str) -> str:
    """Detect model family from model ID or GGUF filename.

    Returns 'lfm2', 'gemma4', or 'qwen3' (default).
    """
    lower = model_id.lower()
    if "lfm" in lower:
        return "lfm2"
    if "gemma" in lower:
        return "gemma4"
    return "qwen3"


class LlamaCppModel(OpenAIServerModel):
    """llama.cpp model with model-family-aware tool calling.

    Qwen3.5: The embedded Jinja template ALWAYS emits '<think>\\n\\n</think>' as
    the first assistant token (even when thinking is disabled), which crashes
    llama.cpp's JSON grammar sampler whenever tools is present in the request body.
    Fix: bypass grammar enforcement → inject tool descriptions as a system message
    and parse <tool_call> XML from output.

    LFM2.5: No <think> prefix issue. We pass tools directly in the request body,
    which activates llama.cpp's grammar-constrained JSON tool calling. This forces
    the model to produce valid JSON tool calls — significantly more reliable than
    unconstrained generation.
    """

    # Exact system-message format produced by the Qwen3.5 Jinja template when tools are present
    _TOOL_HEADER = (
        "# Tools\n\n"
        "You have access to the following functions:\n\n"
        "<tools>"
    )
    _TOOL_FOOTER = (
        "\n</tools>\n\n"
        "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        "<tool_call>\n"
        "<function=example_function_name>\n"
        "<parameter=example_parameter_1>\n"
        "value_1\n"
        "</parameter>\n"
        "<parameter=example_parameter_2>\n"
        "This is the value for the second parameter\n"
        "that can span\n"
        "multiple lines\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n\n"
        "<IMPORTANT>\n"
        "Reminder:\n"
        "- Function calls MUST follow the specified format: an inner <function=...></function> "
        "block must be nested within <tool_call></tool_call> XML tags\n"
        "- Required parameters MUST be specified\n"
        "- You may provide optional reasoning for your function call in natural language BEFORE "
        "the function call, but NOT after.\n"
        "- If there is no function call available, answer the question like normal with your "
        "current knowledge and do not tell the user about function calls\n"
        "</IMPORTANT>"
    )

    def __init__(self, model_id: str, llamacpp_base: str = LLAMA_CPP_BASE, **kwargs):
        # Strip trailing /v1 so we can build paths cleanly
        self.llamacpp_base = llamacpp_base.rstrip("/")
        if self.llamacpp_base.endswith("/v1"):
            self.llamacpp_base = self.llamacpp_base[:-3]
        self._call_metrics: list[dict] = []
        # Detect family from the server's *actual* loaded model, not the client-supplied
        # model_id. llama.cpp runs one model at a time; if the user selects e.g. lfm-1.2b
        # in the TUI while the server still has Qwen3.5-2B loaded, passing tools= in the
        # request body crashes the Qwen3.5 grammar sampler (<think> prefix → 400).
        self._family = self._detect_server_family(model_id)
        super().__init__(
            model_id=model_id,
            api_base=f"{self.llamacpp_base}/v1",
            api_key="not-needed",
            **kwargs,
        )

    def _detect_server_family(self, fallback_model_id: str) -> str:
        """Query /v1/models to get the actual loaded model family.

        Falls back to detecting from the supplied model_id if the server is
        unreachable (e.g. first-time startup before health check passes).
        """
        try:
            r = requests.get(f"{self.llamacpp_base}/v1/models", timeout=2)
            if r.status_code == 200:
                models = r.json().get("data", [])
                if models:
                    return _detect_family(models[0].get("id", fallback_model_id))
        except Exception:
            pass
        return _detect_family(fallback_model_id)

    @classmethod
    def _build_tool_system(cls, tools: list) -> str:
        """Build the tool-calling system message matching the Qwen3.5 Jinja template."""
        tools_json = "\n".join(
            json.dumps(get_tool_json_schema(t), ensure_ascii=False) for t in tools
        )
        return cls._TOOL_HEADER + "\n" + tools_json + cls._TOOL_FOOTER

    @staticmethod
    def _parse_xml_tool_calls(content: str) -> tuple:
        """Extract tool calls from model output with three-tier fallback.

        1. <tool_call><function=NAME>...<parameter=K>V</parameter>...</function></tool_call>
        2. <function=NAME>...</function>  (no outer <tool_call> wrapper)
        3. Action: {JSON}  (smolagents JSON style, sometimes emitted by Qwen3.5 for
           final_answer, often with stray </parameter></function> XML suffix)

        Returns (tool_calls_list_or_None, remaining_text).
        Also strips <think>...</think> blocks from the output.
        """
        import re
        # Strip <think>...</think> blocks (always present; may be empty)
        clean = re.sub(r"<think>.*?</think>\s*", "", content, flags=re.DOTALL).strip()

        def _parse_params_loose(block: str) -> dict:
            """Parse <parameter=...> blocks even if </parameter> tags are missing."""
            args: dict[str, str] = {}
            starts = list(re.finditer(r"<parameter=([^\n>]+)>\s*", block, re.DOTALL))
            for i, m in enumerate(starts):
                key = m.group(1).strip()
                start = m.end()
                end = starts[i + 1].start() if i + 1 < len(starts) else len(block)
                val = block[start:end]
                val = re.sub(r"</parameter>\s*$", "", val, flags=re.DOTALL)
                val = re.sub(r"</function>\s*$", "", val, flags=re.DOTALL)
                val = re.sub(r"</tool_call>\s*$", "", val, flags=re.DOTALL)
                val = val.strip()
                if val:
                    args[key] = val
            return args

        tool_calls = []
        tc_re = re.compile(
            r"<tool_call>\s*"
            r"<function=([^\n>]+)>"
            r"(.*?)"
            r"</function>\s*"
            r"</tool_call>",
            re.DOTALL,
        )
        pm_re = re.compile(
            r"<parameter=([^\n>]+)>\s*(.*?)\s*</parameter>",
            re.DOTALL,
        )
        for tc_m in tc_re.finditer(clean):
            fn_name = tc_m.group(1).strip()
            args = _parse_params_loose(tc_m.group(2))
            tool_calls.append({
                "id": f"call_{len(tool_calls)}",
                "type": "function",
                "function": {"name": fn_name, "arguments": json.dumps(args)},
            })
        remaining = tc_re.sub("", clean).strip()

        if not tool_calls:
            # Fallback 1: <function=NAME>...</function> without <tool_call> wrapper.
            # Qwen3.5 sometimes omits the outer tags.
            fn_bare_re = re.compile(
                r"<function=([^\n>]+)>(.*?)</function>",
                re.DOTALL,
            )
            for fn_m in fn_bare_re.finditer(clean):
                fn_name = fn_m.group(1).strip()
                args = _parse_params_loose(fn_m.group(2))
                tool_calls.append({
                    "id": f"call_{len(tool_calls)}",
                    "type": "function",
                    "function": {"name": fn_name, "arguments": json.dumps(args)},
                })
            if tool_calls:
                remaining = fn_bare_re.sub("", clean).strip()

        if not tool_calls:
            # Fallback 1b: recover incomplete XML where </function> / </parameter> are missing.
            fn_start_re = re.compile(r"<function=([^\n>]+)>\s*", re.DOTALL)
            fn_starts = list(fn_start_re.finditer(clean))
            for i, fn_m in enumerate(fn_starts):
                fn_name = fn_m.group(1).strip()
                start = fn_m.end()
                end = fn_starts[i + 1].start() if i + 1 < len(fn_starts) else len(clean)
                block = clean[start:end]
                close_idx = block.find("</function>")
                if close_idx >= 0:
                    block = block[:close_idx]
                args = _parse_params_loose(block)
                if args:
                    tool_calls.append({
                        "id": f"call_{len(tool_calls)}",
                        "type": "function",
                        "function": {"name": fn_name, "arguments": json.dumps(args)},
                    })
            if tool_calls:
                remaining = re.sub(r"<tool_call>.*", "", clean, flags=re.DOTALL).strip()

        if not tool_calls:
            # Fallback 2: Action: {JSON}  (smolagents-style JSON, emitted by Qwen3.5 for
            # final_answer).  Strip stray XML closing tags first, then use raw_decode so
            # we stop at the first valid JSON object regardless of trailing garbage.
            stripped = re.sub(r"</(?:parameter|function|tool_call)>\s*", "", clean).strip()
            action_m = re.search(r"Action:\s*(\{)", stripped)
            if action_m:
                blob_start = action_m.start(1)
                try:
                    action, _ = json.JSONDecoder().raw_decode(stripped[blob_start:])
                    if isinstance(action, dict) and "name" in action:
                        tool_calls.append({
                            "id": "call_0",
                            "type": "function",
                            "function": {
                                "name": action["name"],
                                "arguments": json.dumps(action.get("arguments", {})),
                            },
                        })
                        remaining = stripped[: action_m.start()].strip()
                except (json.JSONDecodeError, KeyError, ValueError):
                    pass

        # Always strip residual stray XML tags from the returned content
        remaining = re.sub(r"</(?:parameter|function|tool_call)>\s*", "", remaining).strip()
        remaining = re.sub(r"<(?:tool_call|function=[^>]+|parameter=[^>]+)>\s*", "", remaining).strip()
        return (tool_calls or None), remaining

    @staticmethod
    def _flatten_content(msg: dict) -> dict:
        """Flatten OpenAI multi-part content arrays to plain strings."""
        content = msg.get("content")
        if isinstance(content, list):
            parts = [
                p.get("text", "") if isinstance(p, dict) and p.get("type") == "text" else str(p)
                for p in content
            ]
            return {**msg, "content": "\n".join(parts)}
        return msg

    @staticmethod
    def _fix_tool_call_args(msg: dict) -> dict:
        """Convert tool_calls.arguments from JSON string to dict.

        The Qwen3.5 Jinja template uses '{% for k, v in tc.arguments|items %}',
        which requires arguments to be a dict, not a JSON string.
        """
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            new_tcs = []
            for tc in msg["tool_calls"]:
                fn = tc.get("function", {})
                args = fn.get("arguments", "{}")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except (json.JSONDecodeError, ValueError):
                        args = {}
                new_tcs.append({**tc, "function": {**fn, "arguments": args}})
            return {**msg, "tool_calls": new_tcs}
        return msg

    def generate(
        self,
        messages,
        stop_sequences=None,
        response_format=None,
        tools_to_call_from=None,
        **kwargs,
    ) -> ChatMessage:
        if self._family in ("lfm2", "gemma4"):
            return self._generate_native(messages, stop_sequences, response_format,
                                         tools_to_call_from, **kwargs)
        return self._generate_qwen_xml(messages, stop_sequences, response_format,
                                       tools_to_call_from, **kwargs)

    # ── LFM2.5: native grammar-constrained JSON tool calling ─────────────
    def _generate_native(
        self, messages, stop_sequences, response_format, tools_to_call_from, **kwargs,
    ) -> ChatMessage:
        """LFM2.5 path — pass tools in the body so llama.cpp activates grammar
        constraints. No <think> prefix crash to worry about."""
        completion_kwargs = self._prepare_completion_kwargs(
            messages=messages,
            stop_sequences=stop_sequences,
            response_format=response_format,
            tools_to_call_from=tools_to_call_from,
            model=self.model_id,
            custom_role_conversions=self.custom_role_conversions,
            convert_images_to_image_urls=True,
            **kwargs,
        )

        flat_messages = [
            self._flatten_content(m) for m in completion_kwargs["messages"]
        ]

        body: dict = {
            "model": completion_kwargs.get("model", self.model_id),
            "messages": flat_messages,
            "stream": False,
        }
        # Pass tools through → activates grammar-constrained generation
        if "tools" in completion_kwargs:
            body["tools"] = completion_kwargs["tools"]
        if "tool_choice" in completion_kwargs:
            body["tool_choice"] = completion_kwargs["tool_choice"]
        for k in ("temperature", "top_p", "top_k", "repetition_penalty",
                   "presence_penalty", "max_tokens", "stop"):
            if k in completion_kwargs:
                body[k] = completion_kwargs[k]

        data = self._post_with_retry(body)

        choice = data.get("choices", [{}])[0]
        msg = choice.get("message", {})
        content = msg.get("content", "") or None
        # llama.cpp returns tool_calls in standard OpenAI format when grammar is active
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            for i, tc in enumerate(tool_calls):
                if "id" not in tc:
                    tc["id"] = f"call_{i}"
                if "type" not in tc:
                    tc["type"] = "function"
                fn = tc.get("function", {})
                args = fn.get("arguments", "{}")
                if isinstance(args, dict):
                    fn["arguments"] = json.dumps(args)

        usage = data.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0) or 0
        completion_tokens = usage.get("completion_tokens", 0) or 0
        wall_s = time.monotonic() - self._wall_start
        self._call_metrics.append({
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "wall_s": wall_s,
        })
        return ChatMessage.from_dict(
            {"role": msg.get("role", "assistant"), "content": content,
             "tool_calls": tool_calls or None},
            raw=data,
            token_usage=TokenUsage(
                input_tokens=prompt_tokens, output_tokens=completion_tokens,
            ),
        )

    # ── Qwen3.5: XML tool calling (grammar bypass) ──────────────────────
    def _generate_qwen_xml(
        self, messages, stop_sequences, response_format, tools_to_call_from, **kwargs,
    ) -> ChatMessage:
        """Qwen3.5 path — bypass grammar enforcement, inject tools as system
        message, parse <tool_call> XML from output."""
        # Pass tools_to_call_from=None so smolagents does NOT add tools/tool_choice
        completion_kwargs = self._prepare_completion_kwargs(
            messages=messages,
            stop_sequences=stop_sequences,
            response_format=response_format,
            tools_to_call_from=None,
            model=self.model_id,
            custom_role_conversions=self.custom_role_conversions,
            convert_images_to_image_urls=True,
            **kwargs,
        )

        # Flatten content arrays + convert tool_call.arguments for Jinja template
        flat_messages = [
            self._fix_tool_call_args(self._flatten_content(m))
            for m in completion_kwargs["messages"]
        ]

        # Inject tool descriptions as system message — replicates what the Jinja template would
        # build if tools were in the body, but WITHOUT activating grammar enforcement
        if tools_to_call_from:
            tool_sys = self._build_tool_system(tools_to_call_from)
            if flat_messages and flat_messages[0].get("role") == "system":
                existing = flat_messages[0].get("content", "")
                merged = tool_sys + ("\n\n" + existing if existing else "")
                flat_messages[0] = {**flat_messages[0], "content": merged}
            else:
                flat_messages.insert(0, {"role": "system", "content": tool_sys})

        # POST WITHOUT tools/tool_choice — no grammar sampler — no crash
        body: dict = {
            "model": completion_kwargs.get("model", self.model_id),
            "messages": flat_messages,
            "stream": False,
        }
        for k in ("temperature", "top_p", "presence_penalty", "max_tokens", "stop"):
            if k in completion_kwargs:
                body[k] = completion_kwargs[k]

        data = self._post_with_retry(body)

        choice = data.get("choices", [{}])[0]
        msg = choice.get("message", {})
        raw_content = msg.get("content", "") or ""

        # Parse XML tool calls and strip <think>...</think> blocks from the response
        tool_calls, content = self._parse_xml_tool_calls(raw_content)
        final_content = content if content else None

        usage = data.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0) or 0
        completion_tokens = usage.get("completion_tokens", 0) or 0
        wall_s = time.monotonic() - self._wall_start
        timings = data.get("timings", {})
        self._call_metrics.append({
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "wall_s": wall_s,
            "decode_tps": timings.get("predicted_per_second") or 0.0,
            "prefill_tps": timings.get("prompt_per_second") or 0.0,
        })
        return ChatMessage.from_dict(
            {"role": msg.get("role", "assistant"), "content": final_content,
             "tool_calls": tool_calls},
            raw=data,
            token_usage=TokenUsage(
                input_tokens=prompt_tokens, output_tokens=completion_tokens,
            ),
        )

    def _post_with_retry(self, body: dict) -> dict:
        """POST to /v1/chat/completions with connection retry."""
        self._wall_start = time.monotonic()
        _max_retries = 2
        for _attempt in range(_max_retries + 1):
            try:
                resp = requests.post(
                    f"{self.llamacpp_base}/v1/chat/completions",
                    json=body,
                    timeout=300,
                )
                resp.raise_for_status()
                return resp.json()
            except requests.exceptions.ConnectionError:
                if _attempt == _max_retries:
                    raise
                time.sleep(1.0 * (_attempt + 1))  # 1 s, then 2 s

    def get_run_metrics(self) -> dict:
        """Return aggregated metrics across all generate() calls since instantiation."""
        if not self._call_metrics:
            return {}
        total_prompt = sum(m["prompt_tokens"] for m in self._call_metrics)
        total_completion = sum(m["completion_tokens"] for m in self._call_metrics)
        total_wall_s = sum(m["wall_s"] for m in self._call_metrics)
        # Weighted averages using server-reported timings from the `timings` field.
        w_decode = sum(m["completion_tokens"] for m in self._call_metrics if m.get("decode_tps"))
        avg_decode = (
            sum(m["decode_tps"] * m["completion_tokens"] for m in self._call_metrics if m.get("decode_tps")) / w_decode
            if w_decode else total_completion / total_wall_s if total_wall_s else 0.0
        )
        w_prefill = sum(m["prompt_tokens"] for m in self._call_metrics if m.get("prefill_tps"))
        avg_prefill = (
            sum(m["prefill_tps"] * m["prompt_tokens"] for m in self._call_metrics if m.get("prefill_tps")) / w_prefill
            if w_prefill else None
        )
        return {
            "calls": len(self._call_metrics),
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "decode_tps": avg_decode,
            "prefill_tps": avg_prefill,
            "total_duration_s": total_wall_s,
            "thinking": "off (enable_thinking=false)",
            "thinking_tokens": 0,
        }

    def parse_tool_calls(self, message: ChatMessage) -> ChatMessage:
        return _parse_tool_calls_with_fallback(message, self.tool_name_key, self.tool_arguments_key)


# ── Gemini Flash via google-genai SDK ─────────────────────────────────────────

class GeminiModel:
    """Lightweight wrapper around Google Gemini Flash for the monitoring agent.

    Uses the google-genai SDK.  Requires GOOGLE_API_KEY env var.
    Implements the same interface as smolagents model classes (generate, parse_tool_calls).
    """

    def __init__(self, model_id: str = DEFAULT_GEMINI_MODEL, **kwargs):
        try:
            from google import genai
        except ImportError:
            raise ImportError(
                "google-genai is required for Gemini backend. Install with: pip install google-genai"
            )
        api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "Set GOOGLE_API_KEY or GEMINI_API_KEY (in .env or environment) for Gemini backend"
            )
        self.model_id = model_id
        self._client = genai.Client(api_key=api_key)
        self._call_metrics: list[dict] = []
        self.tool_name_key = "name"
        self.tool_arguments_key = "arguments"

    @staticmethod
    def _retry_delay_from_error(exc: Exception, attempt: int) -> float | None:
        """Return retry delay in seconds for transient Gemini errors, else None."""
        import re

        text = str(exc)
        if " 429 " not in text and " 503 " not in text and "RESOURCE_EXHAUSTED" not in text and "UNAVAILABLE" not in text:
            return None

        # Prefer server-provided retry delay when present.
        m = re.search(r"'retryDelay':\s*'(?P<s>\d+)s'", text)
        if m:
            return float(m.group("s"))

        # Fallback exponential backoff with cap.
        return min(20.0, float(2 ** attempt))

    @staticmethod
    def _extract_response_content_and_tools(response) -> tuple[str | None, list[dict] | None]:
        """Extract text and function-call tool payloads from a Gemini SDK response."""
        text_parts: list[str] = []
        tool_calls: list[dict] = []

        candidates = getattr(response, "candidates", None) or []
        if candidates:
            candidate = candidates[0]
            candidate_content = getattr(candidate, "content", None)
            parts = getattr(candidate_content, "parts", None) or []
            for part in parts:
                p_text = getattr(part, "text", None)
                if p_text:
                    text_parts.append(p_text)
                fc = getattr(part, "function_call", None)
                if fc:
                    fc_args = getattr(fc, "args", None)
                    if isinstance(fc_args, dict):
                        fc_args_json = json.dumps(fc_args)
                    elif fc_args:
                        try:
                            fc_args_json = json.dumps(dict(fc_args))
                        except Exception:
                            fc_args_json = "{}"
                    else:
                        fc_args_json = "{}"
                    tool_calls.append({
                        "id": f"call_{len(tool_calls)}",
                        "type": "function",
                        "function": {
                            "name": getattr(fc, "name", "unknown_function"),
                            "arguments": fc_args_json,
                        },
                    })

        # Some SDK builds expose function calls at response-level.
        if not tool_calls:
            response_level_calls = getattr(response, "function_calls", None) or []
            for fc in response_level_calls:
                fc_args = getattr(fc, "args", None)
                if isinstance(fc_args, dict):
                    fc_args_json = json.dumps(fc_args)
                elif fc_args:
                    try:
                        fc_args_json = json.dumps(dict(fc_args))
                    except Exception:
                        fc_args_json = "{}"
                else:
                    fc_args_json = "{}"
                tool_calls.append({
                    "id": f"call_{len(tool_calls)}",
                    "type": "function",
                    "function": {
                        "name": getattr(fc, "name", "unknown_function"),
                        "arguments": fc_args_json,
                    },
                })

        content_text = "\n".join(text_parts).strip() if text_parts else None
        if not content_text:
            raw_text = getattr(response, "text", None)
            if isinstance(raw_text, str) and raw_text.strip():
                content_text = raw_text.strip()

        return content_text, (tool_calls or None)

    def generate(
        self,
        messages: list,
        stop_sequences: list[str] | None = None,
        response_format=None,
        tools_to_call_from: list[Tool] | None = None,
        **kwargs,
    ) -> ChatMessage:
        from google.genai import types

        # Convert smolagents messages to Gemini format
        contents = []
        system_text = None
        for msg in messages:
            if isinstance(msg, dict):
                role = msg.get("role", "user")
                content = msg.get("content", "")
            else:
                role = msg.role if hasattr(msg, "role") else "user"
                content = msg.content if hasattr(msg, "content") else str(msg)

            if isinstance(content, list):
                parts = []
                for p in content:
                    if isinstance(p, dict) and p.get("type") == "text":
                        parts.append(p.get("text", ""))
                    elif isinstance(p, str):
                        parts.append(p)
                content = "\n".join(parts)

            role_str = str(role).lower().replace("messagerol.", "").replace("messagerole.", "")
            if "system" in role_str:
                system_text = content
            elif "assistant" in role_str:
                contents.append(types.Content(role="model", parts=[types.Part(text=content or "")]))
            else:
                contents.append(types.Content(role="user", parts=[types.Part(text=content or "")]))

        # Build tool declarations for Gemini
        gemini_tools = None
        if tools_to_call_from:
            func_decls = []
            for tool in tools_to_call_from:
                schema = get_tool_json_schema(tool)
                fn = schema.get("function", schema)
                params = fn.get("parameters", {})
                func_decls.append(types.FunctionDeclaration(
                    name=fn.get("name", tool.name),
                    description=fn.get("description", ""),
                    parameters=params if params else None,
                ))
            gemini_tools = [types.Tool(function_declarations=func_decls)]

        config = types.GenerateContentConfig(
            system_instruction=system_text,
            tools=gemini_tools,
            temperature=kwargs.get("temperature", 0.7),
            max_output_tokens=kwargs.get("max_tokens", 1024),
        )
        if stop_sequences:
            config.stop_sequences = stop_sequences

        t0 = time.monotonic()
        response = None
        content_text: str | None = None
        tool_calls: list[dict] | None = None
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                response = self._client.models.generate_content(
                    model=self.model_id,
                    contents=contents,
                    config=config,
                )
                content_text, tool_calls = self._extract_response_content_and_tools(response)
                if content_text is None and not tool_calls:
                    # Transient empty turns happen under load; retry before failing.
                    if attempt < 2:
                        time.sleep(min(6.0, 1.5 * (attempt + 1)))
                        continue
                    raise RuntimeError("Gemini returned no content and no tool calls")
                break
            except Exception as exc:
                last_exc = exc
                delay = self._retry_delay_from_error(exc, attempt + 1)
                if delay is None or attempt == 2:
                    raise
                time.sleep(delay)

        if response is None and last_exc is not None:
            raise last_exc

        wall_s = time.monotonic() - t0

        usage = response.usage_metadata if hasattr(response, "usage_metadata") else None
        prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0
        completion_tokens = getattr(usage, "candidates_token_count", 0) or 0

        self._call_metrics.append({
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "wall_s": wall_s,
        })

        return ChatMessage.from_dict(
            {"role": "assistant", "content": content_text, "tool_calls": tool_calls},
            raw={"model": self.model_id},
            token_usage=TokenUsage(input_tokens=prompt_tokens, output_tokens=completion_tokens),
        )

    def parse_tool_calls(self, message: ChatMessage) -> ChatMessage:
        return _parse_tool_calls_with_fallback(message, self.tool_name_key, self.tool_arguments_key)

    def get_run_metrics(self) -> dict:
        if not self._call_metrics:
            return {}
        return {
            "calls": len(self._call_metrics),
            "prompt_tokens": sum(m["prompt_tokens"] for m in self._call_metrics),
            "completion_tokens": sum(m["completion_tokens"] for m in self._call_metrics),
            "total_duration_s": sum(m["wall_s"] for m in self._call_metrics),
        }


def get_model(
    model_size: str = DEFAULT_MODEL_SIZE,
    api_base: str | None = None,
    backend: str | None = None,
    **kwargs,
) -> OpenAIServerModel | GeminiModel:
    """Create a model pointing at the local inference server.

        model_size can be:
            local llama.cpp: "qwen" (aliases: "2b", "qwen-2b")
            Gemini: any Gemini model id (e.g. "gemini-2.5-flash-lite")
        backend can be: "llamacpp", "gemini"
    """
    if backend is None:
        backend = os.environ.get("XPUAGENTS_BACKEND", "llamacpp").lower()

    if backend == "gemini":
        gemini_model = _resolve_gemini_model(model_size)
        return GeminiModel(model_id=gemini_model, **kwargs)

    if backend == "ollama":
        raise ValueError(
            "Ollama backend has been removed. Use backend='llamacpp' or backend='gemini'."
        )

    if backend != "llamacpp":
        raise ValueError(f"Unsupported backend '{backend}'. Use 'llamacpp' or 'gemini'.")

    # Local mode is intentionally fixed to the most reliable model family.
    if model_size not in {"qwen", "2b", "qwen-2b"}:
        model_size = "qwen"

    base = api_base or LLAMA_CPP_BASE
    gguf_name = LLAMACPP_GGUF_NAMES.get(model_size, "Qwen3.5-2B-Q4_K_M.gguf")
    merged = {**QWEN_TOOL_PARAMS, **kwargs}
    return LlamaCppModel(
        model_id=gguf_name,
        llamacpp_base=base,
        **merged,
    )

# llama.cpp GGUF filenames — server returns the filename as model_id
LLAMACPP_GGUF_NAMES = {
    # Qwen3.5 (lmstudio-community HuggingFace GGUFs)
    "qwen": "Qwen3.5-2B-Q4_K_M.gguf",
    "2b": "Qwen3.5-2B-Q4_K_M.gguf",
    "qwen-2b": "Qwen3.5-2B-Q4_K_M.gguf",
}


def try_restart_llamacpp_server() -> tuple[bool, str]:
    """Attempt to restart the llamacpp server using env vars set by xpu.bat / xpu.sh.

    Returns (success, message).  Blocks for up to ~3 minutes while polling.
    Only works when the TUI was launched via xpu.bat (Windows) or xpu.sh (Linux),
    because LLAMA_BIN / LLAMA_SERVER and MODEL must be present in the environment.
    """
    # ── Resolve binary ─────────────────────────────────────────────────────
    if sys.platform == "win32":
        llama_bin = os.environ.get("LLAMA_BIN", "")
        if not llama_bin:
            return False, "LLAMA_BIN env var not set — cannot auto-restart"
        exe = Path(llama_bin) / "llama-server.exe"
    else:
        llama_server_env = os.environ.get("LLAMA_SERVER", "")
        if not llama_server_env:
            return False, "LLAMA_SERVER env var not set — cannot auto-restart"
        exe = Path(llama_server_env)

    if not exe.exists():
        return False, f"llama-server binary not found at {exe}"

    # ── Resolve model ───────────────────────────────────────────────────────
    model = os.environ.get("MODEL", "")
    if not model or not Path(model).exists():
        return False, "MODEL env var not set or file not found"

    # ── Build command (mirrors xpu.bat / xpu.sh server args) ───────────────
    reasoning_env = os.environ.get("REASONING", "--reasoning-format none")
    reasoning_args = reasoning_env.split() if reasoning_env.strip() else []
    server_log = os.environ.get("SERVER_LOG", "")

    cmd = [
        str(exe), "-m", model,
        "-ngl", "99", "-c", "65536", "-np", "1",
        "--flash-attn", "on", "--no-warmup",
        "--no-cache-prompt", "--cache-reuse", "0",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "--mmap", "-sm", "none", "-mg", "0",
        "--host", "0.0.0.0", "--port", "8080",
        "--jinja",
    ] + reasoning_args + ["--timeout", "120"]

    # ── Kill any stale server process ───────────────────────────────────────
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/IM", "llama-server.exe"],
            capture_output=True,
        )
    else:
        subprocess.run(["pkill", "-f", "llama-server"], capture_output=True)
    time.sleep(1)

    # ── Launch in background ────────────────────────────────────────────────
    try:
        extra: dict = {}
        log_handle = None
        if server_log:
            Path(server_log).parent.mkdir(parents=True, exist_ok=True)
            log_handle = open(server_log, "ab")  # noqa: SIM115 (intentional long-lived handle)
            extra = {"stdout": log_handle, "stderr": log_handle}
        else:
            extra = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}

        if sys.platform == "win32":
            subprocess.Popen(cmd, **extra, creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            subprocess.Popen(cmd, **extra, start_new_session=True, close_fds=True)
    except Exception as exc:
        return False, f"Failed to start server process: {exc}"

    # ── Poll /health until ready ────────────────────────────────────────────
    health_url = LLAMA_CPP_BASE.replace("/v1", "") + "/health"
    for _ in range(90):  # up to 3 min (90 × 2 s)
        time.sleep(2)
        try:
            r = requests.get(health_url, timeout=3)
            if r.status_code == 200:
                return True, "Server restarted successfully."
        except Exception:
            pass

    return False, "Server did not become ready within 3 minutes."


def check_backend_health(backend: str, model_id: str | None = None) -> tuple[bool, str]:
    """Ping the inference backend. Returns (ok, human-readable message)."""
    if backend == "llamacpp":
        health_url = LLAMA_CPP_BASE.replace("/v1", "") + "/health"
        try:
            r = requests.get(health_url, timeout=3)
            if r.status_code == 200:
                return True, "llamacpp server is running"
            return False, f"llamacpp server returned HTTP {r.status_code}"
        except requests.exceptions.ConnectionError:
            return False, (
                "**llamacpp server is not running.**\n\n"
                "Start it first:\n```\nxpu server\n```\n"
                "Wait for `listening` to appear (first start has SYCL JIT compilation \u2014 1\u20133 min)."
            )
        except Exception as e:
            return False, f"llamacpp health check failed: {e}"
    if backend == "gemini":
        if os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"):
            return True, "Gemini API key is configured"
        return False, "Gemini API key not configured"

    if backend == "ollama":
        return False, "Ollama backend is not supported in this monitor-focused build"

    return False, f"Unknown backend '{backend}'"
