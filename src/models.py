"""Model configuration for XPU_Agents.

Connects to Ollama via its native API with thinking disabled.
Falls back to llama.cpp server if XPUAGENTS_BACKEND=llamacpp.
"""

import json
import os

import requests
from smolagents import OpenAIServerModel, Tool
from smolagents.models import ChatMessage, MessageRole, TokenUsage, get_tool_json_schema

# Official Qwen3.5 recommended sampling for non-thinking tool-calling
TOOL_CALLING_PARAMS = {
    "temperature": 0.7,
    "top_p": 0.8,
    "presence_penalty": 1.5,
    "max_tokens": 512,
}

# Sampling for reasoning tasks (non-thinking)
REASONING_PARAMS = {
    "temperature": 1.0,
    "top_p": 0.95,
    "presence_penalty": 1.5,
    "max_tokens": 1024,
}

OLLAMA_BASE = "http://localhost:11434"
LLAMA_CPP_BASE = "http://localhost:8080/v1"

# Available Ollama model IDs.
# 4b is excluded: pure-CPU inference is too slow (~1-3 tok/s).
# Use XPUAGENTS_BACKEND=llamacpp with HuggingFace GGUFs for proper SYCL performance:
#   0.8B → ~9 tok/s,  2B → ~5 tok/s,  4B → ~2 tok/s on Iris Xe (all layers on GPU)
#   GGUFs: lmstudio-community/{0.8B,2B,4B}-Q4_K_M in models/hf/ (no patching needed)
OLLAMA_MODELS = {
    "2b": "qwen3.5:2b",
    "0.8b": "qwen3.5:0.8b",
}

# Default model size for the agent pipeline
DEFAULT_MODEL_SIZE = "2b"


class OllamaModel(OpenAIServerModel):
    """Ollama model that uses the native /api/chat endpoint with think=false.

    Subclasses OpenAIServerModel to reuse _prepare_completion_kwargs for
    message cleaning and tool schema generation, but overrides generate()
    to call Ollama's native API where the `think` parameter works.
    """

    def __init__(self, model_id: str, ollama_base: str = OLLAMA_BASE, **kwargs):
        self.ollama_base = ollama_base.rstrip("/")
        # Initialize parent with /v1 for any fallback, but we won't use it
        super().__init__(
            model_id=model_id,
            api_base=f"{self.ollama_base}/v1",
            api_key="not-needed",
            **kwargs,
        )

    def generate(
        self,
        messages: list[ChatMessage | dict],
        stop_sequences: list[str] | None = None,
        response_format: dict[str, str] | None = None,
        tools_to_call_from: list[Tool] | None = None,
        **kwargs,
    ) -> ChatMessage:
        # Use parent to clean messages and build tool schemas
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

        # Build native Ollama request
        # Flatten content arrays → Ollama /api/chat requires string content, not
        # the OpenAI multi-modal array format that smolagents now produces.
        def _flatten_content(msg: dict) -> dict:
            content = msg.get("content")
            if isinstance(content, list):
                parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        parts.append(part.get("text", ""))
                    elif isinstance(part, str):
                        parts.append(part)
                msg = {**msg, "content": "\n".join(parts)}
            return msg

        flat_messages = [_flatten_content(m) for m in completion_kwargs["messages"]]

        ollama_body = {
            "model": completion_kwargs.get("model", self.model_id),
            "messages": flat_messages,
            "stream": False,
            "think": False,
            "options": {
                "temperature": completion_kwargs.get("temperature", 0.7),
                "top_p": completion_kwargs.get("top_p", 0.8),
                "repeat_penalty": completion_kwargs.get("presence_penalty", 1.5),
                "num_predict": completion_kwargs.get("max_tokens", 512),
            },
        }
        if "tools" in completion_kwargs:
            ollama_body["tools"] = completion_kwargs["tools"]
        if "stop" in completion_kwargs:
            ollama_body["options"]["stop"] = completion_kwargs["stop"]

        resp = requests.post(
            f"{self.ollama_base}/api/chat",
            json=ollama_body,
            timeout=300,
        )
        resp.raise_for_status()
        data = resp.json()

        msg = data.get("message", {})
        content = msg.get("content", "") or None
        role = msg.get("role", "assistant")

        # Convert Ollama tool_calls to OpenAI format
        tool_calls = None
        raw_tool_calls = msg.get("tool_calls")
        if raw_tool_calls:
            tool_calls = []
            for tc in raw_tool_calls:
                fn = tc.get("function", {})
                args = fn.get("arguments", {})
                if isinstance(args, dict):
                    args = json.dumps(args)
                tool_calls.append({
                    "id": tc.get("id", "call_0"),
                    "type": "function",
                    "function": {
                        "name": fn.get("name", ""),
                        "arguments": args,
                    },
                })

        # Build a ChatMessage
        prompt_tokens = data.get("prompt_eval_count", 0) or 0
        completion_tokens = data.get("eval_count", 0) or 0

        return ChatMessage.from_dict(
            {"role": role, "content": content, "tool_calls": tool_calls},
            raw=data,
            token_usage=TokenUsage(
                input_tokens=prompt_tokens,
                output_tokens=completion_tokens,
            ),
        )


def get_model(
    model_size: str = DEFAULT_MODEL_SIZE,
    api_base: str | None = None,
    **kwargs,
) -> OllamaModel | OpenAIServerModel:
    """Create a model pointing at the local inference server.

    Uses Ollama by default (0.8b or 2b recommended on 16GB systems).
    Set XPUAGENTS_BACKEND=llamacpp to use llama.cpp SYCL with HuggingFace GGUFs.
    Start the server: scripts/start_server_nothink.bat (or start_server.bat for thinking).
    """
    backend = os.environ.get("XPUAGENTS_BACKEND", "ollama").lower()

    if backend == "llamacpp":
        base = api_base or LLAMA_CPP_BASE
        # Use the actual GGUF filename as returned by llama-server
        gguf_name = LLAMACPP_GGUF_NAMES.get(model_size, f"Qwen3.5-{model_size}-Q4_K_M.gguf")
        merged = {
            **TOOL_CALLING_PARAMS,
            **kwargs,
            # Disable thinking at chat template level (Qwen3.5 hard switch)
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        }
        return OpenAIServerModel(
            model_id=gguf_name,
            api_base=base,
            api_key="not-needed",
            **merged,
        )
    else:
        base = api_base or OLLAMA_BASE
        model_id = OLLAMA_MODELS.get(model_size, f"qwen3.5:{model_size}")
        merged = {**TOOL_CALLING_PARAMS, **kwargs}
        return OllamaModel(
            model_id=model_id,
            ollama_base=base,
            **merged,
        )

# llama.cpp GGUF filenames (from lmstudio-community HuggingFace repo)
# Server returns the GGUF filename as model_id — must match exactly.
LLAMACPP_GGUF_NAMES = {
    "4b": "Qwen3.5-4B-Q4_K_M.gguf",
    "2b": "Qwen3.5-2B-Q4_K_M.gguf",
    "0.8b": "Qwen3.5-0.8B-Q4_K_M.gguf",
}
