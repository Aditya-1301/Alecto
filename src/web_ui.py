"""XPU_Agents — Gradio Web UI for agent interaction.

Unlike the raw llama.cpp WebUI, this interface:
- Runs the full smolagents pipeline with real tool execution
- Web search is ON by default (DuckDuckGo, no API key)
- Sandbox tools let the agent create/delete/run scripts autonomously
- Model switching between 0.8b / 2b (instant with Ollama backend)
- Shows step-by-step agent reasoning with tool calls and observations

Launch:
    python -m src.web_ui
    python -m src.agent_core --web
"""

import json
import traceback

import gradio as gr

from src.agent_core import build_agent
from src.models import check_backend_health, OLLAMA_MODELS


def _format_metrics(model, backend: str, model_size: str) -> str:
    """Return a metrics footer string from OllamaModel accumulated call data."""
    if not hasattr(model, "get_run_metrics"):
        return ""
    m = model.get_run_metrics()
    if not m:
        return ""
    decode_str = f"{m['decode_tps']:.1f} tok/s" if m.get("decode_tps") else "—"
    prefill_str = f"{m['prefill_tps']:.1f} tok/s" if m.get("prefill_tps") else "—"
    model_label = OLLAMA_MODELS.get(model_size, model_size)
    calls = m["calls"]
    thinking = m.get("thinking", "off")
    return (
        "\n\n---\n"
        f"📊 **Metrics** &nbsp;·&nbsp; {calls} LLM call{'s' if calls != 1 else ''} "
        f"&nbsp;·&nbsp; Backend: `{backend}` &nbsp;·&nbsp; Model: `{model_label}`  \n"
        f"**Decode:** {decode_str} &nbsp;·&nbsp; "
        f"**Prefill:** {prefill_str} &nbsp;·&nbsp; "
        f"**Thinking:** {thinking}  \n"
        f"**Tokens out:** {m.get('completion_tokens', '?')} &nbsp;·&nbsp; "
        f"**Tokens in:** {m.get('prompt_tokens', '?')} &nbsp;·&nbsp; "
        f"**Wall time:** {m.get('total_duration_s', 0):.1f}s"
    )


def _format_tool_args(args) -> str:
    """Format tool call arguments for display."""
    if isinstance(args, dict):
        return ", ".join(f'{k}="{v}"' if isinstance(v, str) else f"{k}={v}" for k, v in args.items())
    if isinstance(args, str):
        try:
            d = json.loads(args)
            if isinstance(d, dict):
                return _format_tool_args(d)
        except (json.JSONDecodeError, TypeError):
            pass
        return args
    return str(args)


def _format_response(agent, result) -> str:
    """Format agent steps + final answer as markdown."""
    parts = []
    step_num = 0

    collector = getattr(agent, "_step_collector", None)
    steps = collector.steps if collector else []

    for step in steps:
        tool_calls = getattr(step, "tool_calls", None)
        if not tool_calls:
            continue

        for tc in tool_calls:
            step_num += 1
            name = getattr(tc, "name", getattr(tc, "tool_name", "?"))
            args = getattr(tc, "arguments", getattr(tc, "tool_arguments", {}))
            args_str = _format_tool_args(args)
            parts.append(f"🔧 **Step {step_num}:** `{name}({args_str})`")

        obs = getattr(step, "observations", None)
        if obs:
            obs_str = str(obs).strip()
            if len(obs_str) > 1200:
                obs_str = obs_str[:1200] + "\n... (truncated)"
            parts.append(f"```\n{obs_str}\n```")

    result_str = str(result)

    if parts:
        trace = "\n\n".join(parts)
        return f"{trace}\n\n---\n\n{result_str}"
    else:
        return result_str


def respond(message, history, model_size, backend, web_search, sandbox):
    """Handle a chat message by running the full agent pipeline."""
    if not message or not message.strip():
        return "Please enter a message."

    # Health check before building agent — gives a clear error vs a stack trace
    model_id = OLLAMA_MODELS.get(model_size, f"qwen3.5:{model_size}") if backend == "ollama" else None
    ok, health_msg = check_backend_health(backend, model_id)
    if not ok:
        return f"⚠️ **Backend not available**\n\n{health_msg}"

    try:
        agent = build_agent(
            model_size=model_size,
            backend=backend,
            enable_web_search=web_search,
            enable_sandbox=sandbox,
        )
        result = agent.run(message)
        response = _format_response(agent, result)
        response += _format_metrics(agent.model, backend, model_size)
        return response
    except Exception as e:
        tb = traceback.format_exc()
        return f"**Agent error:**\n```\n{tb}\n```"


def create_ui(default_model: str | None = None, default_backend: str | None = None):
    """Build and return the Gradio Blocks app."""

    model_value = default_model or "2b"
    backend_value = default_backend or "ollama"

    with gr.Blocks(
        title="XPU_Agents",
    ) as demo:
        gr.Markdown(
            "# XPU_Agents — Local AI Agent Interface\n"
            "Runs entirely on your Intel Iris Xe / Arc GPU. The agent uses **real tools** "
            "(web search, shell commands, file access, sandboxed script execution) instead of guessing.\n\n"
            "Unlike the raw llama.cpp WebUI, every request goes through the full agent pipeline."
        )

        with gr.Row():
            model_dropdown = gr.Dropdown(
                choices=["0.8b", "2b", "lfm-1.2b"],
                value=model_value,
                label="Model",
                info="Ollama: switching is instant. llamacpp: must match loaded server model.",
                scale=1,
            )
            backend_dropdown = gr.Dropdown(
                choices=["ollama", "llamacpp"],
                value=backend_value,
                label="Backend",
                info="ollama = easy. llamacpp = full SYCL GPU acceleration.",
                scale=1,
            )
            web_search_toggle = gr.Checkbox(
                value=True,
                label="Web Search",
                info="DuckDuckGo — no API key needed",
                scale=1,
            )
            sandbox_toggle = gr.Checkbox(
                value=True,
                label="Sandbox Tools",
                info="Agent can create, delete, and run scripts in sandbox/",
                scale=1,
            )

        gr.ChatInterface(
            fn=respond,
            additional_inputs=[
                model_dropdown,
                backend_dropdown,
                web_search_toggle,
                sandbox_toggle,
            ],
            examples=[
                ["Check available storage on this device and the partition sizes"],
                ["Search the web for the current price of Intel Arc B580 GPU"],
                ["Write a Python script that checks system memory usage and run it"],
                ["What processes are currently using the most CPU?"],
                ["List all network adapters and their status"],
            ],
            concurrency_limit=1,
        )

        gr.Markdown(
            "---\n"
            "**Tools available:** `web_search` · `run_shell` · `read_file` · "
            "`sandbox_write` · `sandbox_delete` · `sandbox_run_script`\n\n"
            "**Sandbox location:** `d:\\XPU_Agents\\sandbox\\` — agent can freely create/delete/run files here.\n\n"
            "**Model switching:** With Ollama, select a different model from the dropdown and it loads instantly. "
            "With llamacpp, the model must match what the server has loaded. Restart the server with a different "
            "model GGUF to switch."
        )

    return demo


if __name__ == "__main__":
    demo = create_ui()
    demo.launch(server_name="0.0.0.0", server_port=7860, theme=gr.themes.Soft())
