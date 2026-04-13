"""XPU_Agents — Main agent orchestration.

Usage:
    python -m src.agent_core "What is the weather in Berlin?"
    python -m src.agent_core --interactive
    python -m src.agent_core --web          (launch Gradio web UI)
"""

import argparse
import sys

from smolagents import ToolCallingAgent

from src.models import get_model
from src.prompts import TOOL_CALL_SYSTEM_PROMPT
from src.guardrails import check_answer_not_empty, LoopDetector, StepCollector
from src.tools.web_search import WebSearchTool
from src.tools.shell_command import ShellCommandTool
from src.tools.file_read import FileReadTool
from src.tools.sandbox import SandboxWriteTool, SandboxDeleteTool, SandboxExecuteTool


def build_agent(
    model_size: str | None = None,
    backend: str | None = None,
    profile: str = "default",
    enable_web_search: bool = True,
    enable_sandbox: bool = True,
    verbosity_level: int = 0,
    extra_step_callbacks: list | None = None,
    logger=None,
) -> ToolCallingAgent:
    """Construct the primary tool-calling agent.

    Args:
        model_size: "0.8b", "2b", "4b", or "lfm-1.2b". Defaults to 2b.
        backend: "ollama" or "llamacpp". Defaults to XPUAGENTS_BACKEND env var.
        profile: Specialization profile ("default", "sysadmin", "developer", "researcher").
        enable_web_search: Include the web search tool (overridden by profile).
        enable_sandbox: Include sandbox file/script tools (overridden by profile).
        verbosity_level: smolagents console verbosity (0 = silent, 1 = steps, 2 = verbose).
        extra_step_callbacks: Additional step callbacks (e.g. TUIStepRenderer).
    """
    model_kwargs = {}
    if backend is not None:
        model_kwargs["backend"] = backend
    model = get_model(model_size=model_size or "2b", **model_kwargs)

    tools = []

    _VALID_PROFILES = {"default", "sysadmin", "developer", "researcher"}
    if profile not in _VALID_PROFILES:
        import warnings
        warnings.warn(
            f"Unknown profile '{profile}'. Valid options: {sorted(_VALID_PROFILES)}. "
            "Falling back to 'default'.",
            UserWarning,
            stacklevel=2,
        )
        profile = "default"

    # Configure tools based on profile.
    # Note: --no-web-search / --no-sandbox only apply to the "default" profile.
    if profile == "sysadmin":
        # Shell diagnostics + file inspection; no write access, no web
        tools.append(ShellCommandTool())
        tools.append(FileReadTool())
    elif profile == "developer":
        # Code writing/running + shell for build commands
        tools.append(ShellCommandTool())
        tools.append(FileReadTool())
        tools.extend([SandboxWriteTool(), SandboxDeleteTool(), SandboxExecuteTool()])
    elif profile == "researcher":
        # Web research + ability to save findings
        tools.append(WebSearchTool())
        tools.append(FileReadTool())
        tools.extend([SandboxWriteTool(), SandboxDeleteTool()])
    else:  # default
        if enable_web_search:
            tools.append(WebSearchTool())
        tools.append(ShellCommandTool())
        tools.append(FileReadTool())
        if enable_sandbox:
            tools.extend([SandboxWriteTool(), SandboxDeleteTool(), SandboxExecuteTool()])

    loop_detector = LoopDetector(max_identical=2, max_no_action=2, max_per_tool=2)
    step_collector = StepCollector()
    step_callbacks = [loop_detector, step_collector]
    if extra_step_callbacks:
        step_callbacks.extend(extra_step_callbacks)

    agent = ToolCallingAgent(
        tools=tools,
        model=model,
        instructions=TOOL_CALL_SYSTEM_PROMPT,
        max_steps=6,
        planning_interval=None,
        final_answer_checks=[check_answer_not_empty],
        step_callbacks=step_callbacks,
        verbosity_level=verbosity_level,
        logger=logger,
    )
    # Attach for UI access after run()
    agent._step_collector = step_collector
    return agent


# ── Dynamic difficulty classification ────────────────────────────────────────

_DIFFICULTY_CLASSIFY_PROMPT = """\
Classify the difficulty of the following task into exactly one category.

easy     — answerable from training knowledge or a single quick lookup.
           Examples: "What year did WWII end?", "Largest bird ever?",
                     "Define recursion", "What is the capital of France?"
moderate — requires 1–2 tool calls or comparing / summarising information.
           Examples: "Compare Python vs Java", "Today's news on topic X",
                     "What files are in folder Y?"
difficult — requires 3+ tool calls, file analysis, multi-step code generation,
            or writing results to disk.
           Examples: "Build a script that does X", "Debug and fix this error",
                     "Research and compare 5 products then write a report"

Respond with ONLY one word — easy, moderate, or difficult — and nothing else.

Task: {task}"""

# Maps difficulty label → max_steps for the agent run
DIFFICULTY_MAX_STEPS: dict[str, int] = {
    "easy": 2,
    "moderate": 4,
    "difficult": 6,
}


def classify_difficulty(model, task: str) -> str:
    """Pre-flight difficulty classification using the agent's own model.

    Returns 'easy', 'moderate', or 'difficult'. Never raises — returns 'easy'
    (the most conservative limit) on any failure so the run still proceeds.
    """
    from smolagents.models import ChatMessage, MessageRole

    prompt = _DIFFICULTY_CLASSIFY_PROMPT.format(task=task)
    messages = [ChatMessage(role=MessageRole.USER, content=prompt)]
    try:
        response = model.generate(messages)
        text = (response.content or "").strip().lower()
        for key in ("difficult", "moderate", "easy"):  # longest match first
            if key in text:
                return key
    except Exception:
        pass
    return "easy"


def run_once(agent: ToolCallingAgent, task: str) -> str:
    """Run a single task and return the result."""
    result = agent.run(task)
    return str(result)



def interactive(agent: ToolCallingAgent):
    """Simple REPL for interactive agent usage."""
    print("XPU_Agents interactive mode (type 'quit' to exit)")
    print("=" * 50)
    while True:
        try:
            task = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not task or task.lower() in ("quit", "exit", "q"):
            print("Bye.")
            break
        try:
            result = run_once(agent, task)
            print(f"\n{result}")
        except Exception as e:
            print(f"\nError: {e}")


def main():
    parser = argparse.ArgumentParser(description="XPU_Agents — Local multi-agent system")
    parser.add_argument("task", nargs="?", help="Task to execute (omit for TUI)")
    parser.add_argument("--tui", "-t", action="store_true", help="Launch TUI (default when no task given)")
    parser.add_argument("--interactive", "-i", action="store_true", help="Simple REPL mode (no rich rendering)")
    parser.add_argument("--web", "-w", action="store_true", help="Launch Gradio web UI")
    parser.add_argument("--model-size", "-m", default=None, help="Model: 0.8b, 2b, 4b, lfm-1.2b")
    parser.add_argument("--backend", "-b", default=None, help="Backend: ollama or llamacpp")
    parser.add_argument("--port", "-p", type=int, default=7860, help="Web UI port (default: 7860)")
    parser.add_argument("--profile", default="default", help="Specialization profile: default, sysadmin, developer, researcher")
    parser.add_argument("--no-web-search", action="store_true", help="Disable web search tool")
    parser.add_argument("--no-sandbox", action="store_true", help="Disable sandbox tools")
    args = parser.parse_args()

    web_search = not args.no_web_search
    sandbox = not args.no_sandbox
    model_size = args.model_size or "2b"
    backend = args.backend  # None = read from env
    profile = args.profile

    if args.web:
        from src.web_ui import create_ui
        import gradio as gr
        demo = create_ui(default_model=args.model_size, default_backend=args.backend)
        demo.launch(server_name="0.0.0.0", server_port=args.port, theme=gr.themes.Soft())
        return

    if args.tui or (not args.task and not args.interactive):
        from src.tui import run_tui
        import os
        if backend is None:
            # Default to llamacpp for iGPU SYCL acceleration; override with env var
            backend = os.environ.get("XPUAGENTS_BACKEND", "llamacpp").lower()
        run_tui(
            model_size=model_size,
            backend=backend,
            web_search=web_search,
            sandbox=sandbox,
            profile=profile,
        )
        return

    agent = build_agent(
        model_size=args.model_size,
        backend=args.backend,
        profile=profile,
        enable_web_search=web_search,
        enable_sandbox=sandbox,
    )

    if args.interactive:
        interactive(agent)
    else:
        result = run_once(agent, args.task)
        print(result)


if __name__ == "__main__":
    main()
