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
from src.prompts import TOOL_CALL_SYSTEM_PROMPT, MONITOR_SYSTEM_PROMPT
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


# ── Monitor agent builder ────────────────────────────────────────────────────

def build_monitor_agent(
    model_size: str | None = None,
    backend: str | None = None,
    ntfy_topic: str = "xpu-monitor",
    ntfy_server: str = "https://ntfy.sh",
    reports_dir: str = "reports",
    verbosity_level: int = 0,
) -> ToolCallingAgent:
    """Build an agent specialised for process monitoring.

    Tools: send_notification + write_report (+ web_search for optional lookups).
    """
    from src.tools.notification import NotificationTool
    from src.tools.report import ReportWriterTool

    model = get_model(model_size=model_size or "2b", backend=backend)

    tools = [
        NotificationTool(topic=ntfy_topic, server=ntfy_server),
        ReportWriterTool(reports_dir=reports_dir),
    ]

    loop_detector = LoopDetector(max_identical=2, max_no_action=2, max_per_tool=3)
    step_collector = StepCollector()

    agent = ToolCallingAgent(
        tools=tools,
        model=model,
        instructions=MONITOR_SYSTEM_PROMPT,
        max_steps=4,
        planning_interval=None,
        final_answer_checks=[check_answer_not_empty],
        step_callbacks=[loop_detector, step_collector],
        verbosity_level=verbosity_level,
    )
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
    subparsers = parser.add_subparsers(dest="command")

    # ── monitor subcommand ────────────────────────────────────────────────
    mon_parser = subparsers.add_parser("monitor", help="Monitor a process and send notifications")
    mon_group = mon_parser.add_mutually_exclusive_group(required=True)
    mon_group.add_argument("--launch", nargs=argparse.REMAINDER, help="Command to launch and monitor")
    mon_group.add_argument("--pid", type=int, help="PID of an existing process to attach to")
    mon_group.add_argument("--name", type=str, help="Process name to find and attach to")
    mon_parser.add_argument("--interval", type=float, default=10.0, help="Polling interval in seconds (default: 10)")
    mon_parser.add_argument("--log", action="append", default=[], help="Log file path to watch (repeatable)")
    mon_parser.add_argument("--watch-dir", action="append", default=[], help="Directory to monitor for disk usage (repeatable)")
    mon_parser.add_argument("--keyword", action="append", default=[], help="Watch keyword in logs (repeatable)")
    mon_parser.add_argument("--storage-threshold", type=float, default=90.0, help="Disk usage %% alert threshold (default: 90)")
    mon_parser.add_argument("--max-duration", type=float, default=None, help="Max expected duration in seconds")
    mon_parser.add_argument("--expected-output", action="append", default=[], help="Expected output file (repeatable)")
    mon_parser.add_argument("--ntfy-topic", default="xpu-monitor", help="ntfy.sh topic (default: xpu-monitor)")
    mon_parser.add_argument("--ntfy-server", default="https://ntfy.sh", help="ntfy server URL")
    mon_parser.add_argument("--reports-dir", default="reports", help="Report output directory (default: reports)")
    mon_parser.add_argument("--model-size", "-m", default=None, help="Model: 2b, lfm-1.2b, gemma4-e2b, gemini")
    mon_parser.add_argument("--backend", "-b", default=None, help="Backend: ollama, llamacpp, or gemini")

    # ── default (chat) subcommand — preserve existing behaviour ───────────
    parser.add_argument("task", nargs="?", help="Task to execute (omit for TUI)")
    parser.add_argument("--tui", "-t", action="store_true", help="Launch TUI (default when no task given)")
    parser.add_argument("--interactive", "-i", action="store_true", help="Simple REPL mode (no rich rendering)")
    parser.add_argument("--web", "-w", action="store_true", help="Launch Gradio web UI")
    parser.add_argument("--model-size", "-m", default=None, dest="model_size", help="Model: 0.8b, 2b, 4b, lfm-1.2b")
    parser.add_argument("--backend", "-b", default=None, dest="backend", help="Backend: ollama or llamacpp")
    parser.add_argument("--port", "-p", type=int, default=7860, help="Web UI port (default: 7860)")
    parser.add_argument("--profile", default="default", help="Specialization profile: default, sysadmin, developer, researcher")
    parser.add_argument("--no-web-search", action="store_true", help="Disable web search tool")
    parser.add_argument("--no-sandbox", action="store_true", help="Disable sandbox tools")
    args = parser.parse_args()

    # ── monitor mode ──────────────────────────────────────────────────────
    if args.command == "monitor":
        import logging
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

        from src.event_detector import Event, Severity
        from src.monitor import ProcessMonitor

        agent = build_monitor_agent(
            model_size=args.model_size,
            backend=args.backend,
            ntfy_topic=args.ntfy_topic,
            ntfy_server=args.ntfy_server,
            reports_dir=args.reports_dir,
        )

        def on_events(events: list[Event], state, log_summary, storage):
            """Callback: when WARNING+ events fire, invoke the LLM agent."""
            max_severity = max(e.severity for e in events)
            if max_severity < Severity.WARNING and not any(
                e.severity in (Severity.SUCCESS, Severity.PARTIAL) for e in events
            ):
                return  # INFO-only cycle, skip LLM

            # Build observation text for the agent
            obs_parts = [f"Process: {state.command} (PID {state.pid})"]
            obs_parts.append(f"Elapsed: {state.elapsed_s:.0f}s, CPU: {state.cpu_pct:.1f}%, RSS: {(state.rss_bytes or 0) / 1e6:.1f}MB")
            if state.process_exited:
                obs_parts.append(f"EXITED with code {state.exit_code}")
            obs_parts.append("")
            obs_parts.append("Events:")
            for e in events:
                obs_parts.append(f"  [{e.severity.name}] {e.event_type.value}: {e.message}")
            obs_parts.append("")
            obs_parts.append(log_summary.for_llm())
            if storage:
                obs_parts.append(f"\nStorage: {storage.path} — {storage.usage_pct:.1f}% used, {storage.free_bytes / 1e9:.1f}GB free")

            observation = "\n".join(obs_parts)
            try:
                agent.run(observation)
            except Exception as exc:
                logging.getLogger(__name__).error("Agent run failed: %s", exc)

        monitor_kwargs = dict(
            interval_s=args.interval,
            log_paths=args.log or None,
            watch_dirs=args.watch_dir or None,
            watch_keywords=args.keyword or None,
            storage_threshold_pct=args.storage_threshold,
            max_duration_s=args.max_duration,
            expected_outputs=args.expected_output or None,
            on_events=on_events,
        )

        if args.launch:
            pm = ProcessMonitor.launch(args.launch, **monitor_kwargs)
        elif args.pid:
            pm = ProcessMonitor.attach(pid=args.pid, **monitor_kwargs)
        else:
            pm = ProcessMonitor.attach(name=args.name, **monitor_kwargs)

        pm.run()
        return

    # ── original chat modes ───────────────────────────────────────────────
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
