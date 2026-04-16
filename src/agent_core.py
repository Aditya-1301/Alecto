"""XPU_Agents — Main agent orchestration.

Usage:
    python -m src.agent_core "What is the weather in Berlin?"
    python -m src.agent_core --interactive
    python -m src.agent_core --web          (launch Gradio web UI)
    python -m src.agent_core monitor --launch python train.py
"""
from __future__ import annotations

import argparse
import sys

# Load .env early so GOOGLE_API_KEY and any other secrets are available
# before model/tool constructors read os.environ.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed; fall back to plain env vars

# NOTE: All smolagents / model / tool imports are deferred to inside functions.
# This allows `monitor` mode to start without smolagents in sys.path.


def _sanitize_process_name(command: str) -> str:
    """Derive a stable report directory name from a command string."""
    import re
    from pathlib import Path

    parts = command.split() if command else []
    if not parts:
        base = "unknown"
    else:
        first = Path(parts[0]).stem.lower()
        if first.startswith("python") and len(parts) > 1:
            candidate = parts[1]
            if candidate.startswith("-") and len(parts) > 2:
                candidate = parts[2]
            base = Path(candidate).stem
        else:
            base = Path(parts[0]).stem

    safe = re.sub(r"[^\w\-.]", "_", base)
    return safe[:80] or "process"


def _send_ntfy_fallback(
    *,
    server: str,
    topic: str,
    title: str,
    message: str,
    priority: int,
    tags: str,
) -> tuple[str, int | None]:
    """Send a direct ntfy notification when LLM tool-calling is unavailable.

    Returns (result_message, http_status_code_or_None).
    """
    import requests

    headers = {
        "Title": title[:256],
        "Priority": str(max(1, min(5, int(priority)))),
    }
    if tags:
        headers["Tags"] = tags

    url = f"{server.rstrip('/')}/{topic}"
    try:
        resp = requests.post(
            url,
            data=message[:4096].encode("utf-8"),
            headers=headers,
            timeout=10,
        )
        resp.raise_for_status()
        return f"Fallback notification sent: {title}", resp.status_code
    except requests.RequestException as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        return f"Fallback notification failed: {exc}", status


def _write_report_fallback(
    *,
    reports_dir: str,
    process_name: str,
    status: str,
    title: str,
    body: str,
) -> str:
    """Write a deterministic markdown report when LLM tool-calling is unavailable."""
    from datetime import datetime, timezone
    from pathlib import Path

    now = datetime.now(timezone.utc)
    ts = now.strftime("%Y%m%d_%H%M%S")
    safe_name = _sanitize_process_name(process_name)
    status_upper = status.strip().upper()
    if status_upper not in ("SUCCESS", "PARTIAL", "WARNING", "CRITICAL", "INFO"):
        status_upper = "INFO"

    proc_dir = Path(reports_dir) / safe_name
    proc_dir.mkdir(parents=True, exist_ok=True)

    filepath = proc_dir / f"{safe_name}_{ts}_{status_upper}.md"
    content = (
        f"# {title}\n\n"
        "| Field | Value |\n"
        "|-------|-------|\n"
        f"| Process | `{process_name}` |\n"
        f"| Status | **{status_upper}** |\n"
        f"| Timestamp | {now.isoformat()} |\n\n"
        f"{body}\n"
    )
    filepath.write_text(content, encoding="utf-8")
    return f"Fallback report written: {filepath}"


def build_agent(
    model_size: str | None = None,
    backend: str | None = None,
    profile: str = "default",
    enable_web_search: bool = True,
    enable_sandbox: bool = True,
    verbosity_level: int = 0,
    extra_step_callbacks: list | None = None,
    logger=None,
):
    """Construct the primary tool-calling agent."""
    from smolagents import ToolCallingAgent
    from src.models import get_model
    from src.prompts import TOOL_CALL_SYSTEM_PROMPT
    from src.guardrails import check_answer_not_empty, LoopDetector, StepCollector
    from src.tools.web_search import WebSearchTool
    from src.tools.shell_command import ShellCommandTool
    from src.tools.file_read import FileReadTool
    from src.tools.sandbox import SandboxWriteTool, SandboxDeleteTool, SandboxExecuteTool

    model_kwargs = {}
    if backend is not None:
        model_kwargs["backend"] = backend
    model = get_model(model_size=model_size or "qwen", **model_kwargs)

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

    if profile == "sysadmin":
        tools.append(ShellCommandTool())
        tools.append(FileReadTool())
    elif profile == "developer":
        tools.append(ShellCommandTool())
        tools.append(FileReadTool())
        tools.extend([SandboxWriteTool(), SandboxDeleteTool(), SandboxExecuteTool()])
    elif profile == "researcher":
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
):
    """Build an agent specialised for process monitoring.

    Returns None if smolagents is not installed (monitor runs without LLM).
    """
    try:
        from smolagents import ToolCallingAgent
        from src.models import get_model
        from src.prompts import MONITOR_SYSTEM_PROMPT
        from src.guardrails import check_answer_not_empty, LoopDetector, StepCollector
        from src.tools.notification import NotificationTool
        from src.tools.report import ReportWriterTool
    except ImportError as exc:
        import logging
        logging.getLogger(__name__).warning(
            "smolagents not available (%s) — monitor will run without LLM agent.", exc
        )
        return None

    model = get_model(model_size=model_size or "qwen", backend=backend)

    tools = [
        NotificationTool(topic=ntfy_topic, server=ntfy_server),
        ReportWriterTool(reports_dir=reports_dir),
    ]

    # Keep monitor decisions short and fail fast on repetitive/invalid tool loops.
    loop_detector = LoopDetector(max_identical=1, max_no_action=1, max_per_tool=2)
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


def run_once(agent, task: str) -> str:
    """Run a single task and return the result."""
    result = agent.run(task)
    return str(result)


def interactive(agent):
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
    mon_parser.add_argument(
        "--allow-child-name",
        action="append",
        default=[],
        help="Allowed child process name (repeatable, case-insensitive). Use '*' to allow any child.",
    )
    mon_parser.add_argument(
        "--allow-any-child",
        action="store_true",
        help="Allow any spawned child process (disable SUBPROCESS_SPAWNED warnings).",
    )
    mon_parser.add_argument("--ntfy-topic", default="xpu-monitor", help="ntfy.sh topic (default: xpu-monitor)")
    mon_parser.add_argument("--ntfy-server", default="https://ntfy.sh", help="ntfy server URL")
    mon_parser.add_argument("--reports-dir", default="reports", help="Report output directory (default: reports)")
    mon_parser.add_argument("--model", "-m", default=None, dest="model", help="Model: qwen, lfm, gemma, gemini")
    mon_parser.add_argument("--backend", "-b", default=None, help="Backend: ollama, llamacpp, or gemini")

    # ── default (chat) subcommand — preserve existing behaviour ───────────
    parser.add_argument("task", nargs="?", help="Task to execute (omit for TUI)")
    parser.add_argument("--tui", "-t", action="store_true", help="Launch TUI (default when no task given)")
    parser.add_argument("--interactive", "-i", action="store_true", help="Simple REPL mode (no rich rendering)")
    parser.add_argument("--web", "-w", action="store_true", help="Launch Gradio web UI")
    parser.add_argument("--model", "-m", default=None, dest="model", help="Model: qwen, lfm, gemma, gemini")
    parser.add_argument("--backend", "-b", default=None, dest="backend", help="Backend: ollama or llamacpp")
    parser.add_argument("--port", "-p", type=int, default=7860, help="Web UI port (default: 7860)")
    parser.add_argument("--profile", default="default", help="Specialization profile: default, sysadmin, developer, researcher")
    parser.add_argument("--no-web-search", action="store_true", help="Disable web search tool")
    parser.add_argument("--no-sandbox", action="store_true", help="Disable sandbox tools")
    args = parser.parse_args()

    # ── monitor mode ──────────────────────────────────────────────────────
    if args.command == "monitor":
        import logging
        import os
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

        from src.event_detector import Event, Severity
        from src.monitor import ProcessMonitor
        from src.audit import AuditWriter, EventCoalescer

        agent = build_monitor_agent(
            model_size=args.model,
            backend=args.backend,
            ntfy_topic=args.ntfy_topic,
            ntfy_server=args.ntfy_server,
            reports_dir=args.reports_dir,
        )
        if agent is None:
            import logging as _log
            _log.getLogger(__name__).warning(
                "Running in standalone mode (no LLM). Events will be logged but not analysed."
            )

        resolved_backend = (args.backend or os.environ.get("XPUAGENTS_BACKEND", "llamacpp")).lower()
        backend_health_state = {"down_logged": False}
        audit_writer = AuditWriter()
        event_coalescer = EventCoalescer(window_s=30.0)

        def _extract_tool_results(agent_obj):
            """Pull tool calls and outputs from the agent's StepCollector after a run."""
            tool_calls = []
            tool_outputs = []
            report_path = None
            ntfy_status = None
            ntfy_response = None

            collector = getattr(agent_obj, "_step_collector", None)
            if collector is None:
                return tool_calls, tool_outputs, report_path, ntfy_status, ntfy_response

            for step in collector.steps:
                for tc in (getattr(step, "tool_calls", None) or []):
                    name = getattr(tc, "name", getattr(tc, "tool_name", str(tc)))
                    args_val = getattr(tc, "arguments", getattr(tc, "tool_arguments", ""))
                    tool_calls.append({"name": name, "arguments": args_val})
                obs = getattr(step, "observations", None)
                if obs is not None:
                    tool_outputs.append({"observation": obs})
                    # Extract report path from tool output
                    if isinstance(obs, str):
                        if "Report written:" in obs:
                            report_path = obs.split("Report written:", 1)[-1].strip()
                        if "Fallback report written:" in obs:
                            report_path = obs.split("Fallback report written:", 1)[-1].strip()

            # Extract ntfy metadata from notification tool
            for tool in agent_obj.tools.values():
                if getattr(tool, "name", "") == "send_notification":
                    ntfy_status = getattr(tool, "_last_http_status", None)
                    ntfy_response = getattr(tool, "_last_response_body", None)
                    break

            return tool_calls, tool_outputs, report_path, ntfy_status, ntfy_response

        def on_events(events, state, log_summary, storage):
            """Callback: when notable events fire, log + coalesce + audit + LLM/fallback."""
            import logging as _log
            _logger = _log.getLogger(__name__)
            for e in events:
                _logger.info("[%s] %s — %s", e.severity.name, e.event_type.value, e.message)
            max_severity = max(e.severity for e in events)
            has_completion = any(
                e.severity in (Severity.SUCCESS, Severity.PARTIAL) for e in events
            )
            if max_severity < Severity.WARNING and not has_completion:
                return  # INFO-only cycle, skip LLM

            # ── Event coalescing ──────────────────────────────────────────
            filtered_events, was_coalesced = event_coalescer.filter(events)
            if not filtered_events:
                _logger.debug("All events coalesced (debounced) — skipping cycle.")
                return

            # ── Begin audit record ────────────────────────────────────────
            audit_rec = audit_writer.begin_cycle(filtered_events, state, log_summary, storage)
            audit_rec.coalesced = was_coalesced

            # Build observation text for the agent
            obs_parts = [f"Process: {state.command} (PID {state.pid})"]
            obs_parts.append(f"Elapsed: {state.elapsed_s:.0f}s, CPU: {state.cpu_pct:.1f}%, RSS: {(state.rss_bytes or 0) / 1e6:.1f}MB")
            if state.process_exited:
                obs_parts.append(f"EXITED with code {state.exit_code}")
            obs_parts.append("")
            obs_parts.append("Events:")
            for e in filtered_events:
                obs_parts.append(f"  [{e.severity.name}] {e.event_type.value}: {e.message}")
            obs_parts.append("")
            obs_parts.append(log_summary.for_llm())
            if storage:
                obs_parts.append(f"\nStorage: {storage.path} — {storage.usage_pct:.1f}% used, {storage.free_bytes / 1e9:.1f}GB free")

            observation = "\n".join(obs_parts)
            audit_rec.observation_sent = observation

            if agent is not None:
                from src.models import check_backend_health, try_restart_llamacpp_server

                backend_ok, backend_msg = check_backend_health(resolved_backend)
                audit_rec.backend_ok = backend_ok

                # Attempt to restart llama.cpp if it died
                if not backend_ok and resolved_backend == "llamacpp":
                    _logger.warning(
                        "LLM backend down (%s) — attempting restart...", backend_msg
                    )
                    audit_rec.backend_restart_attempted = True
                    restart_ok, restart_msg = try_restart_llamacpp_server()
                    audit_rec.backend_restart_success = restart_ok
                    if restart_ok:
                        _logger.info("Server restarted: %s", restart_msg)
                        backend_ok = True
                        audit_rec.backend_ok = True
                    else:
                        _logger.warning("Restart failed: %s", restart_msg)

                if not backend_ok:
                    if not backend_health_state["down_logged"]:
                        _logger.warning(
                            "LLM backend unavailable (%s) - using deterministic fallback outputs.",
                            backend_msg,
                        )
                        backend_health_state["down_logged"] = True
                else:
                    backend_health_state["down_logged"] = False

                if backend_ok:
                    try:
                        # Clear previous step data so we capture only this run
                        collector = getattr(agent, "_step_collector", None)
                        if collector:
                            collector.steps.clear()

                        audit_rec.llm_called = True
                        agent.run(observation)

                        # Extract tool results for audit
                        tc, to, rp, ns, nr = _extract_tool_results(agent)
                        audit_rec.llm_tool_calls = tc
                        audit_rec.llm_tool_outputs = to
                        audit_rec.report_path = rp
                        audit_rec.ntfy_http_status = ns
                        audit_rec.ntfy_response = nr

                        audit_writer.commit(audit_rec)
                        return
                    except Exception as exc:
                        logging.getLogger(__name__).error("Agent run failed: %s", exc)
                        audit_rec.llm_error = str(exc)
                else:
                    _logger.info("Skipping LLM analysis because backend is unavailable.")

            # Deterministic fallback when LLM path is unavailable.
            audit_rec.used_fallback = True
            primary = filtered_events[0]
            title = f"{max_severity.name}: {primary.event_type.value}"
            msg_parts = [
                f"{state.command or 'process'} (PID {state.pid})",
                primary.message,
                f"elapsed={state.elapsed_s:.0f}s",
            ]
            if state.process_exited:
                msg_parts.append(f"exit={state.exit_code}")
            message = " | ".join(msg_parts)

            event_lines = [
                f"- [{e.severity.name}] {e.event_type.value}: {e.message}"
                for e in filtered_events
            ]
            body_parts = [
                "## Snapshot",
                f"- PID: {state.pid}",
                f"- Command: `{state.command}`",
                f"- Elapsed: {state.elapsed_s:.0f}s",
                f"- CPU: {state.cpu_pct:.1f}%",
                f"- RSS: {(state.rss_bytes or 0) / 1e6:.1f}MB",
                f"- Exit code: {state.exit_code if state.process_exited else 'running'}",
                "",
                "## Events",
                *event_lines,
            ]
            if storage:
                body_parts.extend(
                    [
                        "",
                        "## Storage",
                        f"- Path: {storage.path}",
                        f"- Used: {storage.usage_pct:.1f}%",
                        f"- Free: {storage.free_bytes / 1e9:.1f}GB",
                    ]
                )

            report_res = _write_report_fallback(
                reports_dir=args.reports_dir,
                process_name=state.command or "process",
                status=max_severity.name,
                title="Monitor event summary",
                body="\n".join(body_parts),
            )
            _logger.info(report_res)
            # Extract report path from fallback result
            if "written:" in report_res:
                audit_rec.report_path = report_res.split("written:", 1)[-1].strip()
            audit_rec.report_status = max_severity.name

            notif_res, ntfy_status = _send_ntfy_fallback(
                server=args.ntfy_server,
                topic=args.ntfy_topic,
                title=title,
                message=message,
                priority=max_severity.ntfy_priority,
                tags=max_severity.emoji_tag,
            )
            _logger.info(notif_res)
            audit_rec.ntfy_http_status = ntfy_status
            audit_rec.ntfy_response = notif_res

            audit_writer.commit(audit_rec)

        monitor_kwargs = dict(
            interval_s=args.interval,
            log_paths=args.log or None,
            watch_dirs=args.watch_dir or None,
            watch_keywords=args.keyword or None,
            storage_threshold_pct=args.storage_threshold,
            max_duration_s=args.max_duration,
            expected_outputs=args.expected_output or None,
            allowed_child_names=args.allow_child_name or None,
            allow_any_child=args.allow_any_child,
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
    model_size = args.model or "qwen"
    backend = args.backend  # None = read from env
    profile = args.profile

    if args.web:
        from src.web_ui import create_ui
        import gradio as gr
        demo = create_ui(default_model=args.model, default_backend=args.backend)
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
        model_size=args.model,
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
