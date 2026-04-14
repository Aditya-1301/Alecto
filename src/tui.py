"""XPU_Agents — Terminal UI (TUI) for agent interaction.

A Claude Code / Gemini CLI style TUI that replaces the Gradio web UI.

Features:
  - Rich-rendered header, step output, and final answer panel
  - Per-generate() spinner so you can see when the model is thinking
  - Arrow-key input history via prompt_toolkit (falls back to plain input())
  - Multi-turn conversation (fresh agent per turn; clean state)
  - Ctrl+C interrupts the current run without exiting the session
  - In-session slash commands: /help /model /backend /status /clear /websearch /sandbox
  - @file references expand inline — prepend file content as context for the agent
  - Graceful error display instead of raw stack traces
  - Window-resize safe: Rich queries terminal size dynamically on every render

Launch:
    python -m src.agent_core --tui
    python -m src.agent_core --tui --backend ollama --model-size qwen

Slash commands (type inside the TUI):
    /help                   Show this command reference
    /model <size>           Switch model  (qwen | lfm | gemma)
    /backend <name>         Switch backend  (ollama | llamacpp)
    /status                 Show current backend / model / feature flags
    /websearch on|off       Toggle web-search tool
    /sandbox on|off         Toggle sandbox tools
    /clear                  Clear the screen
    exit | quit | /quit     Exit the TUI

File context (@-references):
    Prefix any file path with @ in your message to inject its contents:
        @report.txt What are the key findings in this document?
        @src/main.py @tests/test_main.py Explain why these tests fail.
    Supports absolute paths, relative paths (resolved from cwd), and glob patterns.
"""

import dataclasses
import glob
import json
import os
import sys
import threading
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from src.agent_core import build_agent, classify_difficulty, DIFFICULTY_MAX_STEPS
from src.models import check_backend_health, try_restart_llamacpp_server, OLLAMA_MODELS, LLAMACPP_GGUF_NAMES

# ─── Console ──────────────────────────────────────────────────────────────────
# No explicit `width`: Rich re-queries shutil.get_terminal_size() on every
# render call, so the output adapts automatically when the window is resized.
console = Console()

# ─── Session state ────────────────────────────────────────────────────────────

@dataclasses.dataclass
class TUIState:
    backend: str = "llamacpp"   # llama.cpp default → uses iGPU SYCL acceleration
    model_size: str = "2b"
    web_search: bool = False  # Off by default — 2B models confuse local vs web queries
    sandbox: bool = True
    profile: str = "default"
    debug: bool = False  # When True, show raw model output on every step


# ─── Spinner ──────────────────────────────────────────────────────────────────

_SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


def _spinner_thread(stop_event: threading.Event, label: str) -> None:
    """Background thread: writes a spinner to stderr until stop_event is set."""
    i = 0
    while not stop_event.is_set():
        frame = _SPINNER_FRAMES[i % len(_SPINNER_FRAMES)]
        sys.stderr.write(f"\r  {frame} {label}   ")
        sys.stderr.flush()
        stop_event.wait(0.1)
        i += 1
    sys.stderr.write("\r" + " " * (len(label) + 10) + "\r")
    sys.stderr.flush()


def _patch_model_spinner(model) -> None:
    """Monkey-patch model.generate() to show a spinner while it runs."""
    step_n = [0]
    original = model.generate

    def generate_with_spinner(*args, **kwargs):
        step_n[0] += 1
        stop = threading.Event()
        t = threading.Thread(
            target=_spinner_thread,
            args=(stop, f"Step {step_n[0]} — thinking…"),
            daemon=True,
        )
        t.start()
        try:
            return original(*args, **kwargs)
        finally:
            stop.set()
            t.join()

    model.generate = generate_with_spinner


# ─── Metrics ──────────────────────────────────────────────────────────────────

def _metrics_text(model, backend: str) -> Text | None:
    if not hasattr(model, "get_run_metrics"):
        return None
    m = model.get_run_metrics()
    if not m:
        return None

    t = Text()
    t.append("  📊 ", style="dim")
    t.append(str(m["calls"]), style="bold green")
    t.append(f" step{'s' if m['calls'] != 1 else ''}", style="dim")
    if m.get("decode_tps"):
        t.append("  ·  ", style="dim")
        t.append(f"{m['decode_tps']:.1f}", style="bold cyan")
        t.append(" tok/s decode", style="dim")
    if m.get("prefill_tps"):
        t.append("  ·  ", style="dim")
        t.append(f"{m['prefill_tps']:.0f}", style="cyan")
        t.append(" tok/s prefill", style="dim")
    t.append("  ·  ", style="dim")
    t.append(str(m.get("completion_tokens", "?")), style="bold yellow")
    t.append(" tokens out", style="dim")
    t.append("  ·  ", style="dim")
    t.append(f"{m.get('total_duration_s', 0):.1f}s", style="bold blue")
    t.append(" wall", style="dim")
    return t


# ─── Header / status ──────────────────────────────────────────────────────────

def _model_label(state: TUIState) -> str:
    if state.backend == "ollama":
        return OLLAMA_MODELS.get(state.model_size, f"qwen3.5:{state.model_size}")
    return LLAMACPP_GGUF_NAMES.get(state.model_size, f"Qwen3.5-{state.model_size}-Q4_K_M.gguf")


def _print_header(state: TUIState) -> None:
    features = []
    if state.web_search:
        features.append("[green]web search ✓[/green]")
    if state.sandbox:
        features.append("[green]sandbox ✓[/green]")
    features_str = "  ·  ".join(features) if features else "[dim]no extra tools[/dim]"

    subtitle = (
        f"[dim]{_model_label(state)}[/dim]  [dim]·[/dim]  [bold]{state.backend}[/bold]"
        f"  [dim]·[/dim]  {features_str}"
    )
    hint = (
        "[dim]/help for commands  ·  "
        "[bold]Ctrl+C[/bold] interrupts a run  ·  "
        "↑↓ for history  ·  "
        "@file to attach context[/dim]"
    )
    console.print()
    console.print(
        Panel(
            f"[bold blue]XPU Agents[/bold blue]\n{subtitle}\n{hint}",
            border_style="blue",
        )
    )
    console.print()


def _print_status(state: TUIState) -> None:
    t = Table.grid(padding=(0, 2))
    t.add_column(style="dim")
    t.add_column(style="bold")
    t.add_row("backend",    state.backend)
    t.add_row("model",      _model_label(state))
    t.add_row("model size", state.model_size)
    t.add_row("web search", "[green]on[/green]" if state.web_search else "[red]off[/red]")
    t.add_row("sandbox",    "[green]on[/green]" if state.sandbox    else "[red]off[/red]")
    console.print(Panel(t, title="[bold]Current settings[/bold]", border_style="dim"))


# ─── Help ─────────────────────────────────────────────────────────────────────

_HELP_TEXT = """\
## Slash commands

| Command | Description |
|---------|-------------|
| `/help` | Show this reference |
| `/model <size>` | Switch model: **qwen**, **lfm**, **gemma** |
| `/backend <name>` | Switch backend: **ollama**, **llamacpp** |
| `/status` | Show backend, model, and feature flags |
| `/websearch on\|off` | Toggle web-search tool |
| `/sandbox on\|off` | Toggle sandbox (file write / execute) tools |
| `/debug on\|off` | Show raw model output on every step (always on for parse errors) |
| `/clear` | Clear the screen |
| `exit` · `quit` · `/quit` | Exit the TUI |

## File context  (@-references)

Prefix any file path with **@** to inject its contents before your prompt.
Glob patterns are expanded automatically.

```
@report.pdf  Summarise the key findings.
@src/app.py @tests/  Why are the tests failing?
```

Supported: absolute paths, relative paths (from cwd), glob patterns.  
Large files are truncated at 32 KB per file to stay within context limits.
"""


def _print_help() -> None:
    console.print(Panel(Markdown(_HELP_TEXT), title="[bold blue]XPU Agents — help[/bold blue]", border_style="blue"))


# ─── @file expansion ──────────────────────────────────────────────────────────

_MAX_FILE_BYTES = 32 * 1024   # 32 KB per file


def _expand_file_refs(text: str) -> tuple[str, list[str]]:
    """Replace @<path> tokens with file contents prepended as a context block.

    Returns (expanded_task_string, list_of_resolved_paths).
    Paths are resolved relative to cwd. Glob patterns are supported.
    Files exceeding _MAX_FILE_BYTES are truncated with a note.
    Non-existent paths emit a warning and are left unexpanded.
    """
    import re
    # Match @token where token can be a path (no spaces unless quoted "@...")
    # Supports: @file.txt  @./src/app.py  @"path with spaces/file.md"  @glob/*.py
    ref_re = re.compile(r'@"([^"]+)"|@(\S+)')

    file_blocks: list[str] = []
    resolved_paths: list[str] = []
    missing: list[str] = []

    def expand_token(raw: str) -> None:
        """Expand a single token (may contain globs) into file_blocks."""
        candidates = glob.glob(raw, recursive=True)
        if not candidates:
            # No glob matches — treat as literal path
            candidates = [raw]
        for path_str in candidates:
            p = Path(path_str)
            if not p.is_absolute():
                p = Path.cwd() / p
            if not p.exists():
                missing.append(raw)
                return
            if p.is_dir():
                # Recursively expand all files in a directory
                for child in sorted(p.rglob("*")):
                    if child.is_file():
                        _read_into_block(child)
            else:
                _read_into_block(p)

    def _read_into_block(p: Path) -> None:
        try:
            raw_bytes = p.read_bytes()
            try:
                content = raw_bytes.decode("utf-8", errors="replace")
            except Exception:
                content = raw_bytes.decode("latin-1", errors="replace")
            truncated = False
            if len(raw_bytes) > _MAX_FILE_BYTES:
                content = content[:_MAX_FILE_BYTES]
                truncated = True
            note = " (truncated to 32 KB)" if truncated else ""
            file_blocks.append(
                f"### File: {p}{note}\n```\n{content}\n```"
            )
            resolved_paths.append(str(p))
        except OSError as e:
            missing.append(f"{p} ({e})")

    # Extract all @refs, remember their span to remove from text
    clean_parts: list[str] = []
    last = 0
    for m in ref_re.finditer(text):
        token = m.group(1) or m.group(2)   # quoted or unquoted
        expand_token(token)
        clean_parts.append(text[last:m.start()])
        last = m.end()
    clean_parts.append(text[last:])
    plain_text = "".join(clean_parts).strip()

    if missing:
        for mp in missing:
            console.print(f"[yellow]  ⚠  Could not read file: {mp}[/yellow]")

    if not file_blocks:
        return plain_text, resolved_paths

    context_header = "\n\n".join(file_blocks)
    task = (
        f"The following file(s) have been attached as context:\n\n"
        f"{context_header}\n\n"
        f"---\n\n"
        f"{plain_text}"
    )
    return task, resolved_paths


# ─── Slash command handling ────────────────────────────────────────────────────

_VALID_MODELS = ("qwen", "lfm", "gemma")
_VALID_BACKENDS = ("ollama", "llamacpp")


def _handle_command(raw: str, state: TUIState) -> bool:
    """Process a /command. Returns True if handled, False if not a command.

    Mutates `state` in place for setting changes.
    """
    if not raw.startswith("/"):
        return False

    parts = raw[1:].split()
    if not parts:
        return True
    cmd = parts[0].lower()
    args = parts[1:]

    if cmd in ("help", "h", "?"):
        _print_help()

    elif cmd == "status":
        _print_status(state)

    elif cmd == "clear":
        console.clear()
        _print_header(state)

    elif cmd in ("quit", "exit", "q"):
        raise SystemExit(0)

    elif cmd == "model":
        if not args:
            console.print(f"[yellow]Usage: /model <size>  — valid sizes: {', '.join(_VALID_MODELS)}[/yellow]")
        elif args[0].lower() not in _VALID_MODELS:
            console.print(f"[yellow]Unknown model size '{args[0]}'. Valid: {', '.join(_VALID_MODELS)}[/yellow]")
        else:
            state.model_size = args[0].lower()
            console.print(f"  [green]Model → {_model_label(state)}[/green]")
            if state.backend == "llamacpp":
                console.print(
                    "  [dim]Note: llamacpp runs one model at a time. "
                    "The server's loaded model is always used; this selection "
                    "changes sampling defaults only. Restart the server with a "
                    "different GGUF to actually switch models.[/dim]"
                )

    elif cmd == "backend":
        if not args:
            console.print(f"[yellow]Usage: /backend <name>  — valid: {', '.join(_VALID_BACKENDS)}[/yellow]")
        elif args[0].lower() not in _VALID_BACKENDS:
            console.print(f"[yellow]Unknown backend '{args[0]}'. Valid: {', '.join(_VALID_BACKENDS)}[/yellow]")
        else:
            state.backend = args[0].lower()
            console.print(f"  [green]Backend → {state.backend}  (model: {_model_label(state)})[/green]")

    elif cmd == "websearch":
        if not args:
            flag = not state.web_search
        else:
            flag = args[0].lower() in ("on", "1", "true", "yes", "enable")
        state.web_search = flag
        console.print(f"  [green]Web search → {'on' if flag else 'off'}[/green]")

    elif cmd == "sandbox":
        if not args:
            flag = not state.sandbox
        else:
            flag = args[0].lower() in ("on", "1", "true", "yes", "enable")
        state.sandbox = flag
        console.print(f"  [green]Sandbox → {'on' if flag else 'off'}[/green]")

    elif cmd == "debug":
        if not args:
            flag = not state.debug
        else:
            flag = args[0].lower() in ("on", "1", "true", "yes", "enable")
        state.debug = flag
        console.print(
            f"  [green]Debug → {'on' if flag else 'off'}[/green]"
            + ("  [dim](raw model output shown on every step)[/dim]" if flag else "")
        )

    else:
        console.print(f"[yellow]Unknown command '/{cmd}'. Type /help to see available commands.[/yellow]")

    return True


# ─── Silent smolagents logger ─────────────────────────────────────────────────

def _silent_logger():
    """Return an AgentLogger with all output suppressed (level=OFF)."""
    from smolagents.monitoring import AgentLogger, LogLevel
    return AgentLogger(level=LogLevel.OFF)


# ─── Step renderer (replaces smolagents' verbosity=1 output) ─────────────────

class TUIStepRenderer:
    """step_callback that renders agent steps in clean TUI style.

    Used together with verbosity_level=0 on the agent so we get full control
    over what appears on screen — no 'New run' box, no repeated question.
    """

    def __init__(self, debug: bool = False):
        self.debug = debug

    def __call__(self, step, **kwargs) -> None:
        step_num = getattr(step, "step_number", "?")
        tool_calls = getattr(step, "tool_calls", None) or []
        observations = getattr(step, "observations", None)
        error = getattr(step, "error", None)
        timing = getattr(step, "timing", None)
        token_usage = getattr(step, "token_usage", None)
        is_final = getattr(step, "is_final_answer", False)
        # For ToolCallingAgent, model_output is list[dict] (parsed tool calls) on
        # success, or a raw string on parse failure.  model_output_message.content
        # always has the raw text the model produced — use that for debug display.
        model_output_msg = getattr(step, "model_output_message", None)
        raw_text = None
        if model_output_msg is not None:
            raw_text = getattr(model_output_msg, "content", None)
            # When content is empty (e.g. Ollama tool calls), show the raw API response
            if not raw_text and model_output_msg is not None:
                raw_obj = getattr(model_output_msg, "raw", None)
                if raw_obj:
                    try:
                        raw_text = json.dumps(raw_obj, indent=2, default=str)
                    except Exception:
                        raw_text = str(raw_obj)
        # Fallback: model_output is a string when parsing failed
        if raw_text is None:
            mo = getattr(step, "model_output", None)
            if isinstance(mo, str):
                raw_text = mo

        if is_final:
            return  # Answer panel is shown by run_tui() itself

        # ── Step rule ──
        duration_s = None
        if timing and getattr(timing, "end_time", None) and getattr(timing, "start_time", None):
            duration_s = timing.end_time - timing.start_time

        step_label = f"Step {step_num}"
        if duration_s is not None:
            step_label += f"  [dim]{duration_s:.1f}s[/dim]"
        if token_usage:
            step_label += (
                f"  [dim]{token_usage.input_tokens} in"
                f" / {token_usage.output_tokens} out tokens[/dim]"
            )
        console.rule(f"[bold]{step_label}[/bold]", style="dim")

        # ── Tool call box ──
        for tc in tool_calls:
            name = tc.name or "?"
            args = tc.arguments or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    pass
            if isinstance(args, dict):
                args_repr = "\n".join(f"  [dim]{k}[/dim] = {v!r}" for k, v in args.items())
            else:
                args_repr = str(args)[:300]
            console.print(
                Panel(
                    f"[bold cyan]{name}[/bold cyan]\n{args_repr}",
                    title="[dim]Tool call[/dim]",
                    border_style="dim cyan",
                    expand=False,
                )
            )

        # ── Observations ──
        if error:
            root = error
            while getattr(root, '__cause__', None) is not None:
                root = root.__cause__
            # Always show raw output on parse errors so misbehaving responses can be debugged.
            is_parse_error = "parsing" in type(root).__name__.lower() or "parsing" in str(type(error).__name__).lower()
            if raw_text and (self.debug or is_parse_error):
                display = raw_text.strip()
                if len(display) > 2000:
                    display = display[:2000] + "…"
                console.print(
                    Panel(
                        display,
                        title="[dim yellow]Raw model output[/dim yellow]",
                        border_style="yellow",
                        expand=False,
                    )
                )
            console.print(Panel(
                f"[red]{type(root).__name__}: {root}[/red]",
                title="[dim red]Error[/dim red]",
                border_style="red",
                expand=False,
            ))
        elif observations is not None:
            # Show raw model output in debug mode (no error case)
            if self.debug and raw_text:
                display = raw_text.strip()
                if len(display) > 2000:
                    display = display[:2000] + "…"
                console.print(
                    Panel(
                        display,
                        title="[dim yellow]Raw model output[/dim yellow]",
                        border_style="yellow",
                        expand=False,
                    )
                )
            obs = str(observations)
            if len(obs) > 600:
                obs = obs[:600] + "…"
            console.print(f"  [dim]Observation:[/dim] {obs}")


# ─── Input ────────────────────────────────────────────────────────────────────

def _make_prompt_fn():
    """Return an input callable. Uses prompt_toolkit if installed, else input()."""
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.history import InMemoryHistory
        from prompt_toolkit.styles import Style

        # enable_win32_input ensures proper resize events on Windows
        extra = {}
        try:
            from prompt_toolkit.input import create_win32_input
            extra["input"] = create_win32_input()
        except Exception:
            pass

        session = PromptSession(
            history=InMemoryHistory(),
            style=Style.from_dict({"prompt": "bold ansicyan"}),
            **extra,
        )

        def get_input() -> str:
            return session.prompt("\n❯ ")

    except ImportError:
        def get_input() -> str:
            try:
                sys.stdout.write("\n❯ ")
                sys.stdout.flush()
                return sys.stdin.readline().rstrip("\n")
            except EOFError:
                return "exit"

    return get_input


# ─── Server auto-restart ──────────────────────────────────────────────────────

def _can_auto_restart() -> bool:
    """Return True if the env vars needed to restart llama-server are present.

    These are exported by xpu.bat (Windows) and xpu.sh (Linux).
    When the TUI is launched manually without those scripts, the vars are
    absent and we fall back to the normal 'start the server yourself' message.
    """
    if sys.platform == "win32":
        return bool(os.environ.get("LLAMA_BIN") and os.environ.get("MODEL"))
    return bool(os.environ.get("LLAMA_SERVER") and os.environ.get("MODEL"))


# ─── Main loop ────────────────────────────────────────────────────────────────

def run_tui(
    model_size: str = "2b",
    backend: str = "llamacpp",
    web_search: bool = False,
    sandbox: bool = True,
    profile: str = "default",
) -> None:
    """Run the interactive TUI loop."""
    state = TUIState(
        backend=backend,
        model_size=model_size,
        web_search=web_search,
        sandbox=sandbox,
        profile=profile,
    )
    _print_header(state)
    get_input = _make_prompt_fn()

    while True:
        # ── Read input ──
        try:
            raw = get_input().strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Bye.[/dim]")
            break

        if not raw:
            continue

        # ── Built-in exit keywords ──
        if raw.lower() in ("exit", "quit", "q", ":q"):
            console.print("[dim]Bye.[/dim]")
            break

        # ── Slash commands ──
        if raw.startswith("/"):
            try:
                _handle_command(raw, state)
            except SystemExit:
                console.print("[dim]Bye.[/dim]")
                break
            continue

        # ── @file expansion ──
        task, attached = _expand_file_refs(raw)
        if attached:
            console.print(
                f"  [dim]Attached {len(attached)} file(s): "
                + ", ".join(Path(p).name for p in attached[:5])
                + ("[dim]…[/dim]" if len(attached) > 5 else "")
                + "[/dim]"
            )

        if not task:
            continue

        # ── Health check ──
        model_id = OLLAMA_MODELS.get(state.model_size) if state.backend == "ollama" else None
        ok, health_msg = check_backend_health(state.backend, model_id)
        if not ok:
            if state.backend == "llamacpp" and _can_auto_restart():
                console.print(
                    "[yellow]  Server not responding — attempting automatic restart…[/yellow]"
                )
                from rich.status import Status
                with Status(
                    "[yellow]Waiting for server (JIT compilation may take 1–3 min on first start)…[/yellow]",
                    console=console,
                ):
                    restarted, restart_msg = try_restart_llamacpp_server()
                if restarted:
                    console.print("[green]  Server restarted successfully.[/green]")
                    ok = True
                else:
                    console.print(
                        Panel(
                            Markdown(
                                health_msg + f"\n\n_Auto-restart failed: {restart_msg}_"
                            ),
                            title="[red]Backend unavailable[/red]",
                            border_style="red",
                        )
                    )
                    continue
            else:
                console.print(
                    Panel(
                        Markdown(health_msg),
                        title="[red]Backend unavailable[/red]",
                        border_style="red",
                    )
                )
                continue

        # ── Run ──
        try:
            agent = build_agent(
                model_size=state.model_size,
                backend=state.backend,
                profile=state.profile,
                enable_web_search=state.web_search,
                enable_sandbox=state.sandbox,
                verbosity_level=0,
                extra_step_callbacks=[TUIStepRenderer(debug=state.debug)],
                logger=_silent_logger(),
            )
            # ── Dynamic step limit (pre-flight, before patching the model) ──
            # classify_difficulty is called on the raw model so the call is not
            # counted in the spinner step numbers or the post-run metrics.
            difficulty = classify_difficulty(agent.model, task)
            agent.max_steps = DIFFICULTY_MAX_STEPS[difficulty]
            console.print(
                f"  [dim]Difficulty: {difficulty} → max {agent.max_steps} step"
                f"{'s' if agent.max_steps != 1 else ''}[/dim]"
            )

            # Clear metrics accumulated by the classify call so the summary
            # shows only the actual agent-run steps.
            if hasattr(agent.model, "_call_metrics"):
                agent.model._call_metrics.clear()

            _patch_model_spinner(agent.model)

            try:
                result = agent.run(task)
            except KeyboardInterrupt:
                console.print("\n[yellow]Run interrupted.[/yellow]")
                continue

            # ── Answer panel ──
            console.print()
            console.print(
                Panel(
                    Markdown(str(result)),
                    title="[bold green]Answer[/bold green]",
                    border_style="green",
                )
            )

            # ── Metrics ──
            metrics = _metrics_text(agent.model, state.backend)
            if metrics:
                console.print(metrics)

        except Exception as exc:
            root = exc
            while getattr(root, '__cause__', None) is not None:
                root = root.__cause__

            # On forced-stop errors (tool overuse, loop detection) collect the
            # observations already gathered and try to synthesize a final answer.
            from smolagents.utils import AgentError
            from smolagents.models import ChatMessage, MessageRole
            forced_stop = isinstance(exc, AgentError) and (
                "Forcing stop" in str(exc) or "Loop detected" in str(exc)
            )
            synthesized = False
            if forced_stop and hasattr(agent, "_step_collector"):
                obs_parts = [
                    step.observations
                    for step in agent._step_collector.steps
                    if getattr(step, "observations", None)
                ]
                if obs_parts:
                    observations_text = "\n\n".join(obs_parts)
                    display_text = observations_text  # fallback if synthesis fails
                    synth_error = None
                    try:
                        synth_messages = [
                            ChatMessage(
                                role=MessageRole.USER,
                                content=(
                                    f"Task: {task}\n\n"
                                    f"Observations:\n{observations_text}\n\n"
                                    f"Answer the task using only the observations above. "
                                    f"Reply in plain text. Do not call any tools."
                                ),
                            )
                        ]
                        synth_response = agent.model.generate(synth_messages)
                        content = (synth_response.content or "").strip()
                        if content:
                            display_text = content
                    except Exception as synth_exc:
                        synth_error = synth_exc
                    console.print()
                    console.print(
                        Panel(
                            Markdown(display_text),
                            title="[bold green]Answer[/bold green]",
                            border_style="green",
                        )
                    )
                    if synth_error:
                        console.print(f"[dim yellow]  (synthesis failed: {synth_error})[/dim yellow]")
                    metrics = _metrics_text(agent.model, state.backend)
                    if metrics:
                        console.print(metrics)
                    synthesized = True

            if not synthesized:
                console.print(
                    Panel(
                        f"[red]{type(root).__name__}: {root}[/red]",
                        title="[red]Error[/red]",
                        border_style="red",
                    )
                )
