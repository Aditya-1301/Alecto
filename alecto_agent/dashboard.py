"""Alecto -- Live monitoring dashboard (Rich TUI).

Wraps a ``ProcessMonitor`` and renders a continuously-updating terminal
display showing process metrics, detected events, and agent activity.

The dashboard hooks into two callbacks:

* ``on_poll``  -- fires every poll cycle (metrics refresh)
* ``on_events`` -- wraps the existing callback to track agent status
"""

from __future__ import annotations

import datetime
import time
from dataclasses import dataclass, field

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from alecto_agent.event_detector import Event, Severity
from alecto_agent.monitor import MonitorState, ProcessMonitor


# ---------------------------------------------------------------------------
# Shared dashboard state -- written by callbacks, read by the renderer
# ---------------------------------------------------------------------------

@dataclass
class DashboardState:
    """Accumulated state updated each poll cycle."""

    # Identity
    command: str = ""
    pid: int | None = None
    backend: str = "llamacpp"
    model: str = "qwen"
    interval_s: float = 10.0

    # Latest snapshot
    state: MonitorState | None = None
    log_summary: object = None
    storage: object = None

    # Event history (capped)
    events: list[tuple[float, Event]] = field(default_factory=list)

    # Agent activity
    agent_status: str = "idle"    # idle | thinking | error
    agent_calls: int = 0
    reports_written: int = 0
    notifications_sent: int = 0
    fallback_calls: int = 0

    # Backend health
    backend_ok: bool = True
    restarts: int = 0

    # Process output (launch mode) Ã¢â‚¬â€ buffered, rendered in panel
    output_lines: list[str] = field(default_factory=list)
    output_line_count: int = 0

    # Caps
    MAX_EVENTS: int = 15
    MAX_OUTPUT: int = 200


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

class MonitorDashboard:
    """Rich Live terminal dashboard wrapping a :class:`ProcessMonitor`."""

    def __init__(
        self,
        monitor: ProcessMonitor,
        backend: str = "llamacpp",
        model: str = "qwen",
    ):
        self.monitor = monitor
        self.console = Console()
        self.ds = DashboardState(
            command=monitor._command_str,
            pid=monitor._pid,
            backend=backend,
            model=model,
            interval_s=monitor._interval_s,
        )
        self._live: Live | None = None

    # -- public API ---------------------------------------------------------

    def run(self) -> None:
        """Start the monitor with a live dashboard overlay."""
        self._install_callbacks()

        with Live(
            self._render(),
            console=self.console,
            refresh_per_second=2,
            # screen=False lets stdout/stderr lines printed above the live area
            # stay in the terminal scroll buffer Ã¢â‚¬â€ the user can scroll back freely.
            screen=False,
        ) as self._live:
            self.monitor.run()
            # Final update after the process exits / monitor stops
            self._live.update(self._render())

        # Static summary printed after Live exits
        self.console.print()
        self._print_summary()

    # -- callback wiring ----------------------------------------------------

    def _install_callbacks(self) -> None:
        orig_on_poll = getattr(self.monitor, "_on_poll", None)
        orig_on_events = getattr(self.monitor, "_on_events", None)

        def on_poll(state, log_summary, storage, events):
            self.ds.state = state
            self.ds.log_summary = log_summary
            self.ds.storage = storage
            # Buffer stdout/stderr into output_lines Ã¢â‚¬â€ rendered in the output
            # panel below the status panels.  Never call console.print() here:
            # doing so inside a Rich Live context triggers a stop/restart cycle
            # per line, causing the panels to be re-rendered and fragmented.
            for delta in (state.stdout_delta, state.stderr_delta):
                if delta:
                    for line in delta.splitlines():
                        self.ds.output_lines.append(line)
                        self.ds.output_line_count += 1
                    self.ds.output_lines = self.ds.output_lines[-self.ds.MAX_OUTPUT:]
            if self._live:
                self._live.update(self._render())
            if orig_on_poll:
                orig_on_poll(state, log_summary, storage, events)

        def on_events(events, state, log_summary, storage):
            ts = time.time()
            for e in events:
                self.ds.events.append((ts, e))
            self.ds.events = self.ds.events[-self.ds.MAX_EVENTS:]
            self.ds.agent_status = "thinking"
            if self._live:
                self._live.update(self._render())
            outcome = None
            if orig_on_events:
                try:
                    outcome = orig_on_events(events, state, log_summary, storage)
                except Exception:
                    self.ds.agent_status = "error"
                    raise
            if isinstance(outcome, dict):
                if outcome.get("agent_called", True):
                    self.ds.agent_calls += 1
                if outcome.get("report_written"):
                    self.ds.reports_written += 1
                if outcome.get("notification_attempted"):
                    self.ds.notifications_sent += 1
                if outcome.get("fallback_used"):
                    self.ds.fallback_calls += 1
                if "backend_ok" in outcome:
                    self.ds.backend_ok = bool(outcome["backend_ok"])
                if outcome.get("backend_restart_success"):
                    self.ds.restarts += 1
            else:
                self.ds.agent_calls += 1
            self.ds.agent_status = "idle"

        self.monitor._on_poll = on_poll
        self.monitor._on_events = on_events

    # -- rendering ----------------------------------------------------------

    def _render(self) -> Group:
        return Group(
            self._header_panel(),
            self._metrics_panel(),
            self._events_panel(),
            self._agent_panel(),
            self._output_panel(),
        )

    def _header_panel(self) -> Panel:
        st = self.ds.state
        if st is None:
            status = "[yellow]STARTING[/]"
        elif st.process_exited:
            code = st.exit_code
            status = f"[green]EXITED (0)[/]" if code == 0 else f"[red]EXITED ({code})[/]"
        else:
            status = "[green]RUNNING[/]"

        uptime = ""
        if st:
            m, s = divmod(int(st.elapsed_s), 60)
            h, m = divmod(m, 60)
            uptime = f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"

        be = self.ds.backend
        be_ok = "[green]ok[/]" if self.ds.backend_ok else "[red]down[/]"

        content = Text.from_markup(
            f"  Process:  [bold]{self.ds.command}[/] (PID {self.ds.pid})  {status}\n"
            f"  Backend:  {be} [{be_ok}]   "
            f"Model: {self.ds.model}   "
            f"Uptime: {uptime}   "
            f"Interval: {self.ds.interval_s:g}s"
        )
        return Panel(content, title="[bold blue]alecto monitor[/]", border_style="blue")

    def _metrics_panel(self) -> Panel:
        st = self.ds.state
        if st is None:
            return Panel("  Waiting for first poll...", title="Metrics", border_style="cyan")

        cpu = st.cpu_pct
        rss_mb = (st.rss_bytes or 0) / 1e6
        peak_mb = st.peak_rss_bytes / 1e6

        bar_len = 20
        filled = min(bar_len, int(cpu / 100 * bar_len))
        bar = "\u2588" * filled + "\u2591" * (bar_len - filled)
        cpu_color = "green" if cpu < 50 else "yellow" if cpu < 80 else "red"

        content = Text.from_markup(
            f"  CPU  [{cpu_color}]{cpu:5.1f}%  {bar}[/]   "
            f"RSS  {rss_mb:,.1f} MB  (peak {peak_mb:,.1f} MB)\n"
            f"  Children: {len(st.child_pids)}   "
            f"Connections: {len(st.network_connections)}"
        )
        if self.ds.storage:
            s = self.ds.storage
            content.append_text(Text.from_markup(
                f"   Disk: {s.usage_pct:.1f}% used, {s.free_bytes / 1e9:.1f} GB free"
            ))
        return Panel(content, title="Metrics", border_style="cyan")

    def _output_panel(self) -> Panel:
        if not self.ds.output_lines:
            return Panel(
                "  (no output captured Ã¢â‚¬â€ only available in --launch mode)",
                title=f"Process Output",
                border_style="dim",
            )
        # Show last 30 lines in the panel.  The full history (up to MAX_OUTPUT)
        # is printed to the terminal after the session ends (see _print_summary).
        lines = self.ds.output_lines[-30:]
        content = "\n".join(f"  {line}" for line in lines)
        total = self.ds.output_line_count
        title = f"Process Output  ({total} lines total, showing last {len(lines)})"
        return Panel(content, title=title, border_style="dim")

    def _events_panel(self) -> Panel:
        if not self.ds.events:
            return Panel("  No events detected yet.", title="Events", border_style="yellow")

        table = Table(show_header=True, header_style="bold", expand=True, padding=(0, 1))
        table.add_column("Time", width=10)
        table.add_column("Severity", width=10)
        table.add_column("Type", width=22)
        table.add_column("Message")

        _SEV_STYLE = {
            Severity.CRITICAL: "[red]CRIT[/]",
            Severity.WARNING:  "[yellow]WARN[/]",
            Severity.SUCCESS:  "[green]OK[/]",
            Severity.PARTIAL:  "[yellow]PART[/]",
            Severity.INFO:     "[dim]INFO[/]",
        }

        for ts, event in reversed(self.ds.events[-10:]):
            t = datetime.datetime.fromtimestamp(ts).strftime("%H:%M:%S")
            sev_str = _SEV_STYLE.get(event.severity, str(event.severity.name))
            table.add_row(t, sev_str, event.event_type.value, event.message[:80])

        return Panel(table, title="Events", border_style="yellow")

    def _agent_panel(self) -> Panel:
        status = self.ds.agent_status
        if status == "thinking":
            s = "[yellow]thinking...[/]"
        elif status == "error":
            s = "[red]error[/]"
        else:
            s = "[green]idle[/]"

        parts = [
            f"  Status: {s}   ",
            f"Calls: {self.ds.agent_calls}   ",
            f"Reports: {self.ds.reports_written}   ",
            f"Notifications: {self.ds.notifications_sent}",
        ]
        content = Text.from_markup("".join(parts))

        if self.ds.fallback_calls:
            content.append_text(Text.from_markup(
                f"\n  [dim]Fallback used {self.ds.fallback_calls}x (LLM unavailable)[/]"
            ))
        if self.ds.restarts:
            content.append_text(Text.from_markup(
                f"\n  [dim]Server restarted {self.ds.restarts}x[/]"
            ))
        return Panel(content, title="Agent", border_style="green")

    # -- post-run summary ---------------------------------------------------

    def _print_summary(self) -> None:
        st = self.ds.state
        if st is None:
            return
        code = st.exit_code if st.process_exited else None
        exit_str = f"exit code {code}" if code is not None else "still running"
        self.console.print(
            f"[bold]Monitor finished.[/]  "
            f"Process: {exit_str}  |  "
            f"Events: {len(self.ds.events)}  |  "
            f"Agent calls: {self.ds.agent_calls}  |  "
            f"Reports: {self.ds.reports_written}"
        )
        # Print all captured output so the user can scroll back through it.
        if self.ds.output_lines:
            self.console.print(f"\n[bold dim]Ã¢â€â‚¬Ã¢â€â‚¬ Process output ({self.ds.output_line_count} lines) Ã¢â€â‚¬Ã¢â€â‚¬[/]")
            for line in self.ds.output_lines:
                self.console.print(f"  {line}", highlight=False, markup=False)


