"""Core process-monitoring daemon.

Provides ``MonitorState`` (the shared data structure) and ``ProcessMonitor``
(the long-running poll loop).  The daemon collects system metrics each cycle
and delegates analysis to :mod:`log_analyzer`, :mod:`storage_monitor`, and
:mod:`event_detector`.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import IO

import psutil

from src.event_detector import Event, EventDetector, Severity
from src.log_analyzer import LogAnalyzer, LogSummary
from src.storage_monitor import StorageMonitor, StorageState

log = logging.getLogger(__name__)


# ── MonitorState ──────────────────────────────────────────────────────────────

@dataclass
class MonitorState:
    """Snapshot of the monitored process at a single poll cycle."""

    # Identity
    pid: int | None = None
    command: str = ""
    start_time: float = 0.0  # monotonic

    # Lifecycle
    process_exited: bool = False
    exit_code: int | None = None
    killed_by_signal: int | None = None
    elapsed_s: float = 0.0

    # Resource gauges
    cpu_pct: float = 0.0
    rss_bytes: int | None = None
    peak_rss_bytes: int = 0

    # Children & network
    child_pids: list[int] = field(default_factory=list)
    child_names: dict[int, str] = field(default_factory=dict)
    network_connections: list[tuple] = field(default_factory=list)

    # stdout/stderr deltas (launch mode)
    stdout_delta: str = ""
    stderr_delta: str = ""


# ── Background reader for non-blocking stdout/stderr capture ──────────────────

class _StreamReader:
    """Read a subprocess stream in a background thread, accumulating lines."""

    def __init__(self, stream: IO[str]):
        self._lines: list[str] = []
        self._read_pos = 0
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, args=(stream,), daemon=True)
        self._thread.start()

    def _run(self, stream: IO[str]) -> None:
        try:
            for line in stream:
                with self._lock:
                    self._lines.append(line)
        except ValueError:
            pass  # stream closed

    def get_delta(self) -> list[str]:
        """Return lines accumulated since the last call."""
        with self._lock:
            delta = self._lines[self._read_pos:]
            self._read_pos = len(self._lines)
        return delta

    def get_all(self) -> list[str]:
        with self._lock:
            return list(self._lines)


# ── ProcessMonitor ────────────────────────────────────────────────────────────

class ProcessMonitor:
    """Long-running process monitor.

    Two modes of operation:

    **Launch mode** — start a command and monitor it::

        pm = ProcessMonitor.launch(["python", "train.py"], ...)
        pm.run()

    **Attach mode** — monitor an already-running PID::

        pm = ProcessMonitor.attach(pid=1234, ...)
        pm.run()
    """

    def __init__(
        self,
        *,
        pid: int | None = None,
        proc: subprocess.Popen | None = None,
        command_str: str = "",
        interval_s: float = 10.0,
        log_paths: list[str] | None = None,
        watch_dirs: list[str] | None = None,
        watch_keywords: list[str] | None = None,
        storage_threshold_pct: float = 90.0,
        max_duration_s: float | None = None,
        expected_outputs: list[str] | None = None,
        allowed_child_names: list[str] | None = None,
        allow_any_child: bool = False,
        on_events: "callable | None" = None,
        on_poll: "callable | None" = None,
    ):
        # Process tracking
        self._proc = proc  # only set in launch mode
        self._pid = pid or (proc.pid if proc else None)
        self._command_str = command_str
        self._psutil_proc: psutil.Process | None = None
        self._start_time = time.monotonic()
        self._peak_rss = 0

        # Polling
        self._interval_s = interval_s
        self._running = False

        # Sub-monitors
        self._log_analyzer = LogAnalyzer(paths=log_paths, watch_keywords=watch_keywords)
        self._storage_monitor = StorageMonitor(paths=watch_dirs, threshold_pct=storage_threshold_pct)
        allowed = set(name.lower() for name in (allowed_child_names or []))
        if allow_any_child:
            allowed.add("*")
        self._event_detector = EventDetector(
            storage_threshold_pct=storage_threshold_pct,
            max_duration_s=max_duration_s,
            expected_outputs=expected_outputs,
            allowed_child_names=allowed,
        )

        # Stream readers (launch mode only)
        self._stdout_reader: _StreamReader | None = None
        self._stderr_reader: _StreamReader | None = None

        # Callback invoked with (list[Event], MonitorState, LogSummary, StorageState)
        self._on_events = on_events
        # Callback invoked every poll cycle: (MonitorState, LogSummary, StorageState|None, list[Event])
        self._on_poll = on_poll

        # Initialise psutil handle
        if self._pid:
            try:
                self._psutil_proc = psutil.Process(self._pid)
            except psutil.NoSuchProcess:
                log.warning("PID %d does not exist", self._pid)

    # ── Constructors ──────────────────────────────────────────────────────

    @classmethod
    def launch(cls, command: list[str], **kwargs) -> "ProcessMonitor":
        """Start *command* as a subprocess and monitor it."""
        proc = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,  # line-buffered
        )
        monitor = cls(proc=proc, command_str=" ".join(command), **kwargs)
        monitor._stdout_reader = _StreamReader(proc.stdout)
        monitor._stderr_reader = _StreamReader(proc.stderr)
        return monitor

    @classmethod
    def attach(cls, *, pid: int | None = None, name: str | None = None, **kwargs) -> "ProcessMonitor":
        """Attach to an existing process by *pid* or *name*."""
        if pid is None and name is not None:
            target = name.lower()
            self_pid = os.getpid()
            # Find first matching process
            for p in psutil.process_iter(["pid", "name", "cmdline"]):
                try:
                    info = p.info
                    cand_pid = info.get("pid")
                    if cand_pid == self_pid:
                        continue

                    pname = (info.get("name") or "").lower()
                    cmdline = " ".join(info.get("cmdline") or []).lower()

                    # Avoid attaching to this monitor CLI process when the
                    # user passes e.g. --name training_sim.py.
                    if "src.agent_core" in cmdline and " monitor" in cmdline:
                        continue

                    if target in pname or target in cmdline:
                        pid = info["pid"]
                        break
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            if pid is None:
                raise ValueError(f"No running process matching '{name}'")

        cmd_str = ""
        try:
            p = psutil.Process(pid)
            cmd_str = " ".join(p.cmdline())
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

        return cls(pid=pid, command_str=cmd_str, **kwargs)

    # ── Main loop ─────────────────────────────────────────────────────────

    def run(self) -> None:
        """Block and poll until the monitored process exits (or Ctrl-C)."""
        self._running = True
        log.info("Monitoring PID %s (%s) every %.1fs", self._pid, self._command_str, self._interval_s)

        try:
            while self._running:
                state = self._poll()
                log_summary = self._poll_logs(state)
                storage = self._storage_monitor.poll_worst()
                events = self._event_detector.detect(state, log_summary, storage)

                if self._on_poll:
                    self._on_poll(state, log_summary, storage, events)

                if events and self._on_events:
                    self._on_events(events, state, log_summary, storage)

                if state.process_exited:
                    log.info("Process exited (code=%s)", state.exit_code)
                    break

                time.sleep(self._interval_s)
        except KeyboardInterrupt:
            log.info("Monitor interrupted by user")
            # If we launched the target process, Ctrl+C should stop it too.
            if self._proc is not None and self._proc.poll() is None:
                log.info("Terminating launched process (pid=%s)", self._proc.pid)
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    log.warning("Process did not terminate in time; killing pid=%s", self._proc.pid)
                    self._proc.kill()
                    self._proc.wait(timeout=3)
        finally:
            self._running = False

    def stop(self) -> None:
        self._running = False

    # ── Polling ───────────────────────────────────────────────────────────

    def _poll(self) -> MonitorState:
        now = time.monotonic()
        state = MonitorState(
            pid=self._pid,
            command=self._command_str,
            start_time=self._start_time,
            elapsed_s=now - self._start_time,
        )

        # Check if subprocess exited (launch mode)
        if self._proc is not None:
            retcode = self._proc.poll()
            if retcode is not None:
                state.process_exited = True
                state.exit_code = retcode
                if retcode < 0:
                    state.killed_by_signal = -retcode
                # Drain any remaining stdout/stderr before returning.
                # The background reader threads may still be processing the
                # final lines, so join briefly to let them finish.
                if self._stdout_reader:
                    self._stdout_reader._thread.join(timeout=2.0)
                    state.stdout_delta = "".join(self._stdout_reader.get_delta())
                if self._stderr_reader:
                    self._stderr_reader._thread.join(timeout=2.0)
                    state.stderr_delta = "".join(self._stderr_reader.get_delta())
                return state

        # psutil-based probing
        if self._psutil_proc is None:
            state.process_exited = True
            return state

        try:
            if not self._psutil_proc.is_running() or self._psutil_proc.status() == psutil.STATUS_ZOMBIE:
                state.process_exited = True
                state.exit_code = self._psutil_proc.wait(timeout=0.1) if hasattr(self._psutil_proc, "wait") else None
                return state
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            state.process_exited = True
            return state
        except psutil.TimeoutExpired:
            state.process_exited = True
            return state

        # Gather live metrics
        try:
            state.cpu_pct = self._psutil_proc.cpu_percent(interval=0)
            mem_info = self._psutil_proc.memory_info()
            state.rss_bytes = mem_info.rss
            self._peak_rss = max(self._peak_rss, mem_info.rss)
            state.peak_rss_bytes = self._peak_rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

        # Children
        try:
            children = self._psutil_proc.children(recursive=True)
            state.child_pids = [c.pid for c in children]
            state.child_names = {}
            for c in children:
                try:
                    state.child_names[c.pid] = c.name()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    state.child_names[c.pid] = "<unknown>"
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

        # Network connections — API differs across psutil versions.
        try:
            # psutil >= 5.9.4 has per-process net_connections()
            if hasattr(self._psutil_proc, "net_connections"):
                conns = self._psutil_proc.net_connections(kind="inet")
            else:
                pid = self._psutil_proc.pid
                conns = [c for c in psutil.net_connections(kind="inet") if c.pid == pid]
            state.network_connections = [
                (c.fd, c.family, c.type, c.laddr, c.raddr, c.status)
                for c in conns
            ]
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

        # stdout/stderr deltas (launch mode)
        if self._stdout_reader:
            state.stdout_delta = "".join(self._stdout_reader.get_delta())
        if self._stderr_reader:
            state.stderr_delta = "".join(self._stderr_reader.get_delta())

        return state

    def _poll_logs(self, state: MonitorState) -> LogSummary:
        """Combine file-based log polling with stdout/stderr deltas."""
        file_summary = self._log_analyzer.poll()

        # Merge stdout/stderr from launch mode
        extra_lines: list[str] = []
        if state.stdout_delta:
            extra_lines.extend(state.stdout_delta.splitlines(keepends=True))
        if state.stderr_delta:
            extra_lines.extend(state.stderr_delta.splitlines(keepends=True))

        if extra_lines:
            stream_summary = self._log_analyzer.add_lines(extra_lines)
            return self._merge_summaries(file_summary, stream_summary)

        return file_summary

    @staticmethod
    def _merge_summaries(a: LogSummary, b: LogSummary) -> LogSummary:
        """Merge two LogSummary objects (file + stream)."""
        merged = LogSummary(
            total_lines=a.total_lines + b.total_lines,
            is_short=a.is_short and b.is_short,
            raw_lines=a.raw_lines + b.raw_lines,
            error_lines=a.error_lines + b.error_lines,
            error_count=a.error_count + b.error_count,
            warning_lines=a.warning_lines + b.warning_lines,
            warning_count=a.warning_count + b.warning_count,
            tracebacks=a.tracebacks + b.tracebacks,
            keyword_hits=a.keyword_hits + b.keyword_hits,
        )
        # Take the more informative test results
        if b.test_failures > 0 or b.test_passes > 0:
            merged.test_passes = b.test_passes
            merged.test_failures = b.test_failures
            merged.test_skipped = b.test_skipped
        else:
            merged.test_passes = a.test_passes
            merged.test_failures = a.test_failures
            merged.test_skipped = a.test_skipped

        # Merge metrics (b overrides a for same key)
        merged.metrics = {**a.metrics, **b.metrics}

        # Take latest progress
        merged.progress = b.progress if b.progress.has_progress else a.progress

        # Take latest exit code
        merged.exit_code = b.exit_code if b.exit_code is not None else a.exit_code

        return merged
