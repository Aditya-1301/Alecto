"""Deterministic event detection for process monitoring.

Pre-filters system state into typed events with severity levels *before*
invoking the LLM.  Only events at or above the configured notify-level
trigger LLM analysis and push notifications.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from alecto_agent.monitor import MonitorState
    from alecto_agent.log_analyzer import LogSummary
    from alecto_agent.storage_monitor import StorageState


# â”€â”€ Severity & Event Types â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class Severity(enum.IntEnum):
    """Notification severity â€” higher value = more urgent."""
    INFO = 0       # Routine (logged, no notification)
    SUCCESS = 1    # Clean completion
    PARTIAL = 2    # Completed with issues
    WARNING = 3    # Mid-run concern
    CRITICAL = 4   # Crash / urgent

    @property
    def ntfy_priority(self) -> int:
        """Map to ntfy.sh priority (1-5)."""
        return {
            Severity.INFO: 1,
            Severity.SUCCESS: 2,
            Severity.PARTIAL: 3,
            Severity.WARNING: 3,
            Severity.CRITICAL: 5,
        }[self]

    @property
    def emoji_tag(self) -> str:
        return {
            Severity.INFO: "information_source",
            Severity.SUCCESS: "white_check_mark",
            Severity.PARTIAL: "warning",
            Severity.WARNING: "warning",
            Severity.CRITICAL: "rotating_light",
        }[self]


class EventType(str, enum.Enum):
    PROCESS_EXITED = "PROCESS_EXITED"
    PROCESS_CRASHED = "PROCESS_CRASHED"
    SUBPROCESS_SPAWNED = "SUBPROCESS_SPAWNED"
    NETWORK_ACCESS = "NETWORK_ACCESS"
    STORAGE_THRESHOLD = "STORAGE_THRESHOLD"
    STORAGE_RATE_SPIKE = "STORAGE_RATE_SPIKE"
    LOG_ERROR = "LOG_ERROR"
    LOG_ANOMALY = "LOG_ANOMALY"
    TEST_FAILURE = "TEST_FAILURE"
    MEMORY_LEAK = "MEMORY_LEAK"
    MISSING_OUTPUT = "MISSING_OUTPUT"
    TIMEOUT = "TIMEOUT"


@dataclass
class Event:
    """A single detected event with its severity and context."""
    event_type: EventType
    severity: Severity
    message: str
    details: dict = field(default_factory=dict)


# â”€â”€ Detector â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

# Number of consecutive polls showing monotonic RSS growth to flag a leak.
_MEMORY_LEAK_POLLS = 5


class EventDetector:
    """Stateful detector that compares successive MonitorState snapshots.

    Call ``detect()`` each poll cycle.  Returns a list of Events (possibly
    empty) for the current cycle.  The monitor daemon decides which events
    exceed the notify-level and therefore warrant an LLM call.
    """

    def __init__(
        self,
        *,
        storage_threshold_pct: float = 90.0,
        max_duration_s: float | None = None,
        expected_outputs: list[str] | None = None,
        allowed_child_names: set[str] | None = None,
    ):
        self.storage_threshold_pct = storage_threshold_pct
        self.max_duration_s = max_duration_s
        self.expected_outputs = expected_outputs or []
        self.allowed_child_names = {name.lower() for name in (allowed_child_names or set())}

        # Internal state across polls
        self._rss_history: list[float] = []
        self._prev_children: set[int] = set()
        self._prev_connections: set[tuple] = set()
        self._storage_rate_history: list[float] = []
        self._seen_log_errors = 0
        self._seen_test_failures = 0

    # â”€â”€ Public API â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def detect(
        self,
        state: "MonitorState",
        log_summary: "LogSummary | None" = None,
        storage: "StorageState | None" = None,
    ) -> list[Event]:
        """Return all events detected for the current poll cycle."""
        events: list[Event] = []

        # Update log-derived state first so process-exit classification can
        # account for failures/errors observed in earlier polls.
        if log_summary is not None:
            self._check_log_errors(log_summary, events)
            self._check_test_failures(log_summary, events)

        self._check_process_exit(state, log_summary, events)
        self._check_timeout(state, events)
        self._check_children(state, events)
        self._check_network(state, events)
        self._check_memory_leak(state, events)

        if storage is not None:
            self._check_storage(storage, events)

        return events

    # â”€â”€ Private checks â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def _check_process_exit(
        self,
        state: "MonitorState",
        log_summary: "LogSummary | None",
        events: list[Event],
    ) -> None:
        if not state.process_exited:
            return

        exit_code = state.exit_code
        current_test_failures = getattr(log_summary, "test_failures", 0) if log_summary is not None else 0
        current_log_errors = getattr(log_summary, "error_count", 0) if log_summary is not None else 0
        has_test_failures = (current_test_failures > 0) or (self._seen_test_failures > 0)
        has_log_errors = (current_log_errors > 0) or (self._seen_log_errors > 0)
        missing = self._find_missing_outputs(state)

        # Crashed (signal / negative exit / OOM markers)
        if state.killed_by_signal or (exit_code is not None and exit_code < 0):
            events.append(Event(
                event_type=EventType.PROCESS_CRASHED,
                severity=Severity.CRITICAL,
                message=f"Process crashed (exit code {exit_code}, signal={state.killed_by_signal})",
                details={"exit_code": exit_code, "signal": state.killed_by_signal},
            ))
            return

        if exit_code is not None and exit_code != 0:
            events.append(Event(
                event_type=EventType.PROCESS_EXITED,
                severity=Severity.CRITICAL,
                message=f"Process exited with non-zero code {exit_code}",
                details={"exit_code": exit_code},
            ))
            return

        # exit_code == 0 but issues detected
        if has_test_failures or missing:
            events.append(Event(
                event_type=EventType.PROCESS_EXITED,
                severity=Severity.PARTIAL,
                message=self._partial_message(log_summary, missing),
                details={"exit_code": 0, "test_failures": getattr(log_summary, "test_failures", 0), "missing_outputs": missing},
            ))
            if missing:
                events.append(Event(
                    event_type=EventType.MISSING_OUTPUT,
                    severity=Severity.WARNING,
                    message=f"Expected output(s) missing: {', '.join(missing)}",
                    details={"missing": missing},
                ))
            return

        if has_log_errors:
            total_errors = self._seen_log_errors + current_log_errors
            events.append(Event(
                event_type=EventType.PROCESS_EXITED,
                severity=Severity.PARTIAL,
                message=f"Process completed (exit 0) with {total_errors} error(s) in logs",
                details={"exit_code": 0, "log_errors": total_errors},
            ))
            return

        # Clean success
        events.append(Event(
            event_type=EventType.PROCESS_EXITED,
            severity=Severity.SUCCESS,
            message="Process completed successfully",
            details={"exit_code": 0},
        ))

    def _check_timeout(self, state: "MonitorState", events: list[Event]) -> None:
        if self.max_duration_s is None or state.process_exited:
            return
        if state.elapsed_s > self.max_duration_s:
            events.append(Event(
                event_type=EventType.TIMEOUT,
                severity=Severity.WARNING,
                message=f"Process exceeded max duration ({self.max_duration_s:.0f}s, running {state.elapsed_s:.0f}s)",
                details={"elapsed_s": state.elapsed_s, "max_duration_s": self.max_duration_s},
            ))

    def _check_children(self, state: "MonitorState", events: list[Event]) -> None:
        current_pids = set(state.child_pids)
        new_pids = current_pids - self._prev_children
        self._prev_children = current_pids

        if "*" in self.allowed_child_names:
            return

        for pid in new_pids:
            name = state.child_names.get(pid, "<unknown>")
            if name.lower() not in self.allowed_child_names:
                events.append(Event(
                    event_type=EventType.SUBPROCESS_SPAWNED,
                    severity=Severity.WARNING,
                    message=f"Unauthorized child process: {name} (PID {pid})",
                    details={"pid": pid, "name": name},
                ))

    def _check_network(self, state: "MonitorState", events: list[Event]) -> None:
        current = set(state.network_connections)
        new_conns = current - self._prev_connections
        self._prev_connections = current

        for conn in new_conns:
            events.append(Event(
                event_type=EventType.NETWORK_ACCESS,
                severity=Severity.WARNING,
                message=f"Unsolicited network connection: {conn}",
                details={"connection": conn},
            ))

    def _check_memory_leak(self, state: "MonitorState", events: list[Event]) -> None:
        if state.rss_bytes is None:
            return

        self._rss_history.append(state.rss_bytes)
        if len(self._rss_history) < _MEMORY_LEAK_POLLS:
            return

        recent = self._rss_history[-_MEMORY_LEAK_POLLS:]
        if all(recent[i] < recent[i + 1] for i in range(len(recent) - 1)):
            growth_mb = (recent[-1] - recent[0]) / (1024 * 1024)
            events.append(Event(
                event_type=EventType.MEMORY_LEAK,
                severity=Severity.WARNING,
                message=f"Possible memory leak: RSS grew {growth_mb:.1f} MB over {_MEMORY_LEAK_POLLS} consecutive polls",
                details={"rss_history": recent, "growth_bytes": recent[-1] - recent[0]},
            ))

    def _check_log_errors(self, log_summary: "LogSummary", events: list[Event]) -> None:
        if log_summary.error_count > 0:
            self._seen_log_errors += log_summary.error_count
            events.append(Event(
                event_type=EventType.LOG_ERROR,
                severity=Severity.WARNING,
                message=f"{log_summary.error_count} error(s) detected in log output",
                details={"errors": log_summary.error_lines[:10]},
            ))

    def _check_test_failures(self, log_summary: "LogSummary", events: list[Event]) -> None:
        if log_summary.test_failures > 0:
            self._seen_test_failures += log_summary.test_failures
            events.append(Event(
                event_type=EventType.TEST_FAILURE,
                severity=Severity.WARNING,
                message=f"Test failures: {log_summary.test_failures} failed, {log_summary.test_passes} passed",
                details={
                    "failed": log_summary.test_failures,
                    "passed": log_summary.test_passes,
                    "skipped": log_summary.test_skipped,
                },
            ))

    def _check_storage(self, storage: "StorageState", events: list[Event]) -> None:
        if storage.usage_pct >= self.storage_threshold_pct:
            events.append(Event(
                event_type=EventType.STORAGE_THRESHOLD,
                severity=Severity.WARNING if storage.usage_pct < 98 else Severity.CRITICAL,
                message=f"Disk usage {storage.usage_pct:.1f}% (threshold: {self.storage_threshold_pct}%)",
                details={"usage_pct": storage.usage_pct, "free_bytes": storage.free_bytes},
            ))

        self._storage_rate_history.append(storage.write_rate_bytes_s)
        if len(self._storage_rate_history) >= 3:
            avg = sum(self._storage_rate_history[:-1]) / max(len(self._storage_rate_history) - 1, 1)
            if avg > 0 and storage.write_rate_bytes_s > 2 * avg:
                events.append(Event(
                    event_type=EventType.STORAGE_RATE_SPIKE,
                    severity=Severity.WARNING,
                    message=f"Storage write rate spike: {storage.write_rate_bytes_s / 1024:.0f} KB/s (avg {avg / 1024:.0f} KB/s)",
                    details={"rate": storage.write_rate_bytes_s, "avg_rate": avg},
                ))

    # â”€â”€ Helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def _find_missing_outputs(self, state: "MonitorState") -> list[str]:
        if not self.expected_outputs or not state.process_exited:
            return []
        import glob
        missing = []
        for pattern in self.expected_outputs:
            if not glob.glob(pattern):
                missing.append(pattern)
        return missing

    @staticmethod
    def _partial_message(log_summary, missing: list[str]) -> str:
        parts = ["Process completed (exit 0) with issues:"]
        if log_summary and log_summary.test_failures > 0:
            parts.append(f"  {log_summary.test_failures} test(s) failed")
        if missing:
            parts.append(f"  Missing output(s): {', '.join(missing)}")
        return " ".join(parts) if len(parts) == 2 else "\n".join(parts)

