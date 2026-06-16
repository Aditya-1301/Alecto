"""End-to-end audit trail for the process monitor.

Writes one JSONL record per event cycle containing:
- correlation_id: unique UUID linking poll â†’ events â†’ LLM prompt â†’ tool outputs â†’ ntfy response
- state_hash: SHA-256 of the serialised MonitorState snapshot
- full MonitorState snapshot (JSON-serialisable subset)
- detected events with severity and type
- exact observation string sent to the LLM
- LLM tool calls and tool outputs
- ntfy HTTP status and report file path
- timing metadata
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


AUDIT_DIR = Path(__file__).resolve().parent.parent / "logs"


@dataclass
class AuditRecord:
    """One record per event cycle in the monitor loop."""

    correlation_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = field(default_factory=time.time)

    # MonitorState snapshot
    state_snapshot: dict[str, Any] = field(default_factory=dict)
    state_hash: str = ""

    # Detected events
    events: list[dict[str, Any]] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    max_severity: str = ""
    coalesced: bool = False  # True if this cycle was merged from debounce window

    # LLM interaction
    observation_sent: str = ""
    llm_called: bool = False
    llm_raw_response: str | None = None
    llm_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    llm_tool_outputs: list[dict[str, Any]] = field(default_factory=list)
    llm_error: str | None = None

    # Fallback path
    used_fallback: bool = False

    # Tool outcomes
    report_path: str | None = None
    report_status: str | None = None
    ntfy_http_status: int | None = None
    ntfy_response: str | None = None

    # Backend health
    backend_ok: bool = True
    backend_restart_attempted: bool = False
    backend_restart_success: bool | None = None

    # Timing
    cycle_duration_s: float = 0.0


def _state_to_dict(state) -> dict[str, Any]:
    """Convert a MonitorState dataclass to a JSON-serialisable dict."""
    try:
        d = asdict(state)
    except Exception:
        # Fallback for non-dataclass or fields that fail serialisation
        d = {}
        for attr in ("pid", "command", "process_exited", "exit_code",
                      "elapsed_s", "cpu_pct", "rss_bytes", "peak_rss_bytes",
                      "child_pids", "stdout_delta", "stderr_delta",
                      "killed_by_signal", "network_connections"):
            d[attr] = getattr(state, attr, None)
    # Ensure JSON-serialisable (drop any problematic types)
    return json.loads(json.dumps(d, default=str))


def _hash_state(state_dict: dict) -> str:
    """SHA-256 of the canonical JSON representation."""
    canonical = json.dumps(state_dict, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def _events_to_dicts(events) -> list[dict[str, Any]]:
    """Convert Event objects to JSON-serialisable dicts."""
    out = []
    for e in events:
        out.append({
            "event_type": e.event_type.value if hasattr(e.event_type, "value") else str(e.event_type),
            "severity": e.severity.name if hasattr(e.severity, "name") else str(e.severity),
            "message": e.message,
            "details": getattr(e, "details", {}),
        })
    return out


class AuditWriter:
    """Append-only JSONL audit writer.

    Usage::

        writer = AuditWriter()
        rec = writer.begin_cycle(events, state, log_summary, storage)
        # ... do LLM call, notifications, reports ...
        rec.llm_called = True
        rec.report_path = "/path/to/report.md"
        writer.commit(rec)
    """

    def __init__(self, audit_dir: Path | str | None = None):
        self._dir = Path(audit_dir) if audit_dir else AUDIT_DIR
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path = self._dir / "audit_trail.jsonl"

    def begin_cycle(self, events, state, log_summary=None, storage=None) -> AuditRecord:
        """Start a new audit record for this event cycle."""
        rec = AuditRecord()
        rec.state_snapshot = _state_to_dict(state)
        rec.state_hash = _hash_state(rec.state_snapshot)
        rec.events = _events_to_dicts(events)
        if events:
            max_sev = max(e.severity for e in events)
            rec.max_severity = max_sev.name if hasattr(max_sev, "name") else str(max_sev)

        # Attach log summary digest
        if log_summary is not None:
            rec.state_snapshot["log_summary"] = {
                "total_lines": getattr(log_summary, "total_lines", 0),
                "error_count": getattr(log_summary, "error_count", 0),
                "warning_count": getattr(log_summary, "warning_count", 0),
                "test_passes": getattr(log_summary, "test_passes", 0),
                "test_failures": getattr(log_summary, "test_failures", 0),
            }

        # Attach storage digest
        if storage is not None:
            rec.state_snapshot["storage"] = {
                "path": str(getattr(storage, "path", "")),
                "usage_pct": getattr(storage, "usage_pct", 0.0),
                "free_bytes": getattr(storage, "free_bytes", 0),
            }

        return rec

    def commit(self, rec: AuditRecord) -> None:
        """Finalize timing and append the record to the audit trail."""
        rec.cycle_duration_s = time.time() - rec.timestamp
        try:
            line = json.dumps(asdict(rec), default=str)
            with open(self._path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass  # Audit should never crash the monitor

    @property
    def path(self) -> Path:
        return self._path


class EventCoalescer:
    """Debounce/coalesce repeated WARNING-level events within a time window.

    Groups events by (event_type, severity) and suppresses duplicates within
    ``window_s`` seconds.  CRITICAL and completion events always pass through
    immediately.
    """

    def __init__(self, window_s: float = 30.0):
        self._window_s = window_s
        # Key: (event_type_value, severity_name) â†’ last-forwarded timestamp
        self._last_forwarded: dict[tuple[str, str], float] = {}
        # Buffered events waiting for window expiry
        self._buffer: list = []
        self._buffer_time: float = 0.0

    def filter(self, events: list) -> tuple[list, bool]:
        """Return (filtered_events, was_coalesced).

        - CRITICAL and SUCCESS/PARTIAL (completion) events always pass through.
        - WARNING/INFO events are deduplicated within the time window.
        - Returns empty list if all events were suppressed.
        """
        now = time.time()
        passed = []
        coalesced = False

        for e in events:
            sev_name = e.severity.name if hasattr(e.severity, "name") else str(e.severity)
            etype = e.event_type.value if hasattr(e.event_type, "value") else str(e.event_type)
            key = (etype, sev_name)

            # Always forward critical and completion events
            if sev_name in ("CRITICAL", "SUCCESS", "PARTIAL"):
                passed.append(e)
                self._last_forwarded[key] = now
                continue

            # Deduplicate WARNING/INFO within window
            last = self._last_forwarded.get(key, 0.0)
            if now - last >= self._window_s:
                passed.append(e)
                self._last_forwarded[key] = now
            else:
                coalesced = True

        return passed, coalesced

