"""Tests for the audit trail writer and event coalescer."""

import json
import time

import pytest

from alecto_agent.audit import AuditWriter, AuditRecord, EventCoalescer, _state_to_dict, _hash_state, _events_to_dicts
from alecto_agent.event_detector import Event, EventType, Severity
from alecto_agent.monitor import MonitorState


# ═══════════════════════════════════════════════════════════════════════════════
# AuditRecord
# ═══════════════════════════════════════════════════════════════════════════════

class TestAuditRecord:
    def test_default_has_correlation_id(self):
        rec = AuditRecord()
        assert rec.correlation_id
        assert len(rec.correlation_id) == 36  # UUID4 string length

    def test_unique_correlation_ids(self):
        r1 = AuditRecord()
        r2 = AuditRecord()
        assert r1.correlation_id != r2.correlation_id

    def test_default_values(self):
        rec = AuditRecord()
        assert rec.llm_called is False
        assert rec.used_fallback is False
        assert rec.backend_ok is True
        assert rec.report_path is None
        assert rec.ntfy_http_status is None


# ═══════════════════════════════════════════════════════════════════════════════
# Helper functions
# ═══════════════════════════════════════════════════════════════════════════════

class TestStateToDictAndHash:
    def test_state_to_dict_captures_key_fields(self):
        state = MonitorState(pid=1234, command="python train.py", cpu_pct=50.0, rss_bytes=1_000_000)
        d = _state_to_dict(state)
        assert d["pid"] == 1234
        assert d["command"] == "python train.py"
        assert d["cpu_pct"] == 50.0
        assert d["rss_bytes"] == 1_000_000

    def test_state_hash_deterministic(self):
        state = MonitorState(pid=1, command="test")
        d = _state_to_dict(state)
        h1 = _hash_state(d)
        h2 = _hash_state(d)
        assert h1 == h2

    def test_state_hash_changes_with_data(self):
        d1 = _state_to_dict(MonitorState(pid=1, command="a"))
        d2 = _state_to_dict(MonitorState(pid=2, command="b"))
        assert _hash_state(d1) != _hash_state(d2)


class TestEventsToDicts:
    def test_converts_events(self):
        events = [
            Event(EventType.PROCESS_EXITED, Severity.SUCCESS, "Clean exit", {"exit_code": 0}),
            Event(EventType.LOG_ERROR, Severity.WARNING, "Error in log"),
        ]
        result = _events_to_dicts(events)
        assert len(result) == 2
        assert result[0]["event_type"] == "PROCESS_EXITED"
        assert result[0]["severity"] == "SUCCESS"
        assert result[0]["message"] == "Clean exit"
        assert result[0]["details"]["exit_code"] == 0
        assert result[1]["event_type"] == "LOG_ERROR"


# ═══════════════════════════════════════════════════════════════════════════════
# AuditWriter
# ═══════════════════════════════════════════════════════════════════════════════

class TestAuditWriter:
    def test_begin_cycle_creates_record(self, tmp_path):
        writer = AuditWriter(audit_dir=tmp_path)
        state = MonitorState(pid=42, command="python test.py", cpu_pct=10.0)
        events = [Event(EventType.PROCESS_EXITED, Severity.SUCCESS, "Done")]
        rec = writer.begin_cycle(events, state)
        assert rec.correlation_id
        assert rec.state_hash
        assert rec.state_snapshot["pid"] == 42
        assert rec.events[0]["severity"] == "SUCCESS"
        assert rec.max_severity == "SUCCESS"

    def test_commit_writes_jsonl(self, tmp_path):
        writer = AuditWriter(audit_dir=tmp_path)
        state = MonitorState(pid=1, command="cmd")
        events = [Event(EventType.PROCESS_CRASHED, Severity.CRITICAL, "boom")]
        rec = writer.begin_cycle(events, state)
        rec.llm_called = True
        rec.used_fallback = False
        writer.commit(rec)

        data = json.loads(writer.path.read_text().strip())
        assert data["correlation_id"] == rec.correlation_id
        assert data["llm_called"] is True
        assert data["used_fallback"] is False
        assert data["max_severity"] == "CRITICAL"
        assert data["cycle_duration_s"] >= 0

    def test_multiple_commits_append(self, tmp_path):
        writer = AuditWriter(audit_dir=tmp_path)
        for i in range(3):
            state = MonitorState(pid=i, command=f"cmd_{i}")
            events = [Event(EventType.PROCESS_EXITED, Severity.SUCCESS, f"exit {i}")]
            rec = writer.begin_cycle(events, state)
            writer.commit(rec)

        lines = writer.path.read_text().strip().split("\n")
        assert len(lines) == 3
        ids = {json.loads(l)["correlation_id"] for l in lines}
        assert len(ids) == 3  # all unique

    def test_log_summary_attached(self, tmp_path):
        writer = AuditWriter(audit_dir=tmp_path)
        state = MonitorState(pid=1, command="cmd")
        events = [Event(EventType.LOG_ERROR, Severity.WARNING, "err")]

        # Create a minimal log summary mock
        class FakeLogSummary:
            total_lines = 100
            error_count = 5
            warning_count = 10
            test_passes = 8
            test_failures = 2

        rec = writer.begin_cycle(events, state, log_summary=FakeLogSummary())
        assert rec.state_snapshot["log_summary"]["error_count"] == 5
        assert rec.state_snapshot["log_summary"]["test_failures"] == 2

    def test_storage_attached(self, tmp_path):
        writer = AuditWriter(audit_dir=tmp_path)
        state = MonitorState(pid=1, command="cmd")
        events = [Event(EventType.STORAGE_THRESHOLD, Severity.WARNING, "disk full")]

        class FakeStorage:
            path = "/data"
            usage_pct = 95.0
            free_bytes = 1_000_000

        rec = writer.begin_cycle(events, state, storage=FakeStorage())
        assert rec.state_snapshot["storage"]["usage_pct"] == 95.0


# ═══════════════════════════════════════════════════════════════════════════════
# EventCoalescer
# ═══════════════════════════════════════════════════════════════════════════════

class TestEventCoalescer:
    def test_critical_always_passes(self):
        ec = EventCoalescer(window_s=60.0)
        events = [Event(EventType.PROCESS_CRASHED, Severity.CRITICAL, "crash")]
        passed, coalesced = ec.filter(events)
        assert len(passed) == 1
        assert not coalesced

        # Second identical CRITICAL also passes immediately
        passed2, coalesced2 = ec.filter(events)
        assert len(passed2) == 1
        assert not coalesced2

    def test_success_always_passes(self):
        ec = EventCoalescer(window_s=60.0)
        events = [Event(EventType.PROCESS_EXITED, Severity.SUCCESS, "done")]
        passed, _ = ec.filter(events)
        assert len(passed) == 1

    def test_warning_deduplicated_in_window(self):
        ec = EventCoalescer(window_s=60.0)
        events = [Event(EventType.LOG_ERROR, Severity.WARNING, "error spike")]

        passed1, _ = ec.filter(events)
        assert len(passed1) == 1

        # Same event within window → suppressed
        passed2, coalesced2 = ec.filter(events)
        assert len(passed2) == 0
        assert coalesced2 is True

    def test_warning_passes_after_window(self):
        ec = EventCoalescer(window_s=0.01)  # very short window
        events = [Event(EventType.LOG_ERROR, Severity.WARNING, "err")]

        passed1, _ = ec.filter(events)
        assert len(passed1) == 1

        time.sleep(0.02)  # wait for window to expire

        passed2, coalesced2 = ec.filter(events)
        assert len(passed2) == 1
        assert not coalesced2

    def test_different_event_types_not_coalesced(self):
        ec = EventCoalescer(window_s=60.0)
        e1 = Event(EventType.LOG_ERROR, Severity.WARNING, "log err")
        e2 = Event(EventType.MEMORY_LEAK, Severity.WARNING, "leak")

        passed, _ = ec.filter([e1])
        assert len(passed) == 1

        passed2, _ = ec.filter([e2])
        assert len(passed2) == 1  # different type, passes

    def test_mixed_severity_partial_coalesce(self):
        ec = EventCoalescer(window_s=60.0)
        events = [
            Event(EventType.LOG_ERROR, Severity.WARNING, "log err"),
            Event(EventType.PROCESS_CRASHED, Severity.CRITICAL, "crash"),
        ]
        passed, _ = ec.filter(events)
        assert len(passed) == 2  # both pass first time

        # Second call: WARNING gets coalesced, CRITICAL passes
        passed2, coalesced2 = ec.filter(events)
        assert len(passed2) == 1
        assert passed2[0].severity == Severity.CRITICAL
        assert coalesced2 is True
