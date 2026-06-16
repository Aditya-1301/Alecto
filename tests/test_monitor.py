"""Unit tests for the monitoring infrastructure modules.

Covers: LogAnalyzer, StorageMonitor, EventDetector, tools (notification, report).
No live backends or network access required.
"""
import os
import time
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from alecto_agent.log_analyzer import LogAnalyzer, LogSummary, SHORT_LOG_THRESHOLD
from alecto_agent.storage_monitor import StorageMonitor, StorageState
from alecto_agent.event_detector import EventDetector, Event, EventType, Severity


# ═══════════════════════════════════════════════════════════════════════════════
# LogAnalyzer
# ═══════════════════════════════════════════════════════════════════════════════

class TestLogAnalyzerShortDelta:
    def test_short_log_returns_raw(self):
        la = LogAnalyzer()
        lines = ["step 1\n", "step 2\n", "step 3\n"]
        summary = la.add_lines(lines)
        assert summary.is_short is True
        assert summary.raw_lines == lines
        assert summary.total_lines == 3

    def test_long_log_not_short(self):
        la = LogAnalyzer()
        lines = [f"line {i}\n" for i in range(SHORT_LOG_THRESHOLD + 10)]
        summary = la.add_lines(lines)
        assert summary.is_short is False
        assert summary.total_lines == SHORT_LOG_THRESHOLD + 10


class TestLogAnalyzerErrors:
    def test_detects_error_lines(self):
        la = LogAnalyzer()
        lines = ["INFO: starting\n", "ERROR: out of memory\n", "INFO: done\n"]
        summary = la.add_lines(lines)
        assert summary.error_count == 1
        assert "out of memory" in summary.error_lines[0]

    def test_detects_warning_lines(self):
        la = LogAnalyzer()
        lines = ["WARNING: disk usage high\n"]
        summary = la.add_lines(lines)
        assert summary.warning_count == 1

    def test_detects_traceback(self):
        la = LogAnalyzer()
        lines = [
            "Traceback (most recent call last):\n",
            '  File "train.py", line 10\n',
            "RuntimeError: CUDA OOM\n",
        ]
        summary = la.add_lines(lines)
        assert len(summary.tracebacks) >= 1


class TestLogAnalyzerMetrics:
    def test_extracts_loss(self):
        la = LogAnalyzer()
        lines = ["epoch 1 loss: 0.452\n", "epoch 2 loss: 0.311\n"]
        summary = la.add_lines(lines)
        assert "loss" in summary.metrics
        assert summary.metrics["loss"] == pytest.approx(0.311)

    def test_extracts_accuracy(self):
        la = LogAnalyzer()
        lines = ["accuracy: 92.5\n"]
        summary = la.add_lines(lines)
        assert summary.metrics.get("accuracy") == pytest.approx(92.5)


class TestLogAnalyzerProgress:
    def test_epoch_progress(self):
        la = LogAnalyzer()
        lines = ["Epoch 3/10 loss=0.3\n"]
        summary = la.add_lines(lines)
        assert summary.progress.current == 3
        assert summary.progress.total == 10
        assert summary.progress.pct == pytest.approx(30.0)

    def test_pct_progress(self):
        la = LogAnalyzer()
        lines = ["downloading... 67%\n"]
        summary = la.add_lines(lines)
        assert summary.progress.pct == pytest.approx(67.0)


class TestLogAnalyzerTestResults:
    def test_pytest_summary(self):
        la = LogAnalyzer()
        lines = ["====== 45 passed, 2 failed, 1 skipped ======\n"]
        summary = la.add_lines(lines)
        assert summary.test_passes == 45
        assert summary.test_failures == 2
        assert summary.test_skipped == 1


class TestLogAnalyzerKeywords:
    def test_keyword_match(self):
        la = LogAnalyzer(watch_keywords=["OOM", "cuda"])
        lines = ["Step 100 completed\n", "CUDA error: out of memory\n"]
        summary = la.add_lines(lines)
        assert len(summary.keyword_hits) == 1
        assert "CUDA" in summary.keyword_hits[0]


class TestLogAnalyzerExitCode:
    def test_extracts_exit_code(self):
        la = LogAnalyzer()
        lines = ["Process finished with exit code: 137\n"]
        summary = la.add_lines(lines)
        assert summary.exit_code == 137


class TestLogAnalyzerFilePoll:
    def test_reads_file_delta(self, tmp_path):
        log_file = tmp_path / "test.log"
        log_file.write_text("line 1\nline 2\n")
        la = LogAnalyzer(paths=[str(log_file)])

        s1 = la.poll()
        assert s1.total_lines == 2

        # Append more content
        with open(log_file, "a") as f:
            f.write("ERROR: something broke\n")

        s2 = la.poll()
        assert s2.total_lines == 1
        assert s2.error_count == 1

    def test_handles_missing_file(self):
        la = LogAnalyzer(paths=["/nonexistent/path/file.log"])
        s = la.poll()
        assert s.total_lines == 0


class TestLogSummaryForLLM:
    def test_short_includes_raw(self):
        s = LogSummary(is_short=True, raw_lines=["hello\n"], total_lines=1)
        text = s.for_llm()
        assert "Full log delta" in text
        assert "hello" in text

    def test_long_shows_summary(self):
        s = LogSummary(
            is_short=False, total_lines=1000,
            error_lines=["ERROR: x"], error_count=1,
        )
        text = s.for_llm()
        assert "Log summary (1000 lines)" in text
        assert "Errors (1)" in text


# ═══════════════════════════════════════════════════════════════════════════════
# StorageMonitor
# ═══════════════════════════════════════════════════════════════════════════════

class TestStorageMonitor:
    def test_poll_returns_states(self, tmp_path):
        sm = StorageMonitor(paths=[str(tmp_path)])
        states = sm.poll()
        assert len(states) == 1
        state = states[0]
        assert isinstance(state, StorageState)
        assert state.usage_pct >= 0
        assert state.total_bytes > 0

    def test_poll_worst_returns_single(self, tmp_path):
        sm = StorageMonitor(paths=[str(tmp_path)])
        state = sm.poll_worst()
        assert isinstance(state, StorageState)

    def test_poll_worst_with_no_explicit_paths_uses_cwd(self):
        sm = StorageMonitor(paths=[])
        # Empty paths defaults to cwd, so poll_worst should return a state
        state = sm.poll_worst()
        assert isinstance(state, StorageState)

    def test_largest_files(self, tmp_path):
        # Create some files
        (tmp_path / "big.bin").write_bytes(b"x" * 1000)
        (tmp_path / "small.txt").write_bytes(b"y" * 10)
        sm = StorageMonitor(paths=[str(tmp_path)])
        files = sm.get_largest_files(str(tmp_path), top_n=2)
        assert len(files) <= 2
        # Largest should be first
        if len(files) == 2:
            assert files[0][1] >= files[1][1]


# ═══════════════════════════════════════════════════════════════════════════════
# EventDetector
# ═══════════════════════════════════════════════════════════════════════════════

class TestEventDetector:
    def _make_state(self, **overrides):
        """Build a minimal MonitorState-like object."""
        from alecto_agent.monitor import MonitorState
        defaults = dict(
            pid=1234, command="python train.py", start_time=time.monotonic() - 60,
            process_exited=False, exit_code=None, killed_by_signal=None,
            elapsed_s=60.0, cpu_pct=50.0, rss_bytes=100_000_000,
            peak_rss_bytes=100_000_000, child_pids=[], child_names={},
            network_connections=[], stdout_delta="", stderr_delta="",
        )
        defaults.update(overrides)
        return MonitorState(**defaults)

    def test_no_events_on_normal_state(self):
        ed = EventDetector()
        state = self._make_state()
        log_summary = LogSummary()
        events = ed.detect(state, log_summary, None)
        assert len(events) == 0

    def test_process_exit_success(self):
        ed = EventDetector()
        state = self._make_state(process_exited=True, exit_code=0)
        events = ed.detect(state, LogSummary(), None)
        types = [e.event_type for e in events]
        assert EventType.PROCESS_EXITED in types
        exit_event = [e for e in events if e.event_type == EventType.PROCESS_EXITED][0]
        assert exit_event.severity == Severity.SUCCESS

    def test_process_nonzero_exit(self):
        ed = EventDetector()
        state = self._make_state(process_exited=True, exit_code=1)
        events = ed.detect(state, LogSummary(), None)
        types = [e.event_type for e in events]
        assert EventType.PROCESS_EXITED in types
        exit_event = [e for e in events if e.event_type == EventType.PROCESS_EXITED][0]
        assert exit_event.severity == Severity.CRITICAL

    def test_process_signal_crash(self):
        ed = EventDetector()
        state = self._make_state(process_exited=True, exit_code=-9, killed_by_signal=9)
        events = ed.detect(state, LogSummary(), None)
        types = [e.event_type for e in events]
        assert EventType.PROCESS_CRASHED in types
        crash = [e for e in events if e.event_type == EventType.PROCESS_CRASHED][0]
        assert crash.severity == Severity.CRITICAL

    def test_log_errors_produce_events(self):
        ed = EventDetector()
        state = self._make_state()
        log_summary = LogSummary(error_count=5, error_lines=["ERROR: x"] * 5)
        events = ed.detect(state, log_summary, None)
        types = [e.event_type for e in events]
        assert EventType.LOG_ERROR in types

    def test_storage_threshold(self):
        ed = EventDetector(storage_threshold_pct=80.0)
        state = self._make_state()
        storage = StorageState(
            path="/data", total_bytes=100_000_000_000,
            used_bytes=90_000_000_000, free_bytes=10_000_000_000,
            usage_pct=90.0,
        )
        events = ed.detect(state, LogSummary(), storage)
        types = [e.event_type for e in events]
        assert EventType.STORAGE_THRESHOLD in types

    def test_test_failure_event(self):
        ed = EventDetector()
        state = self._make_state()
        log_summary = LogSummary(test_failures=3, test_passes=10)
        events = ed.detect(state, log_summary, None)
        types = [e.event_type for e in events]
        assert EventType.TEST_FAILURE in types

    def test_subprocess_spawn_warning_when_not_allowed(self):
        ed = EventDetector()
        state = self._make_state(
            child_pids=[2222],
            child_names={2222: "python.exe"},
        )
        events = ed.detect(state, LogSummary(), None)
        types = [e.event_type for e in events]
        assert EventType.SUBPROCESS_SPAWNED in types

    def test_subprocess_spawn_suppressed_when_allowed(self):
        ed = EventDetector(allowed_child_names={"python.exe"})
        state = self._make_state(
            child_pids=[2222],
            child_names={2222: "Python.EXE"},
        )
        events = ed.detect(state, LogSummary(), None)
        assert all(e.event_type != EventType.SUBPROCESS_SPAWNED for e in events)

    def test_subprocess_spawn_suppressed_with_wildcard(self):
        ed = EventDetector(allowed_child_names={"*"})
        state = self._make_state(
            child_pids=[3333],
            child_names={3333: "unknown_child.exe"},
        )
        events = ed.detect(state, LogSummary(), None)
        assert all(e.event_type != EventType.SUBPROCESS_SPAWNED for e in events)


# ═══════════════════════════════════════════════════════════════════════════════
# _parse_llm_response
# ═══════════════════════════════════════════════════════════════════════════════

class TestParseLlmResponse:
    def test_parses_full_response(self):
        from alecto_agent.cli import _parse_llm_response
        raw = (
            "===REPORT===\n"
            "# Executive Summary\nProcess crashed.\n"
            "===NOTIFICATION===\n"
            "CRITICAL: process crashed with exit code 1\n"
            "===END==="
        )
        report, notif = _parse_llm_response(raw)
        assert "Executive Summary" in report
        assert "CRITICAL" in notif

    def test_parses_report_only(self):
        from alecto_agent.cli import _parse_llm_response
        raw = "===REPORT===\n# Report body\n===END==="
        report, notif = _parse_llm_response(raw)
        assert "Report body" in report
        assert notif is None

    def test_handles_missing_delimiters(self):
        from alecto_agent.cli import _parse_llm_response
        report, notif = _parse_llm_response("Just some text without delimiters.")
        assert report is None
        assert notif is None

    def test_handles_no_end_delimiter(self):
        from alecto_agent.cli import _parse_llm_response
        raw = "===REPORT===\n# Report\n===NOTIFICATION===\nAlert text"
        report, notif = _parse_llm_response(raw)
        assert "Report" in report
        assert "Alert text" in notif


# ═══════════════════════════════════════════════════════════════════════════════
# _build_monitor_model
# ═══════════════════════════════════════════════════════════════════════════════

class TestBuildMonitorModel:
    def test_returns_none_on_failure(self):
        from alecto_agent.cli import _build_monitor_model
        model = _build_monitor_model(backend="nonexistent_backend")
        assert model is None

    def test_returns_model_for_valid_backend(self):
        from alecto_agent.cli import _build_monitor_model
        model = _build_monitor_model(backend="llamacpp")
        assert model is not None
        assert hasattr(model, "generate_text")
