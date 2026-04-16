"""Unit tests for the monitoring infrastructure modules.

Covers: LogAnalyzer, StorageMonitor, EventDetector, tools (notification, report).
No live backends or network access required.
"""
import os
import time
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from src.log_analyzer import LogAnalyzer, LogSummary, SHORT_LOG_THRESHOLD
from src.storage_monitor import StorageMonitor, StorageState
from src.event_detector import EventDetector, Event, EventType, Severity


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
        from src.monitor import MonitorState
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
# NotificationTool
# ═══════════════════════════════════════════════════════════════════════════════

class TestNotificationTool:
    @pytest.fixture(autouse=True)
    def _skip_no_smolagents(self):
        pytest.importorskip("smolagents", reason="smolagents not installed")

    def test_sends_request(self):
        from src.tools.notification import NotificationTool
        tool = NotificationTool(topic="test-topic", rate_limit_s=0)
        with patch("src.tools.notification.requests.post") as mock_post:
            mock_resp = MagicMock()
            mock_resp.raise_for_status = MagicMock()
            mock_post.return_value = mock_resp
            result = tool.forward("Test Title", "Test message", priority=3, tags="rocket")
        assert "sent" in result.lower()
        mock_post.assert_called_once()
        call_kwargs = mock_post.call_args
        assert "test-topic" in call_kwargs[0][0] or "test-topic" in str(call_kwargs)

    def test_rate_limiting(self):
        from src.tools.notification import NotificationTool
        tool = NotificationTool(topic="test-topic", rate_limit_s=120)
        with patch("src.tools.notification.requests.post") as mock_post:
            mock_resp = MagicMock()
            mock_resp.raise_for_status = MagicMock()
            mock_post.return_value = mock_resp
            r1 = tool.forward("Same Title", "msg 1")
            r2 = tool.forward("Same Title", "msg 2")
        assert "sent" in r1.lower()
        assert "rate limited" in r2.lower()

    def test_sanitizes_embedded_message_in_title(self):
        from src.tools.notification import NotificationTool
        tool = NotificationTool(topic="test-topic", rate_limit_s=0)
        malformed_title = (
            "Training Run Completed Successfully\n"
            "<parameter=message>\n"
            "Process completed with exit code 0"
        )
        with patch("src.tools.notification.requests.post") as mock_post:
            mock_resp = MagicMock()
            mock_resp.raise_for_status = MagicMock()
            mock_post.return_value = mock_resp
            result = tool.forward(malformed_title, status="SUCCESS")

        assert "sent" in result.lower()
        call = mock_post.call_args
        headers = call.kwargs["headers"]
        body = call.kwargs["data"].decode("utf-8")
        assert "\n" not in headers["Title"]
        assert "<parameter=message>" not in headers["Title"]
        assert "Process completed with exit code 0" in body


# ═══════════════════════════════════════════════════════════════════════════════
# ReportWriterTool
# ═══════════════════════════════════════════════════════════════════════════════

class TestReportWriterTool:
    @pytest.fixture(autouse=True)
    def _skip_no_smolagents(self):
        pytest.importorskip("smolagents", reason="smolagents not installed")

    def test_writes_report(self, tmp_path):
        from src.tools.report import ReportWriterTool
        tool = ReportWriterTool(reports_dir=str(tmp_path / "reports"))
        result = tool.forward(
            process_name="python train.py",
            status="SUCCESS",
            title="Training Complete",
            body="All 10 epochs finished. Final loss: 0.01",
        )
        assert "Report written" in result
        # Verify file exists
        report_dir = tmp_path / "reports" / "train"
        files = list(report_dir.glob("*.md"))
        assert len(files) == 1
        content = files[0].read_text()
        assert "Training Complete" in content
        assert "SUCCESS" in content
        assert "Final loss" in content

    def test_status_in_filename(self, tmp_path):
        from src.tools.report import ReportWriterTool
        tool = ReportWriterTool(reports_dir=str(tmp_path / "reports"))
        tool.forward("myprocess", "CRITICAL", "Crash", "Process crashed")
        report_dir = tmp_path / "reports" / "myprocess"
        files = list(report_dir.glob("*CRITICAL*"))
        assert len(files) == 1

    def test_invalid_status_defaults_to_info(self, tmp_path):
        from src.tools.report import ReportWriterTool
        tool = ReportWriterTool(reports_dir=str(tmp_path / "reports"))
        tool.forward("proc", "BOGUS", "Test", "body")
        report_dir = tmp_path / "reports" / "proc"
        files = list(report_dir.glob("*INFO*"))
        assert len(files) == 1


# ═══════════════════════════════════════════════════════════════════════════════
# build_monitor_agent
# ═══════════════════════════════════════════════════════════════════════════════

class TestBuildMonitorAgent:
    @pytest.fixture(autouse=True)
    def _skip_no_smolagents(self):
        pytest.importorskip("smolagents", reason="smolagents not installed")

    def test_returns_agent_with_correct_tools(self):
        from src.agent_core import build_monitor_agent
        with patch("src.models.get_model") as mock_get_model:
            mock_get_model.return_value = MagicMock()
            agent = build_monitor_agent(backend="llamacpp")
        tool_names = {t.name for t in agent.tools.values()}
        assert "send_notification" in tool_names
        assert "write_report" in tool_names

    def test_uses_monitor_prompt(self):
        from src.agent_core import build_monitor_agent
        from src.prompts import MONITOR_SYSTEM_PROMPT
        with patch("src.models.get_model") as mock_get_model:
            mock_get_model.return_value = MagicMock()
            agent = build_monitor_agent(backend="llamacpp")
        assert agent.instructions == MONITOR_SYSTEM_PROMPT
