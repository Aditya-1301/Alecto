"""Unit tests for monitor-focused src.agent_core."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

import src.agent_core as agent_core


class TestSanitizeProcessName:
    def test_python_script_name_used(self):
        assert agent_core._sanitize_process_name("python train_model.py") == "train_model"

    def test_empty_command_defaults_unknown(self):
        assert agent_core._sanitize_process_name("") == "unknown"


class TestFallbackNotification:
    def test_send_ntfy_fallback_success(self):
        with patch("requests.post") as mock_post:
            resp = MagicMock()
            resp.status_code = 200
            resp.raise_for_status.return_value = None
            mock_post.return_value = resp

            msg, status = agent_core._send_ntfy_fallback(
                server="https://ntfy.sh",
                topic="xpu-monitor",
                title="Done",
                message="completed",
                priority=3,
                tags="white_check_mark",
            )

        assert "Fallback notification sent" in msg
        assert status == 200

    def test_send_ntfy_fallback_failure(self):
        import requests

        with patch("requests.post", side_effect=requests.RequestException("boom")):
            msg, status = agent_core._send_ntfy_fallback(
                server="https://ntfy.sh",
                topic="xpu-monitor",
                title="Fail",
                message="error",
                priority=5,
                tags="rotating_light",
            )

        assert "Fallback notification failed" in msg
        assert status is None


class TestFallbackReport:
    def test_write_report_fallback_creates_file(self, tmp_path):
        out = agent_core._write_report_fallback(
            reports_dir=str(tmp_path),
            process_name="python train.py",
            status="SUCCESS",
            title="Monitor event summary",
            body="Hello",
        )
        assert "Fallback report written:" in out
        created_path = out.split("written:", 1)[1].strip()
        assert os.path.exists(created_path)


class TestGeminiKeyDetection:
    def test_has_gemini_key_false(self, monkeypatch):
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        assert agent_core._has_gemini_key() is False

    def test_has_gemini_key_true(self, monkeypatch):
        monkeypatch.setenv("GOOGLE_API_KEY", "x")
        assert agent_core._has_gemini_key() is True


class _FakeProgress:
    def __init__(self, current=0, total=0, pct=0.0):
        self.current = current
        self.total = total
        self.pct = pct


class _FakeLogSummary:
    def __init__(self):
        self.total_lines = 10
        self.error_count = 1
        self.warning_count = 2
        self.test_passes = 5
        self.test_failures = 1
        self.test_skipped = 0
        self.exit_code = None
        self.keyword_hits = ["oom"]
        self.metrics = {"loss": 1.23}
        self.progress = _FakeProgress(current=2, total=4, pct=50.0)
        self.error_lines = ["RuntimeError: CUDA out of memory"]
        self.warning_lines = ["warning line"]
        self.tracebacks = ["Traceback..."]

    def for_llm(self):
        return "compact log view"


class _FakeState:
    def __init__(self):
        self.command = "python train.py"
        self.pid = 123
        self.elapsed_s = 12.5
        self.cpu_pct = 9.5
        self.rss_bytes = 100_000_000
        self.peak_rss_bytes = 150_000_000
        self.process_exited = True
        self.exit_code = 1
        self.child_pids = [99]
        self.network_connections = [("127.0.0.1", 8080)]


class _FakeEventType:
    value = "PROCESS_EXITED"


class _FakeSeverity:
    name = "CRITICAL"


class _FakeEvent:
    def __init__(self):
        self.severity = _FakeSeverity()
        self.event_type = _FakeEventType()
        self.message = "Process exited with non-zero code 1"
        self.details = {"exit_code": 1}


class _FakeStorage:
    def __init__(self):
        self.path = "D:/XPU_Agents"
        self.usage_pct = 73.4
        self.free_bytes = 12_000_000_000
        self.write_rate_bytes_s = 1024.0


class TestMonitorObservationBuilder:
    def test_build_monitor_observation_includes_structured_json_and_logs(self):
        text = agent_core._build_monitor_observation(
            state=_FakeState(),
            filtered_events=[_FakeEvent()],
            log_summary=_FakeLogSummary(),
            storage=_FakeStorage(),
        )
        assert "MONITOR_CONTEXT_JSON:" in text
        assert "PROCESS_EXITED" in text
        assert "RuntimeError: CUDA out of memory" in text
        assert "RAW_LOG_VIEW:" in text
        assert "compact log view" in text


class TestParseArgs:
    def test_parse_launch(self, monkeypatch):
        monkeypatch.setattr(
            "sys.argv",
            ["agent_core.py", "--launch", "python", "script.py", "--interval", "2"],
        )
        args = agent_core._parse_args()
        assert args.launch == ["python", "script.py"]
        assert args.interval == 2

    def test_parse_pid(self, monkeypatch):
        monkeypatch.setattr("sys.argv", ["agent_core.py", "--pid", "123"])
        args = agent_core._parse_args()
        assert args.pid == 123

    def test_legacy_monitor_prefix_supported(self, monkeypatch):
        monkeypatch.setattr("sys.argv", ["agent_core.py", "monitor", "--pid", "42"])
        args = agent_core._parse_args()
        assert args.pid == 42


class TestBuildMonitorModel:
    def test_build_monitor_model_returns_model(self):
        with patch("src.models.get_model") as mock_get_model:
            mock_get_model.return_value = MagicMock()
            model = agent_core.build_monitor_model(
                backend="llamacpp",
            )
        assert model is not None

    def test_build_monitor_model_returns_none_on_failure(self):
        with patch("src.models.get_model", side_effect=RuntimeError("no server")):
            model = agent_core.build_monitor_model(
                backend="llamacpp",
            )
        assert model is None


class TestGenerateReportText:
    def test_generate_report_text_calls_model(self):
        mock_model = MagicMock()
        mock_model.generate_text.return_value = "## Executive Summary\nTest report"
        result = agent_core._generate_report_text(mock_model, "test observation")
        assert "Executive Summary" in result
        mock_model.generate_text.assert_called_once()

    def test_generate_report_text_propagates_error(self):
        mock_model = MagicMock()
        mock_model.generate_text.side_effect = RuntimeError("down")
        with pytest.raises(RuntimeError):
            agent_core._generate_report_text(mock_model, "test observation")


class TestParseLlmOutput:
    def test_parses_both_sections(self):
        text = "===REPORT===\n# Report\nContent\n===NOTIFICATION===\nBrief msg\n===END==="
        report, notif = agent_core._parse_llm_output(text)
        assert "# Report" in report
        assert notif == "Brief msg"

    def test_missing_report_returns_none(self):
        report, notif = agent_core._parse_llm_output("just some text")
        assert report is None
        assert notif is None

    def test_missing_notification_returns_none_for_notif(self):
        text = "===REPORT===\n# Report\nContent\n===END==="
        report, notif = agent_core._parse_llm_output(text)
        assert report is not None
        assert notif is None

    def test_notification_truncated_to_300(self):
        long_brief = "word " * 100  # 500 chars
        text = f"===REPORT===\nReport\n===NOTIFICATION===\n{long_brief}\n===END==="
        _, notif = agent_core._parse_llm_output(text)
        assert len(notif) <= 300
        assert notif.endswith("...")  # word-boundary truncation appends ellipsis


class TestExtractExecutiveSummary:
    def test_extracts_first_sentence(self):
        report = "# Report\n## Executive Summary\nProcess crashed with OOM. More details follow.\n## Details"
        result = agent_core._extract_executive_summary(report)
        assert result == "Process crashed with OOM."

    def test_returns_none_if_no_summary(self):
        result = agent_core._extract_executive_summary("# Report\nNo summary here")
        assert result is None
