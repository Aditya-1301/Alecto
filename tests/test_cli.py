"""Unit tests for the Alecto CLI."""

from __future__ import annotations

import os
from argparse import Namespace
from unittest.mock import MagicMock, patch

import pytest

import alecto_agent.cli as cli
from alecto_agent.event_detector import Event, EventType, Severity
from alecto_agent.log_analyzer import LogSummary
from alecto_agent.monitor import MonitorState


class TestSanitizeProcessName:
    def test_python_script_name_used(self):
        assert cli._sanitize_process_name("python train_model.py") == "train_model"

    def test_empty_command_defaults_unknown(self):
        assert cli._sanitize_process_name("") == "unknown"


class TestFallbackNotification:
    def test_send_ntfy_fallback_success(self):
        with patch("requests.post") as mock_post:
            resp = MagicMock()
            resp.status_code = 200
            resp.raise_for_status.return_value = None
            mock_post.return_value = resp

            msg, status = cli._send_ntfy_fallback(
                server="https://ntfy.sh",
                topic="alecto-monitor",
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
            msg, status = cli._send_ntfy_fallback(
                server="https://ntfy.sh",
                topic="alecto-monitor",
                title="Fail",
                message="error",
                priority=5,
                tags="rotating_light",
            )

        assert "Fallback notification failed" in msg
        assert status is None


class TestFallbackReport:
    def test_write_report_fallback_creates_file(self, tmp_path):
        out = cli._write_report_fallback(
            reports_dir=str(tmp_path),
            process_name="python train.py",
            status="SUCCESS",
            title="Monitor event summary",
            body="Hello",
        )
        assert "Fallback report written:" in out
        created_path = out.split("written:", 1)[1].strip()
        assert os.path.exists(created_path)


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
        self.path = "D:/Alecto"
        self.usage_pct = 73.4
        self.free_bytes = 12_000_000_000
        self.write_rate_bytes_s = 1024.0


class TestMonitorObservationBuilder:
    def test_build_monitor_observation_includes_structured_json_and_logs(self):
        text = cli._build_monitor_observation(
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
    def test_top_level_help_lists_product_commands(self, monkeypatch, capsys):
        monkeypatch.setattr("sys.argv", ["alecto", "--help"])

        with pytest.raises(SystemExit) as exc:
            cli._parse_args()

        assert exc.value.code == 0
        output = capsys.readouterr().out
        assert "init" in output
        assert "doctor" in output
        assert "server" in output
        assert "monitor" in output

    def test_parse_launch(self, monkeypatch):
        monkeypatch.setattr(
            "sys.argv",
            ["alecto", "--launch", "python", "script.py", "--interval", "2"],
        )
        args = cli._parse_args()
        assert args.launch == ["python", "script.py"]
        assert args.interval == 2

    def test_parse_pid(self, monkeypatch):
        monkeypatch.setattr("sys.argv", ["alecto", "--pid", "123"])
        args = cli._parse_args()
        assert args.pid == 123

    def test_legacy_monitor_prefix_supported(self, monkeypatch):
        monkeypatch.setattr("sys.argv", ["alecto", "monitor", "--pid", "42"])
        args = cli._parse_args()
        assert args.pid == 42

    def test_backend_none_supported(self, monkeypatch):
        monkeypatch.setattr("sys.argv", ["alecto", "--pid", "42", "--backend", "none"])
        args = cli._parse_args()
        assert args.backend == "none"

    def test_parse_monitor_command(self, monkeypatch):
        monkeypatch.setattr("sys.argv", ["alecto", "monitor", "--pid", "42"])
        args = cli._parse_args()
        assert args.mode == "monitor"
        assert args.pid == 42

    def test_parse_run_subcommand(self, monkeypatch):
        monkeypatch.setattr("sys.argv", ["alecto", "run", "python", "script.py", "--flag"])
        args = cli._parse_args()
        assert args.launch == ["python", "script.py", "--flag"]

    def test_parse_separator_command_with_monitor_options(self, monkeypatch):
        monkeypatch.setattr("sys.argv", ["alecto", "--backend", "none", "--", "python", "-m", "pytest", "-q"])
        args = cli._parse_args()
        assert args.backend == "none"
        assert args.launch == ["python", "-m", "pytest", "-q"]

    def test_parse_benchmark(self, monkeypatch):
        monkeypatch.setattr("sys.argv", ["alecto", "bench", "--profile", "sycl-q8kv", "--runs", "1"])
        args = cli._parse_args()
        assert args.mode == "bench"
        assert args.profile == "sycl-q8kv"
        assert args.runs == 1

    def test_parse_product_commands(self, monkeypatch):
        monkeypatch.setattr("sys.argv", ["alecto", "init", "--model-path", "models/m.gguf"])
        args = cli._parse_args()
        assert args.mode == "init"
        assert args.model_path == "models/m.gguf"

        monkeypatch.setattr("sys.argv", ["alecto", "doctor"])
        args = cli._parse_args()
        assert args.mode == "doctor"

        monkeypatch.setattr("sys.argv", ["alecto", "server", "--dry-run", "--gpu-profile", "cpu"])
        args = cli._parse_args()
        assert args.mode == "server"
        assert args.dry_run is True
        assert args.gpu_profile == "cpu"


class TestBuildMonitorModel:
    def test_build_monitor_model_returns_model(self):
        with patch("alecto_agent.models.get_model") as mock_get_model:
            mock_get_model.return_value = MagicMock()
            model = cli.build_monitor_model(
                backend="llamacpp",
            )
        assert model is not None

    def test_build_monitor_model_returns_none_on_failure(self):
        with patch("alecto_agent.models.get_model", side_effect=RuntimeError("no server")):
            model = cli.build_monitor_model(
                backend="llamacpp",
            )
        assert model is None

    def test_build_monitor_model_returns_none_when_disabled(self):
        model = cli.build_monitor_model(backend="none")
        assert model is None


class TestGenerateReportText:
    def test_generate_report_text_calls_model(self):
        mock_model = MagicMock()
        mock_model.generate_text.return_value = "## Executive Summary\nTest report"
        result = cli._generate_report_text(mock_model, "test observation")
        assert "Executive Summary" in result
        mock_model.generate_text.assert_called_once()

    def test_generate_report_text_propagates_error(self):
        mock_model = MagicMock()
        mock_model.generate_text.side_effect = RuntimeError("down")
        with pytest.raises(RuntimeError):
            cli._generate_report_text(mock_model, "test observation")

    def test_generate_rca_report_text_calls_model(self):
        mock_model = MagicMock()
        mock_model.generate_text.return_value = "===REPORT===\n## Summary\nx\n===END==="
        result = cli._generate_rca_report_text(mock_model, "test observation")
        assert "Summary" in result
        mock_model.generate_text.assert_called_once()


class TestServerCommand:
    def test_run_server_reports_missing_llama_server_without_traceback(self, tmp_path):
        model = tmp_path / "models" / "m.gguf"
        model.parent.mkdir()
        model.write_text("model", encoding="utf-8")

        args = Namespace(
            llama_server="definitely-missing-llama-server",
            base_url=None,
            gpu_profile="cpu",
            model=str(model),
            dry_run=False,
        )

        with pytest.raises(SystemExit) as exc:
            cli._run_server(args)

        message = str(exc.value)
        assert "llama-server executable not found" in message
        assert "definitely-missing-llama-server" in message
        assert "--llama-server <path-to-llama-server.exe>" in message


class TestParseLlmOutput:
    def test_parses_both_sections(self):
        text = "===REPORT===\n# Report\nContent\n===NOTIFICATION===\nBrief msg\n===END==="
        report, notif = cli._parse_llm_output(text)
        assert "# Report" in report
        assert notif == "Brief msg"

    def test_missing_report_returns_none(self):
        report, notif = cli._parse_llm_output("just some text")
        assert report is None
        assert notif is None

    def test_missing_notification_returns_none_for_notif(self):
        text = "===REPORT===\n# Report\nContent\n===END==="
        report, notif = cli._parse_llm_output(text)
        assert report is not None
        assert notif is None

    def test_notification_truncated_to_300(self):
        long_brief = "word " * 100  # 500 chars
        text = f"===REPORT===\nReport\n===NOTIFICATION===\n{long_brief}\n===END==="
        _, notif = cli._parse_llm_output(text)
        assert len(notif) <= 300
        assert notif.endswith("...")  # word-boundary truncation appends ellipsis


class TestRcaLlmPath:
    def test_llm_rca_report_validation_requires_sections_and_evidence_id(self):
        report = (
            "## Summary\nx\n"
            "## Likely Root Cause\nx\n"
            "## Supporting Evidence\n- ev_123\n"
            "## Rejected Alternatives\n- x\n"
            "## Next Actions\n- x\n"
            "## Raw Evidence References\n- ev_123\n"
        )
        assert cli._llm_rca_report_is_valid(report, ["ev_123"])
        assert not cli._llm_rca_report_is_valid(report.replace("ev_123", "ev_missing"), ["ev_123"])

    def test_normalizes_evidence_grounded_loose_llm_rca(self):
        report = (
            "===REPORT===\n"
            "The process exited with code 1.\n"
            "Likely root cause: failing workload command.\n"
            "Supporting evidence includes ev_123 and ev_456.\n"
            "Rejected alternatives: backend outage was not observed.\n"
            "Next actions: inspect the failing command output.\n"
            "Raw evidence references: ev_123, ev_456.\n"
            "===END==="
        )
        body, _ = cli._parse_llm_output(report)

        normalized = cli._normalize_llm_rca_report(body, ["ev_123", "ev_456"])

        assert normalized is not None
        assert "## Summary" in normalized
        assert "## Likely Root Cause" in normalized
        assert "ev_123" in normalized
        assert cli._llm_rca_report_is_valid(normalized, ["ev_123", "ev_456"])

    def test_monitor_uses_llm_when_backend_is_healthy(self, monkeypatch, tmp_path):
        class FakeModel:
            def __init__(self):
                self.calls = []

            def generate_text(self, system_prompt, user_message, **kwargs):
                self.calls.append((system_prompt, user_message))
                import re

                evidence_id = re.search(r"ev_[0-9a-f]{16}", user_message).group(0)
                return (
                    "===REPORT===\n"
                    "## Summary\nLLM-generated RCA.\n\n"
                    "## Likely Root Cause\nA test assertion failed. Confidence: high.\n\n"
                    f"## Supporting Evidence\n- {evidence_id}: event evidence.\n\n"
                    "## Rejected Alternatives\n- Backend outage was not observed.\n\n"
                    "## Next Actions\n- Fix the failing assertion.\n\n"
                    f"## Raw Evidence References\n- {evidence_id}\n"
                    "===NOTIFICATION===\nLLM RCA generated\n===END==="
                )

        fake_model = FakeModel()

        class FakeProcessMonitor:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            @classmethod
            def launch(cls, command, **kwargs):
                return cls(**kwargs)

            def run(self):
                self.kwargs["on_events"](
                    [Event(EventType.PROCESS_EXITED, Severity.CRITICAL, "Process exited with non-zero code 1", {"exit_code": 1})],
                    MonitorState(
                        pid=1,
                        command="python fail.py",
                        process_exited=True,
                        exit_code=1,
                        elapsed_s=1.0,
                        child_pids=[],
                        child_names={},
                    ),
                    LogSummary(error_count=1, error_lines=["AssertionError: expected true"], total_lines=1),
                    None,
                )

        monkeypatch.setattr(cli, "_build_monitor_model", lambda backend=None: fake_model)
        monkeypatch.setattr("alecto_agent.models.check_backend_health", lambda backend: (True, "ok"))
        monkeypatch.setattr("alecto_agent.monitor.ProcessMonitor", FakeProcessMonitor)
        monkeypatch.setattr(cli, "_send_ntfy_fallback", lambda **kwargs: ("sent", 200))

        args = Namespace(
            backend="llamacpp",
            run_id="llm_run",
            reports_dir=str(tmp_path / "reports"),
            runbooks_dir=str(tmp_path / "runbooks"),
            incident_db=str(tmp_path / "incidents.db"),
            interval=0.1,
            log=[],
            watch_dir=[],
            keyword=[],
            storage_threshold=90.0,
            max_duration=None,
            expected_output=[],
            allow_child_name=[],
            allow_any_child=False,
            launch=["python", "fail.py"],
            pid=None,
            name=None,
            no_dashboard=True,
            model=None,
            ntfy_server="http://127.0.0.1:9",
            ntfy_topic="alecto-monitor",
        )

        cli._run_monitor(args)

        assert fake_model.calls
        report = (tmp_path / "reports" / "llm_run" / "rca_report.md").read_text(encoding="utf-8")
        assert "LLM-generated RCA" in report


class TestExtractExecutiveSummary:
    def test_extracts_first_sentence(self):
        report = "# Report\n## Executive Summary\nProcess crashed with OOM. More details follow.\n## Details"
        result = cli._extract_executive_summary(report)
        assert result == "Process crashed with OOM."

    def test_returns_none_if_no_summary(self):
        result = cli._extract_executive_summary("# Report\nNo summary here")
        assert result is None


