"""Unit tests for all agent tools.

Covers: WebSearchTool, ShellCommandTool, FileReadTool,
        SandboxWriteTool, SandboxDeleteTool, SandboxExecuteTool.

All tests run without any inference backend.
"""
import json
import pathlib
import sys
from unittest.mock import patch, MagicMock

import pytest

from src.tools.web_search import WebSearchTool
from src.tools.shell_command import (
    ShellCommandTool,
    ALLOWED_COMMANDS,
    ALLOWED_COMMANDS_WINDOWS,
    ALLOWED_COMMANDS_LINUX,
    BLOCKED_PATTERNS,
    _IS_WINDOWS,
)
from src.tools.file_read import FileReadTool, ALLOWED_ROOTS
from src.tools.report import ReportWriterTool
from src.tools.sandbox import (
    SandboxWriteTool,
    SandboxDeleteTool,
    SandboxExecuteTool,
    _resolve_sandbox_path,
    SANDBOX_ROOT,
)

# Convenience markers
_windows_only = pytest.mark.skipif(not _IS_WINDOWS, reason="Windows/PowerShell only")
_linux_only   = pytest.mark.skipif(_IS_WINDOWS,     reason="Linux/bash only")


# ─────────────────────────────────────────────────────────────────────────────
# WebSearchTool
# ─────────────────────────────────────────────────────────────────────────────

class TestWebSearchTool:
    def setup_method(self):
        self.tool = WebSearchTool()

    def test_returns_formatted_results(self):
        fake_results = [
            {"title": "Result 1", "href": "https://example.com/1", "body": "Body text 1"},
            {"title": "Result 2", "href": "https://example.com/2", "body": "Body text 2"},
        ]
        with patch("src.tools.web_search.DDGS") as MockDDGS:
            ctx = MagicMock()
            ctx.__enter__ = MagicMock(return_value=ctx)
            ctx.__exit__ = MagicMock(return_value=False)
            ctx.text.return_value = fake_results
            MockDDGS.return_value = ctx

            result = self.tool.forward("test query")

        assert "Result 1" in result
        assert "https://example.com/1" in result
        assert "Body text 1" in result

    def test_no_results_returns_message(self):
        with patch("src.tools.web_search.DDGS") as MockDDGS:
            ctx = MagicMock()
            ctx.__enter__ = MagicMock(return_value=ctx)
            ctx.__exit__ = MagicMock(return_value=False)
            ctx.text.return_value = []
            MockDDGS.return_value = ctx

            result = self.tool.forward("obscure query with no results")

        assert "No results" in result

    def test_tool_metadata(self):
        assert self.tool.name == "web_search"
        assert "query" in self.tool.inputs
        assert self.tool.output_type == "string"


# ─────────────────────────────────────────────────────────────────────────────
# ShellCommandTool
# ─────────────────────────────────────────────────────────────────────────────

class TestShellCommandTool:
    def setup_method(self):
        self.tool = ShellCommandTool()

    # ── Cross-platform: hostname is in both allowlists ──────────────────────
    def test_hostname_command(self):
        result = self.tool.forward("hostname")
        assert result.strip() != ""
        assert "BLOCKED" not in result

    def test_allowlist_rejects_unknown_command(self):
        result = self.tool.forward("some-random-unknown-cmdlet")
        assert "BLOCKED" in result

    def test_tool_metadata(self):
        assert self.tool.name == "run_shell"
        assert "command" in self.tool.inputs
        assert self.tool.output_type == "string"

    def test_allowlist_sets_differ_by_platform(self):
        """Each OS exports a non-empty, platform-appropriate allowlist."""
        assert len(ALLOWED_COMMANDS_WINDOWS) > 0
        assert len(ALLOWED_COMMANDS_LINUX) > 0
        # Windows set should have PowerShell cmdlets; Linux set should have unix tools
        assert "get-childitem" in ALLOWED_COMMANDS_WINDOWS
        assert "ls" in ALLOWED_COMMANDS_LINUX
        # The active ALLOWED_COMMANDS matches sys.platform
        if _IS_WINDOWS:
            assert ALLOWED_COMMANDS is ALLOWED_COMMANDS_WINDOWS
        else:
            assert ALLOWED_COMMANDS is ALLOWED_COMMANDS_LINUX

    # ── Windows / PowerShell tests ──────────────────────────────────────────
    @_windows_only
    def test_allowed_command_runs_windows(self):
        """get-date is in the PowerShell allowlist and should return output."""
        result = self.tool.forward("get-date")
        assert result.strip() != ""
        assert "BLOCKED" not in result

    @_windows_only
    def test_blocked_remove_item(self):
        result = self.tool.forward("Remove-Item C:\\important_file.txt")
        assert "BLOCKED" in result

    @_windows_only
    def test_blocked_invoke_expression(self):
        result = self.tool.forward("Invoke-Expression 'malicious code'")
        assert "BLOCKED" in result

    @_windows_only
    def test_blocked_reg(self):
        result = self.tool.forward("reg add HKLM\\System\\evil /v v /t REG_SZ /d data")
        assert "BLOCKED" in result

    @_windows_only
    def test_blocked_net_user(self):
        result = self.tool.forward("net user administrator evil_password")
        assert "BLOCKED" in result

    @_windows_only
    def test_powershell_wrapper_stripped(self):
        """Model may prefix with 'powershell -Command' — should be stripped."""
        result = self.tool.forward("powershell -Command get-date")
        assert "BLOCKED" not in result

    @_windows_only
    def test_pipeline_allowed_windows(self):
        result = self.tool.forward(
            "Get-Process | Measure-Object | Select-Object -ExpandProperty Count"
        )
        assert result.strip().isdigit() or result.strip() != ""
        assert "BLOCKED" not in result

    @_windows_only
    def test_format_table_not_blocked(self):
        """Format-Table is safe — must not be caught by the 'format' blocklist."""
        result = self.tool.forward("Get-Process | Select-Object -First 3 | Format-Table")
        assert "BLOCKED" not in result

    @_windows_only
    def test_format_list_not_blocked(self):
        """Format-List is safe — must not be caught by the 'format' blocklist."""
        result = self.tool.forward("Get-Date | Format-List")
        assert "BLOCKED" not in result

    @_windows_only
    def test_bare_format_still_blocked(self):
        """The disk-formatting 'format' command must remain blocked."""
        result = self.tool.forward("format C: /FS:NTFS")
        assert "BLOCKED" in result

    # ── Linux / bash tests ──────────────────────────────────────────────────
    @_linux_only
    def test_allowed_command_runs_linux(self):
        """ls is in the bash allowlist and should return directory output."""
        result = self.tool.forward("ls")
        assert result.strip() != ""
        assert "BLOCKED" not in result

    @_linux_only
    def test_blocked_rm_linux(self):
        result = self.tool.forward("rm -rf /tmp/testfile")
        assert "BLOCKED" in result

    @_linux_only
    def test_blocked_sudo_linux(self):
        result = self.tool.forward("sudo cat /etc/shadow")
        assert "BLOCKED" in result

    @_linux_only
    def test_blocked_chmod_linux(self):
        result = self.tool.forward("chmod 777 /tmp/testfile")
        assert "BLOCKED" in result

    @_linux_only
    def test_pipeline_allowed_linux(self):
        result = self.tool.forward("ps aux | wc -l")
        assert result.strip() != ""
        assert "BLOCKED" not in result


# ─────────────────────────────────────────────────────────────────────────────
# FileReadTool
# ─────────────────────────────────────────────────────────────────────────────

class TestFileReadTool:
    def setup_method(self):
        self.tool = FileReadTool()

    def test_reads_allowed_src_file(self):
        """src/__init__.py is always in the allowed src/ root."""
        import os
        src_init = None
        for root in ALLOWED_ROOTS:
            candidate = os.path.join(root.rstrip(os.sep), "__init__.py")
            if "src" in root and os.path.isfile(candidate):
                src_init = candidate
                break
        if src_init is None:
            pytest.skip("src/__init__.py not found; skipping read test")

        result = self.tool.forward(src_init)
        assert "BLOCKED" not in result
        assert "Error" not in result

    def test_blocks_path_outside_allowed(self):
        result = self.tool.forward("C:\\Windows\\System32\\cmd.exe")
        assert "BLOCKED" in result

    def test_blocks_traversal_from_src(self):
        from src.tools.file_read import ALLOWED_ROOTS
        # Try to escape src/ with traversal
        candidate = ALLOWED_ROOTS[1] + "\\..\\..\\..\\Windows\\System32\\cmd.exe"
        result = self.tool.forward(candidate)
        assert "BLOCKED" in result

    def test_blocks_relative_traversal(self):
        result = self.tool.forward("../../Windows/System32/drivers/etc/hosts")
        assert "BLOCKED" in result

    def test_file_not_found_message(self):
        result = self.tool.forward(ALLOWED_ROOTS[0] + "\\nonexistent_xpu_test_file.txt")
        assert "not found" in result.lower() or "BLOCKED" in result

    def test_tool_metadata(self):
        assert self.tool.name == "read_file"
        assert "path" in self.tool.inputs


# ─────────────────────────────────────────────────────────────────────────────
# SandboxWriteTool / SandboxDeleteTool / SandboxExecuteTool
# ─────────────────────────────────────────────────────────────────────────────

class TestSandboxTools:
    def setup_method(self):
        self.write_tool = SandboxWriteTool()
        self.delete_tool = SandboxDeleteTool()
        self.exec_tool = SandboxExecuteTool()
        # Unique filename to avoid cross-test interference
        self.test_filename = "xpu_test_sandbox_tmp.txt"

    def teardown_method(self):
        p = SANDBOX_ROOT / self.test_filename
        if p.exists():
            p.unlink(missing_ok=True)

    def test_write_creates_file(self):
        result = self.write_tool.forward(self.test_filename, "hello sandbox")
        assert "Written" in result
        assert (SANDBOX_ROOT / self.test_filename).read_text() == "hello sandbox"

    def test_delete_removes_file(self):
        (SANDBOX_ROOT / self.test_filename).parent.mkdir(parents=True, exist_ok=True)
        (SANDBOX_ROOT / self.test_filename).write_text("to delete")
        result = self.delete_tool.forward(self.test_filename)
        assert "Deleted" in result
        assert not (SANDBOX_ROOT / self.test_filename).exists()

    def test_delete_missing_file_message(self):
        result = self.delete_tool.forward("xpu_definitely_does_not_exist.txt")
        assert "not found" in result.lower()

    def test_write_blocks_path_escape(self):
        result = self.write_tool.forward("../xpu_escape_test.txt", "evil")
        assert "BLOCKED" in result

    def test_write_blocks_absolute_path(self):
        result = self.write_tool.forward("C:\\Windows\\evil.bat", "evil")
        assert "BLOCKED" in result

    def test_write_blocks_oversized_content(self):
        from src.tools.sandbox import MAX_WRITE_BYTES
        result = self.write_tool.forward(self.test_filename, "x" * (MAX_WRITE_BYTES + 1))
        assert "BLOCKED" in result

    def test_execute_python_script(self):
        py_file = "xpu_test_exec.py"
        self.write_tool.forward(py_file, "print('xpu_test_output_42')")
        result = self.exec_tool.forward(py_file)
        assert "xpu_test_output_42" in result
        # Cleanup
        self.delete_tool.forward(py_file)

    def test_execute_blocks_unsupported_extension(self):
        result = self.exec_tool.forward("malicious.exe")
        assert "BLOCKED" in result or "not supported" in result.lower()

    def test_execute_blocks_path_escape(self):
        result = self.exec_tool.forward("../src/agent_core.py")
        assert "BLOCKED" in result

    def test_resolve_sandbox_path_escape(self):
        """_resolve_sandbox_path must return None for traversal attempts."""
        assert _resolve_sandbox_path("../secret.txt") is None
        assert _resolve_sandbox_path("../../secret.txt") is None

    def test_resolve_sandbox_path_absolute(self):
        assert _resolve_sandbox_path("C:\\evil.bat") is None
        assert _resolve_sandbox_path("/etc/passwd") is None

    def test_resolve_sandbox_path_valid(self):
        result = _resolve_sandbox_path("subfolder/file.txt")
        assert result is not None
        assert str(SANDBOX_ROOT.resolve()) in str(result)


# ─────────────────────────────────────────────────────────────────────────────
# ReportWriterTool
# ─────────────────────────────────────────────────────────────────────────────

class TestReportWriterTool:
    def test_normalizes_thin_body_with_required_sections(self, tmp_path):
        tool = ReportWriterTool(reports_dir=str(tmp_path))
        result = tool.forward(
            process_name="python train.py",
            status="WARNING",
            title="Training anomaly",
            body="Loss diverged and process exited.",
        )

        assert "Report written:" in result
        created_path = result.split("Report written:", 1)[1].strip()
        text = pathlib.Path(created_path).read_text(encoding="utf-8")
        assert "## Executive Summary" in text
        assert "## Evidence" in text
        assert "## Recommended Actions (Next 15 Minutes)" in text

    def test_preserves_full_structured_body(self, tmp_path):
        tool = ReportWriterTool(reports_dir=str(tmp_path))
        body = "\n\n".join(
            [
                "## Executive Summary\nAll checks passed.",
                "## What Happened (Timeline)\n- Step 1 completed.",
                "## Evidence\n- exit_code=0",
                "## Likely Root Cause\n- N/A",
                "## Impact\n- None",
                "## Recommended Actions (Next 15 Minutes)\n1. No action.",
                "## Follow-up Prevention\n- Keep current checks.",
            ]
        )
        result = tool.forward(
            process_name="python clean_success.py",
            status="SUCCESS",
            title="Success",
            body=body,
        )
        created_path = result.split("Report written:", 1)[1].strip()
        text = pathlib.Path(created_path).read_text(encoding="utf-8")
        assert "All checks passed." in text
        assert "## Follow-up Prevention" in text
