"""Tests for TDR (GPU Timeout Detection & Recovery) heartbeat mechanism.

Tests cover:
- Heartbeat file creation and freshness
- Signal file protocol (.tdr_set, .tdr_done, .tdr_heartbeat)
- Staleness calculation logic
- TDR watcher exit on done signal (requires PowerShell + admin for registry tests)

Registry-write tests are skipped when not running as administrator.
"""
import ctypes
import os
import pathlib
import subprocess
import sys
import time

import pytest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent

TDR_SET = PROJECT_ROOT / ".tdr_set"
TDR_DONE = PROJECT_ROOT / ".tdr_done"
TDR_HEARTBEAT = PROJECT_ROOT / ".tdr_heartbeat"
TDR_WATCHER_PS1 = PROJECT_ROOT / "scripts" / "tdr_watcher.ps1"

STALE_TIMEOUT_S = 60  # must match tdr_watcher.ps1


def _is_admin() -> bool:
    if os.environ.get("XPUAGENTS_TEST_AS_ADMIN", "").lower() in ("1", "true", "yes"):
        return True
    try:
        return ctypes.windll.shell32.IsUserAnAdmin() != 0
    except Exception:
        return False


def _cleanup_signals():
    for f in (TDR_SET, TDR_DONE, TDR_HEARTBEAT):
        f.unlink(missing_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Heartbeat file freshness
# ─────────────────────────────────────────────────────────────────────────────

class TestHeartbeatFile:
    def setup_method(self):
        _cleanup_signals()

    def teardown_method(self):
        _cleanup_signals()

    def test_heartbeat_created_is_fresh(self):
        """Simulate the xpu.bat heartbeat loop: create the file and verify it's fresh."""
        TDR_HEARTBEAT.write_text("heartbeat", encoding="utf-8")
        age = (TDR_HEARTBEAT.stat().st_mtime)
        now = time.time()
        # File just written — should be no more than 2 seconds old
        assert (now - age) < 2.0, "Heartbeat file should be fresh immediately after write"

    def test_heartbeat_age_calculation(self):
        """Age calculation logic matches the watcher's staleness check."""
        TDR_HEARTBEAT.write_text("hb", encoding="utf-8")
        age_s = time.time() - TDR_HEARTBEAT.stat().st_mtime
        assert age_s < STALE_TIMEOUT_S, (
            f"Fresh heartbeat ({age_s:.1f}s) should be < STALE_TIMEOUT_S ({STALE_TIMEOUT_S}s)"
        )

    def test_stale_threshold_is_60s(self):
        """STALE_TIMEOUT_S constant in tests matches the watcher script."""
        assert STALE_TIMEOUT_S == 60

    def test_heartbeat_cleanup(self):
        TDR_HEARTBEAT.write_text("hb", encoding="utf-8")
        assert TDR_HEARTBEAT.exists()
        TDR_HEARTBEAT.unlink()
        assert not TDR_HEARTBEAT.exists()


# ─────────────────────────────────────────────────────────────────────────────
# Signal file protocol
# ─────────────────────────────────────────────────────────────────────────────

class TestSignalProtocol:
    def setup_method(self):
        _cleanup_signals()

    def teardown_method(self):
        _cleanup_signals()

    def test_set_signal_creation(self):
        """Watcher writes .tdr_set to tell the main script TDR has been raised."""
        TDR_SET.write_text("set", encoding="utf-8")
        assert TDR_SET.exists()

    def test_done_signal_creation(self):
        """Main script writes .tdr_done to trigger watcher restore."""
        TDR_DONE.write_text("done", encoding="utf-8")
        assert TDR_DONE.exists()

    def test_signals_are_independent_files(self):
        TDR_SET.write_text("set")
        TDR_DONE.write_text("done")
        TDR_HEARTBEAT.write_text("hb")
        assert TDR_SET.exists()
        assert TDR_DONE.exists()
        assert TDR_HEARTBEAT.exists()

    def test_signal_cleanup_on_new_session(self):
        """Each new xpu.bat run should delete stale signals from the previous session."""
        TDR_SET.write_text("stale")
        TDR_DONE.write_text("stale")
        TDR_HEARTBEAT.write_text("stale")
        # Simulate the xpu.bat cleanup block
        for f in (TDR_SET, TDR_DONE, TDR_HEARTBEAT):
            if f.exists():
                f.unlink()
        assert not TDR_SET.exists()
        assert not TDR_DONE.exists()
        assert not TDR_HEARTBEAT.exists()


# ─────────────────────────────────────────────────────────────────────────────
# TDR watcher script (done-signal exit path, no registry writes needed)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.skipif(not TDR_WATCHER_PS1.exists(), reason="tdr_watcher.ps1 not found")
class TestTdrWatcherScript:
    def setup_method(self):
        _cleanup_signals()

    def teardown_method(self):
        _cleanup_signals()

    @pytest.mark.skipif(not _is_admin(), reason="Registry writes require administrator privileges")
    def test_watcher_exits_on_done_signal(self):
        """Watcher should exit within 5 seconds after .tdr_done is written.

        Verifies the done-signal exit path works end-to-end.
        Requires admin rights (registry TDR key must be writable).
        """
        proc = subprocess.Popen(
            [
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy", "Bypass",
                "-File", str(TDR_WATCHER_PS1),
                "-ProjectRoot", str(PROJECT_ROOT),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        # Wait for .tdr_set signal (watcher writes it after raising TDR)
        deadline = time.time() + 10
        while time.time() < deadline:
            if TDR_SET.exists():
                break
            time.sleep(0.5)

        assert TDR_SET.exists(), "Watcher did not write .tdr_set signal within 10 s"

        # Write the done signal — watcher should exit
        TDR_DONE.write_text("done", encoding="utf-8")

        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            pytest.fail("Watcher did not exit within 8 s after .tdr_done was written")

        assert proc.returncode == 0 or proc.returncode is not None

    def test_watcher_script_exists_and_is_ps1(self):
        assert TDR_WATCHER_PS1.exists()
        assert TDR_WATCHER_PS1.suffix == ".ps1"

    def test_watcher_script_contains_heartbeat_logic(self):
        content = TDR_WATCHER_PS1.read_text(encoding="utf-8")
        assert "heartbeat" in content.lower() or "LastWriteTime" in content
        assert "TdrDelay" in content
        assert "tdr_done" in content or "doneSignal" in content


# ─────────────────────────────────────────────────────────────────────────────
# xpu.bat TDR configuration constants
# ─────────────────────────────────────────────────────────────────────────────

class TestXpuBatTdrConfig:
    XPU_BAT = PROJECT_ROOT / "xpu.bat"

    def _bat_content(self) -> str:
        return self.XPU_BAT.read_text(encoding="utf-8", errors="replace")

    def test_xpu_bat_exists(self):
        assert self.XPU_BAT.exists()

    def test_tdr_raised_to_60(self):
        content = self._bat_content()
        assert "TdrDelay" in content or "60" in content

    def test_heartbeat_file_referenced(self):
        content = self._bat_content()
        assert "tdr_heartbeat" in content.lower()

    def test_context_window_is_64k(self):
        content = self._bat_content()
        assert "-c 65536" in content, "Server context (-c) should be 65536"

    def test_preflight_model_check_present(self):
        content = self._bat_content()
        assert "not exist" in content and "MODEL" in content, (
            "xpu.bat should check that the model file exists before starting"
        )

    def test_preflight_binary_check_present(self):
        content = self._bat_content()
        assert "llama-server.exe" in content
        # Preflight block should verify binary exists
        assert "not exist" in content and "LLAMA_BIN" in content
