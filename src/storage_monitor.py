"""Disk-usage monitoring with threshold and rate-of-change tracking."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field


@dataclass
class StorageState:
    """Snapshot of disk-usage metrics for one poll cycle."""
    path: str
    total_bytes: int = 0
    used_bytes: int = 0
    free_bytes: int = 0
    usage_pct: float = 0.0
    write_rate_bytes_s: float = 0.0
    time_to_full_s: float | None = None  # None = not calculable


class StorageMonitor:
    """Track disk usage for watched paths with threshold + rate alerting.

    Usage::

        sm = StorageMonitor(paths=["/data", "/checkpoints"], threshold_pct=90)
        state = sm.poll()          # call every N seconds
        state.usage_pct            # 87.3
        state.write_rate_bytes_s   # bytes/second since last poll
        state.time_to_full_s       # seconds until disk full at current rate
    """

    def __init__(
        self,
        paths: list[str] | None = None,
        threshold_pct: float = 90.0,
        time_to_full_alert_s: float = 3600.0,
    ):
        self.paths = paths or ["."]
        self.threshold_pct = threshold_pct
        self.time_to_full_alert_s = time_to_full_alert_s

        # Per-path history for rate computation:  {path: [(timestamp, used_bytes), ...]}
        self._history: dict[str, list[tuple[float, int]]] = {}

    def poll(self) -> list[StorageState]:
        """Check all watched paths and return a StorageState per path."""
        now = time.monotonic()
        results = []
        for path in self.paths:
            results.append(self._poll_path(path, now))
        return results

    def poll_worst(self) -> StorageState:
        """Return the StorageState with the highest usage percentage."""
        states = self.poll()
        return max(states, key=lambda s: s.usage_pct)

    # ── Internals ─────────────────────────────────────────────────────────

    def _poll_path(self, path: str, now: float) -> StorageState:
        try:
            stat = os.statvfs(path) if hasattr(os, "statvfs") else None
        except (OSError, AttributeError):
            stat = None

        # Windows: os.statvfs doesn't exist; use shutil.disk_usage
        if stat is None:
            import shutil
            try:
                du = shutil.disk_usage(path)
                total, used, free = du.total, du.used, du.free
            except (OSError, FileNotFoundError):
                return StorageState(path=path)
        else:
            total = stat.f_frsize * stat.f_blocks
            free = stat.f_frsize * stat.f_bavail
            used = total - free

        usage_pct = (used / total * 100) if total > 0 else 0.0

        # Rate computation
        history = self._history.setdefault(path, [])
        write_rate = 0.0
        time_to_full: float | None = None

        if history:
            prev_time, prev_used = history[-1]
            dt = now - prev_time
            if dt > 0:
                delta_bytes = used - prev_used
                write_rate = max(delta_bytes / dt, 0.0)  # clamp negative (deletion)
                if write_rate > 0 and free > 0:
                    time_to_full = free / write_rate

        history.append((now, used))
        # Keep only last 60 samples to bound memory
        if len(history) > 60:
            self._history[path] = history[-60:]

        return StorageState(
            path=path,
            total_bytes=total,
            used_bytes=used,
            free_bytes=free,
            usage_pct=usage_pct,
            write_rate_bytes_s=write_rate,
            time_to_full_s=time_to_full,
        )

    # ── Convenience ───────────────────────────────────────────────────────

    def get_largest_files(self, path: str, top_n: int = 10) -> list[tuple[str, int]]:
        """Walk *path* and return the top-N largest files as (filepath, size) pairs."""
        files: list[tuple[str, int]] = []
        try:
            for dirpath, _dirs, filenames in os.walk(path):
                for f in filenames:
                    fp = os.path.join(dirpath, f)
                    try:
                        files.append((fp, os.path.getsize(fp)))
                    except OSError:
                        continue
        except OSError:
            pass
        files.sort(key=lambda x: x[1], reverse=True)
        return files[:top_n]
