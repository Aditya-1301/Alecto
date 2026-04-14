"""Structured markdown report writer.

Writes per-process reports under ``reports/<process_name>/`` with naming
convention ``{process}_{timestamp}_{STATUS}.md``.
"""

from __future__ import annotations

import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from smolagents import Tool


def _sanitize_name(name: str) -> str:
    """Turn a process command into a safe directory/file name."""
    name = name.strip()
    # Keep first meaningful token (binary name)
    name = name.split()[0] if name else "unknown"
    name = Path(name).stem
    name = re.sub(r"[^\w\-.]", "_", name)
    return name[:80] or "process"


class ReportWriterTool(Tool):
    name = "write_report"
    description = (
        "Write a structured Markdown report for a monitored process event. "
        "Reports are written to the reports directory, one subfolder per process."
    )
    inputs = {
        "process_name": {
            "type": "string",
            "description": "Process command or label (e.g. 'python train.py')",
        },
        "status": {
            "type": "string",
            "description": "Event status: SUCCESS | PARTIAL | WARNING | CRITICAL | INFO",
        },
        "title": {
            "type": "string",
            "description": "Report title (e.g. 'Training Run Completed')",
        },
        "body": {
            "type": "string",
            "description": "Full markdown body of the report",
        },
    }
    output_type = "string"

    def __init__(self, reports_dir: str = "reports", **kwargs):
        super().__init__(**kwargs)
        self._reports_dir = Path(reports_dir)

    def forward(
        self,
        process_name: str,
        status: str,
        title: str,
        body: str,
    ) -> str:
        now = datetime.now(timezone.utc)
        ts = now.strftime("%Y%m%d_%H%M%S")
        safe_name = _sanitize_name(process_name)
        status_upper = status.strip().upper()

        if status_upper not in ("SUCCESS", "PARTIAL", "WARNING", "CRITICAL", "INFO"):
            status_upper = "INFO"

        # Create directory
        proc_dir = self._reports_dir / safe_name
        proc_dir.mkdir(parents=True, exist_ok=True)

        filename = f"{safe_name}_{ts}_{status_upper}.md"
        filepath = proc_dir / filename

        # Build report
        header = self._build_header(title, process_name, status_upper, now)
        content = f"{header}\n\n{body}\n"

        filepath.write_text(content, encoding="utf-8")
        return f"Report written: {filepath}"

    def _build_header(
        self,
        title: str,
        process_name: str,
        status: str,
        timestamp: datetime,
    ) -> str:
        emoji = {
            "SUCCESS": "✅",
            "PARTIAL": "⚠️",
            "WARNING": "🟡",
            "CRITICAL": "🔴",
            "INFO": "ℹ️",
        }.get(status, "📝")

        return (
            f"# {emoji} {title}\n\n"
            f"| Field | Value |\n"
            f"|-------|-------|\n"
            f"| Process | `{process_name}` |\n"
            f"| Status | **{status}** |\n"
            f"| Timestamp | {timestamp.isoformat()} |\n"
        )
