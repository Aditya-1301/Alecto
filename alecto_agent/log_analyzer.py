"""Smart log file analysis for the process monitor.

Balances tailing (short deltas â†’ send everything) vs. parsing (long/repetitive
logs â†’ extract structured summary) so the LLM receives a concise, high-signal
view of what happened since the last poll.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

# â”€â”€ Thresholds â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

# If the delta since last poll is below this many lines, send it in full.
SHORT_LOG_THRESHOLD = 500

# Context lines around ERROR/WARNING hits.
CONTEXT_LINES = 2

# â”€â”€ Regex patterns â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

_LEVEL_RE = re.compile(
    r"\b(ERROR|CRITICAL|FATAL|EXCEPTION|FAIL(?:ED)?|WARN(?:ING)?)\b",
    re.IGNORECASE,
)

_TRACEBACK_START_RE = re.compile(r"^Traceback \(most recent call last\):", re.MULTILINE)

# pytest / unittest summary lines
_PYTEST_SUMMARY_RE = re.compile(
    r"(?P<passed>\d+)\s+passed"
    r"(?:,\s*(?P<failed>\d+)\s+failed)?"
    r"(?:,\s*(?P<skipped>\d+)\s+skipped)?",
    re.IGNORECASE,
)

_UNITTEST_SUMMARY_RE = re.compile(
    r"Ran\s+(?P<total>\d+)\s+tests?.*?"
    r"(?:failures=(?P<failures>\d+))?"
    r"(?:.*?errors=(?P<errors>\d+))?",
    re.IGNORECASE | re.DOTALL,
)

# Numeric metrics (loss, accuracy, throughput, etc.)
_METRIC_RE = re.compile(
    r"\b(?P<name>loss|accuracy|acc|f1|precision|recall|lr|learning[_\s]rate|"
    r"throughput|tok/s|tokens?/s|samples?/s|epoch|step)"
    r"[\s:=]+(?P<value>[\d]+\.[\d]+(?:e[+-]?\d+)?|\d+)",
    re.IGNORECASE,
)

# Progress: "Epoch 3/10", "Step 150/1000", "45%", "[=====>    ] 67%", "Phase 2 of 5"
_PROGRESS_EPOCH_RE = re.compile(
    r"(?:epoch|step|iteration|batch|phase)\s*[:\s]*(?P<current>\d+)\s*/\s*(?P<total>\d+)",
    re.IGNORECASE,
)
_PROGRESS_PCT_RE = re.compile(r"(?P<pct>\d{1,3})(?:\.\d+)?%")
_PROGRESS_OF_RE = re.compile(
    r"(?:phase|stage|part)\s+(?P<current>\d+)\s+of\s+(?P<total>\d+)",
    re.IGNORECASE,
)

# Exit code
_EXIT_CODE_RE = re.compile(r"exit\s*(?:code|status)[:\s]*(?P<code>-?\d+)", re.IGNORECASE)


# â”€â”€ Data structures â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

@dataclass
class ProgressInfo:
    """Extracted progress indicator, if any."""
    current: int = 0
    total: int = 0
    pct: float = 0.0  # 0-100

    @property
    def has_progress(self) -> bool:
        return self.total > 0 or self.pct > 0


@dataclass
class LogSummary:
    """Structured summary of a log delta."""
    # Raw delta (only populated when short enough)
    raw_lines: list[str] = field(default_factory=list)
    is_short: bool = True  # if True, raw_lines has the full delta

    # Extracted signals
    error_lines: list[str] = field(default_factory=list)
    error_count: int = 0
    warning_lines: list[str] = field(default_factory=list)
    warning_count: int = 0
    tracebacks: list[str] = field(default_factory=list)

    # Test results
    test_passes: int = 0
    test_failures: int = 0
    test_skipped: int = 0

    # Numeric metrics (name â†’ last value)
    metrics: dict[str, float] = field(default_factory=dict)

    # Progress
    progress: ProgressInfo = field(default_factory=ProgressInfo)

    # Exit code from log text
    exit_code: int | None = None

    # Keyword hits (user-specified watch words)
    keyword_hits: list[str] = field(default_factory=list)

    # Total lines in this delta
    total_lines: int = 0

    def for_llm(self) -> str:
        """Render a compact text representation suitable for LLM context."""
        parts: list[str] = []

        if self.is_short and self.raw_lines:
            parts.append("=== Full log delta ===")
            parts.extend(self.raw_lines[-SHORT_LOG_THRESHOLD:])
        else:
            parts.append(f"=== Log summary ({self.total_lines} lines) ===")

            if self.error_lines:
                parts.append(f"\n--- Errors ({self.error_count}) ---")
                for line in self.error_lines[:20]:
                    parts.append(line)
            if self.warning_lines:
                parts.append(f"\n--- Warnings ({self.warning_count}) ---")
                for line in self.warning_lines[:10]:
                    parts.append(line)
            if self.tracebacks:
                parts.append(f"\n--- Tracebacks ({len(self.tracebacks)}) ---")
                for tb in self.tracebacks[:3]:
                    parts.append(tb)

        if self.test_passes or self.test_failures:
            parts.append(f"\nTests: {self.test_passes} passed, {self.test_failures} failed, {self.test_skipped} skipped")

        if self.metrics:
            parts.append("\nMetrics:")
            for name, value in self.metrics.items():
                parts.append(f"  {name}: {value}")

        if self.progress.has_progress:
            p = self.progress
            if p.total > 0:
                parts.append(f"\nProgress: {p.current}/{p.total} ({p.pct:.1f}%)")
            else:
                parts.append(f"\nProgress: {p.pct:.1f}%")

        if self.keyword_hits:
            parts.append(f"\nKeyword hits: {'; '.join(self.keyword_hits[:20])}")

        return "\n".join(parts)


# â”€â”€ Analyzer â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class LogAnalyzer:
    """Stateful log analyzer that tracks file position between polls.

    Usage::

        la = LogAnalyzer(paths=["output.log"], watch_keywords=["CUDA", "OOM"])
        summary = la.poll()   # reads new lines since last poll
    """

    def __init__(
        self,
        paths: list[str] | None = None,
        watch_keywords: list[str] | None = None,
    ):
        self.paths = [Path(p) for p in (paths or [])]
        self.watch_keywords = [kw.lower() for kw in (watch_keywords or [])]
        # Track file positions: {path: last_byte_offset}
        self._offsets: dict[Path, int] = {}

    def add_lines(self, lines: list[str]) -> LogSummary:
        """Analyze an in-memory list of log lines (e.g. from subprocess stdout)."""
        return self._analyze(lines)

    def poll(self) -> LogSummary:
        """Read new content from all watched files and return a combined summary."""
        all_lines: list[str] = []
        for path in self.paths:
            all_lines.extend(self._read_delta(path))
        return self._analyze(all_lines)

    # â”€â”€ File reading â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def _read_delta(self, path: Path) -> list[str]:
        """Read new lines from *path* since last call."""
        try:
            size = path.stat().st_size
        except OSError:
            return []

        offset = self._offsets.get(path, 0)

        # File was truncated / rotated
        if size < offset:
            offset = 0

        if size == offset:
            return []

        lines: list[str] = []
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                f.seek(offset)
                lines = f.readlines()
                self._offsets[path] = f.tell()
        except OSError:
            pass
        return lines

    # â”€â”€ Core analysis â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def _analyze(self, lines: list[str]) -> LogSummary:
        summary = LogSummary(total_lines=len(lines))

        if len(lines) <= SHORT_LOG_THRESHOLD:
            summary.is_short = True
            summary.raw_lines = lines
        else:
            summary.is_short = False

        # Always extract structured signals regardless of length
        self._extract_errors_warnings(lines, summary)
        self._extract_tracebacks(lines, summary)
        self._extract_test_results(lines, summary)
        self._extract_metrics(lines, summary)
        self._extract_progress(lines, summary)
        self._extract_exit_code(lines, summary)
        self._extract_keywords(lines, summary)

        return summary

    def _extract_errors_warnings(self, lines: list[str], summary: LogSummary) -> None:
        for i, line in enumerate(lines):
            match = _LEVEL_RE.search(line)
            if not match:
                continue
            level = match.group(1).upper()
            # Grab context window
            start = max(0, i - CONTEXT_LINES)
            end = min(len(lines), i + CONTEXT_LINES + 1)
            context_block = "".join(lines[start:end]).rstrip()

            if level in ("ERROR", "CRITICAL", "FATAL", "EXCEPTION", "FAIL", "FAILED"):
                summary.error_lines.append(context_block)
                summary.error_count += 1
            elif level in ("WARN", "WARNING"):
                summary.warning_lines.append(context_block)
                summary.warning_count += 1

    def _extract_tracebacks(self, lines: list[str], summary: LogSummary) -> None:
        text = "".join(lines)
        for match in _TRACEBACK_START_RE.finditer(text):
            # Grab up to 30 lines after the Traceback header
            start = match.start()
            remaining = text[start:]
            tb_lines = remaining.split("\n")[:30]
            summary.tracebacks.append("\n".join(tb_lines))

    def _extract_test_results(self, lines: list[str], summary: LogSummary) -> None:
        text = "".join(lines)

        # pytest style
        m = _PYTEST_SUMMARY_RE.search(text)
        if m:
            summary.test_passes = int(m.group("passed") or 0)
            summary.test_failures = int(m.group("failed") or 0)
            summary.test_skipped = int(m.group("skipped") or 0)
            return

        # unittest style
        m = _UNITTEST_SUMMARY_RE.search(text)
        if m:
            total = int(m.group("total") or 0)
            failures = int(m.group("failures") or 0)
            errors = int(m.group("errors") or 0)
            summary.test_failures = failures + errors
            summary.test_passes = total - summary.test_failures
            return

    def _extract_metrics(self, lines: list[str], summary: LogSummary) -> None:
        for line in lines:
            for m in _METRIC_RE.finditer(line):
                name = m.group("name").lower().replace(" ", "_")
                try:
                    summary.metrics[name] = float(m.group("value"))
                except ValueError:
                    pass

    def _extract_progress(self, lines: list[str], summary: LogSummary) -> None:
        # Search from end (most recent progress indicator matters)
        for line in reversed(lines):
            m = _PROGRESS_EPOCH_RE.search(line)
            if m:
                current = int(m.group("current"))
                total = int(m.group("total"))
                summary.progress = ProgressInfo(
                    current=current,
                    total=total,
                    pct=(current / total * 100) if total > 0 else 0,
                )
                return

            m = _PROGRESS_OF_RE.search(line)
            if m:
                current = int(m.group("current"))
                total = int(m.group("total"))
                summary.progress = ProgressInfo(
                    current=current,
                    total=total,
                    pct=(current / total * 100) if total > 0 else 0,
                )
                return

            m = _PROGRESS_PCT_RE.search(line)
            if m:
                pct = float(m.group("pct"))
                if 0 <= pct <= 100:
                    summary.progress = ProgressInfo(pct=pct)
                    return

    def _extract_exit_code(self, lines: list[str], summary: LogSummary) -> None:
        for line in reversed(lines):
            m = _EXIT_CODE_RE.search(line)
            if m:
                summary.exit_code = int(m.group("code"))
                return

    def _extract_keywords(self, lines: list[str], summary: LogSummary) -> None:
        if not self.watch_keywords:
            return
        for line in lines:
            lower = line.lower()
            for kw in self.watch_keywords:
                if kw in lower:
                    summary.keyword_hits.append(line.rstrip())
                    break  # one hit per line is enough

