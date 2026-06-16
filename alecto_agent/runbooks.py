"""Local runbook loading and matching."""

from __future__ import annotations

import re
from importlib import resources
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Runbook:
    """A small local RCA hint matched against events and evidence."""

    name: str
    path: str
    event_types: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    process_names: list[str] = field(default_factory=list)
    exit_codes: list[int] = field(default_factory=list)
    backend_failures: list[str] = field(default_factory=list)
    body: str = ""

    def matches(self, context: dict[str, Any]) -> bool:
        events = {str(e.get("event_type", "")).upper() for e in context.get("events", [])}
        command = str(context.get("command", "")).lower()
        exit_code = context.get("exit_code")
        text = str(context.get("search_text", context.get("text", "")))
        backend_failure = str(context.get("backend_failure", "")).lower()

        if self.event_types and events.intersection({e.upper() for e in self.event_types}):
            return True
        if self.exit_codes and exit_code in self.exit_codes:
            return True
        if self.process_names and any(name.lower() in command for name in self.process_names):
            return True
        if self.backend_failures and any(item.lower() in backend_failure for item in self.backend_failures):
            return True
        for pattern in self.keywords:
            if re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE):
                return True
        return False


def _parse_list(value: str) -> list[str]:
    value = value.strip()
    if not value:
        return []
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]
    return [part.strip().strip("'\"") for part in value.split(",") if part.strip()]


def _parse_runbook(path: Path) -> Runbook:
    text = path.read_text(encoding="utf-8")
    metadata: dict[str, str] = {}
    body = text
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            _, raw_meta, body = parts
            for line in raw_meta.splitlines():
                if ":" not in line:
                    continue
                key, value = line.split(":", 1)
                metadata[key.strip()] = value.strip()

    return Runbook(
        name=metadata.get("name") or path.stem.replace("_", " ").title(),
        path=str(path),
        event_types=_parse_list(metadata.get("event_types", "")),
        keywords=_parse_list(metadata.get("keywords", "")),
        process_names=_parse_list(metadata.get("process_names", "")),
        exit_codes=[int(v) for v in _parse_list(metadata.get("exit_codes", "")) if v.lstrip("-").isdigit()],
        backend_failures=_parse_list(metadata.get("backend_failures", "")),
        body=body.strip(),
    )


def load_runbooks(runbooks_dir: str | Path = "runbooks") -> list[Runbook]:
    root = Path(runbooks_dir)
    runbooks: list[Runbook] = []
    local_names: set[str] = set()
    if root.exists():
        paths = sorted(list(root.glob("*.md")) + list(root.glob("*.yaml")) + list(root.glob("*.yml")))
        local_names = {path.name for path in paths}
        runbooks.extend(_parse_runbook(path) for path in paths if path.is_file())

    package_root = resources.files("alecto_agent").joinpath("default_runbooks")
    for resource in sorted(package_root.iterdir(), key=lambda item: item.name):
        if resource.name.endswith((".md", ".yaml", ".yml")) and resource.name not in local_names:
            with resources.as_file(resource) as path:
                runbooks.append(_parse_runbook(path))

    return runbooks


def match_runbooks(runbooks: list[Runbook], context: dict[str, Any]) -> list[Runbook]:
    return [runbook for runbook in runbooks if runbook.matches(context)]

