"""Structured evidence capture for monitor runs."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def make_evidence_id(run_id: str, evidence_type: str, sequence: int, payload: Any) -> str:
    """Return a stable short ID for evidence written in a deterministic order."""
    raw = f"{run_id}|{sequence}|{evidence_type}|{_canonical_json(payload)}"
    return "ev_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@dataclass
class EvidenceRecord:
    """One timestamped fact used by the RCA investigator."""

    id: str
    run_id: str
    sequence: int
    evidence_type: str
    summary: str
    payload: dict[str, Any] = field(default_factory=dict)
    source: str = "monitor"
    severity: str | None = None
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, default=str)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvidenceRecord":
        return cls(**data)


class EvidenceWriter:
    """Append-only JSONL evidence writer under reports/<run_id>/."""

    def __init__(self, reports_dir: str | Path, run_id: str):
        self.reports_dir = Path(reports_dir)
        self.run_id = run_id
        self.run_dir = self.reports_dir / run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / "evidence.jsonl"
        self.records: list[EvidenceRecord] = []

    def add(
        self,
        evidence_type: str,
        summary: str,
        payload: dict[str, Any] | None = None,
        *,
        source: str = "monitor",
        severity: str | None = None,
        timestamp: float | None = None,
    ) -> EvidenceRecord:
        sequence = len(self.records) + 1
        payload = payload or {}
        evidence_id = make_evidence_id(self.run_id, evidence_type, sequence, payload)
        record = EvidenceRecord(
            id=evidence_id,
            run_id=self.run_id,
            sequence=sequence,
            evidence_type=evidence_type,
            summary=summary,
            payload=payload,
            source=source,
            severity=severity,
            timestamp=time.time() if timestamp is None else timestamp,
        )
        self.records.append(record)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(record.to_json() + "\n")
        return record


def load_evidence(path: str | Path) -> list[EvidenceRecord]:
    evidence_path = Path(path)
    if not evidence_path.exists():
        return []
    records: list[EvidenceRecord] = []
    for line in evidence_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(EvidenceRecord.from_dict(json.loads(line)))
    return records

