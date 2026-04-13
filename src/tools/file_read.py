"""File read tool with path sandboxing."""

import os
from pathlib import Path

from smolagents import Tool

# Derive allowed roots from the project directory (portable)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ALLOWED_ROOTS = [
    os.path.normpath(_PROJECT_ROOT / "data"),
    os.path.normpath(_PROJECT_ROOT / "src"),
    os.path.normpath(_PROJECT_ROOT / "sandbox"),
]

MAX_READ_BYTES = 50_000


class FileReadTool(Tool):
    name = "read_file"
    description = (
        "Read the contents of a local file. "
        "Only files under the project data/ and src/ directories are accessible."
    )
    inputs = {"path": {"type": "string", "description": "Absolute or relative path to the file"}}
    output_type = "string"

    def forward(self, path: str) -> str:
        resolved = os.path.normpath(os.path.abspath(path))

        # Sandbox check — resolved path must be under an allowed root
        if not any(resolved.startswith(root) for root in ALLOWED_ROOTS):
            return f"BLOCKED: Path is outside allowed directories."

        if not os.path.isfile(resolved):
            return f"File not found: {resolved}"

        try:
            file_size = os.path.getsize(resolved)
            if file_size <= MAX_READ_BYTES:
                with open(resolved, "r", encoding="utf-8", errors="replace") as f:
                    return f.read(MAX_READ_BYTES)
            # Large file: read head and tail in binary mode for safe seeking
            half = MAX_READ_BYTES // 2
            with open(resolved, "rb") as f:
                head = f.read(half).decode("utf-8", errors="replace")
                f.seek(max(0, file_size - half))
                tail = f.read(half).decode("utf-8", errors="replace")
            skipped = file_size - MAX_READ_BYTES
            return head + f"\n\n... [TRUNCATED ~{skipped} bytes] ...\n\n" + tail
        except Exception as e:
            return f"Error reading file: {e}"
