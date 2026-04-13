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
            with open(resolved, "r", encoding="utf-8", errors="replace") as f:
                content = f.read(MAX_READ_BYTES)
            if len(content) == MAX_READ_BYTES:
                content += "\n... (truncated)"
            return content
        except Exception as e:
            return f"Error reading file: {e}"
