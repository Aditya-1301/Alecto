"""Sandbox tools — file CRUD and script execution within a sandboxed directory.

The sandbox is at d:\\XPU_Agents\\sandbox\\. Agents can freely create, read,
delete, and execute files inside it. All paths are resolved and validated
to prevent escaping the sandbox root.
"""

import os
import subprocess
import pathlib

from smolagents import Tool

SANDBOX_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent / "sandbox"
MAX_WRITE_BYTES = 100_000
EXECUTE_TIMEOUT = 30


def _resolve_sandbox_path(filename: str) -> pathlib.Path | None:
    """Resolve a filename to a safe path inside the sandbox. Returns None if it escapes."""
    SANDBOX_ROOT.mkdir(parents=True, exist_ok=True)
    # Reject absolute paths and obvious traversal
    if os.path.isabs(filename):
        return None
    resolved = (SANDBOX_ROOT / filename).resolve()
    if not str(resolved).startswith(str(SANDBOX_ROOT.resolve())):
        return None
    return resolved


class SandboxWriteTool(Tool):
    name = "sandbox_write"
    description = (
        "Create or overwrite a file in the agent sandbox directory. "
        "Use for saving scripts, notes, data, or any generated output. "
        "Subdirectories are created automatically.\n"
        "Example call:\n"
        '{"filename": "test.py", "content": "print(\'Hello World\')"}'
    )
    inputs = {
        "filename": {"type": "string", "description": "File path relative to sandbox/ (e.g. 'report.txt' or 'scripts/check.py')"},
        "content": {"type": "string", "description": "Text content to write to the file"},
    }
    output_type = "string"

    def forward(self, filename: str, content: str) -> str:
        path = _resolve_sandbox_path(filename)
        if path is None:
            return "BLOCKED: Path escapes sandbox directory."
        if len(content) > MAX_WRITE_BYTES:
            return f"BLOCKED: Content exceeds {MAX_WRITE_BYTES} byte limit."
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"Written {len(content)} bytes to sandbox/{filename}"


class SandboxDeleteTool(Tool):
    name = "sandbox_delete"
    description = "Delete a file from the agent sandbox directory.\nExample call:\n{\"filename\": \"test.py\"}"
    inputs = {
        "filename": {"type": "string", "description": "File path relative to sandbox/"},
    }
    output_type = "string"

    def forward(self, filename: str) -> str:
        path = _resolve_sandbox_path(filename)
        if path is None:
            return "BLOCKED: Path escapes sandbox directory."
        if not path.is_file():
            return f"File not found: sandbox/{filename}"
        path.unlink()
        return f"Deleted sandbox/{filename}"


class SandboxExecuteTool(Tool):
    name = "sandbox_run_script"
    description = (
        "Execute a Python (.py) or PowerShell (.ps1) script from the sandbox. "
        "The script must already exist (use sandbox_write first). "
        "Returns stdout. Timeout: 30 seconds.\n"
        "Example call:\n"
        '{"filename": "test.py"}'
    )
    inputs = {
        "filename": {"type": "string", "description": "Script file to execute (.py or .ps1)"},
    }
    output_type = "string"

    def forward(self, filename: str) -> str:
        path = _resolve_sandbox_path(filename)
        if path is None:
            return "BLOCKED: Path escapes sandbox directory."

        ext = path.suffix.lower()
        if ext not in (".py", ".ps1", ".bat", ".cmd"):
            return f"BLOCKED: Unsupported script type '{ext}'. Use .py, .ps1, or .bat."

        if not path.is_file():
            return f"File not found: sandbox/{filename}"

        if ext == ".py":
            # Syntax check first
            syntax_check = subprocess.run(
                ["python", "-m", "py_compile", str(path)],
                capture_output=True,
                text=True,
                cwd=str(SANDBOX_ROOT)
            )
            if syntax_check.returncode != 0:
                return f"SyntaxError before execution:\n{syntax_check.stderr.strip()}"
            cmd = ["python", str(path)]
        elif ext == ".ps1":
            cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(path)]
        elif ext in (".bat", ".cmd"):
            cmd = ["cmd", "/c", str(path)]
        else:
            return f"BLOCKED: Unsupported script type '{ext}'. Use .py, .ps1, or .bat."  # unreachable (caught above)

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=EXECUTE_TIMEOUT,
                cwd=str(SANDBOX_ROOT),
            )
            output = result.stdout.strip()
            if len(output) > 4000:
                output = output[:2000] + f"\n\n... [TRUNCATED {len(output) - 4000} chars] ...\n\n" + output[-2000:]

            error = result.stderr.strip()
            if result.returncode != 0:
                if len(error) > 4000:
                    error = error[:2000] + f"\n\n... [TRUNCATED {len(error) - 4000} chars] ...\n\n" + error[-2000:]
                return f"Exit code {result.returncode}\n{error}" if error else f"Exit code {result.returncode}"
            return output if output else "(no output)"
        except subprocess.TimeoutExpired:
            return f"TIMEOUT: Script exceeded {EXECUTE_TIMEOUT}s limit."
