"""Shell command tool with strict allowlist safety guardrails.

Automatically adapts to the host OS:
  - Windows: runs commands via PowerShell
  - Linux/macOS: runs commands via bash
"""

import re
import subprocess
import sys

from smolagents import Tool

_IS_WINDOWS = sys.platform == "win32"

# ── PowerShell allowlist (Windows) ────────────────────────────────────────────
ALLOWED_COMMANDS_WINDOWS = {
    "systeminfo",
    "get-process",
    "get-service",
    "ipconfig",
    "dir",
    "type",
    "tasklist",
    "get-netadapter",
    "get-volume",
    "get-date",
    "hostname",
    "whoami",
    "get-computerinfo",
    "get-childitem",
    "get-content",
    "get-disk",
    "get-psdrive",
    "ping",
    "nslookup",
    "tracert",
    "netstat",
    "get-eventlog",
    "get-wmiobject",
    "get-ciminstance",
    "get-localuser",
    "get-localgroup",
    "get-netipaddress",
    "get-nettcpconnection",
    "get-netudpendpoint",
    "get-physicaldisk",
    "get-counter",
    "measure-object",
    "select-object",
    "where-object",
    "sort-object",
    "format-table",
    "format-list",
}

# ── Bash allowlist (Linux/macOS) ───────────────────────────────────────────────
ALLOWED_COMMANDS_LINUX = {
    "ls",
    "ll",
    "pwd",
    "hostname",
    "whoami",
    "uname",
    "uptime",
    "date",
    "cat",
    "head",
    "tail",
    "wc",
    "find",
    "grep",
    "awk",
    "sed",
    "sort",
    "uniq",
    "cut",
    "tr",
    "echo",
    "ps",
    "top",
    "htop",
    "free",
    "df",
    "du",
    "lsblk",
    "lscpu",
    "lspci",
    "lsusb",
    "lshw",
    "ifconfig",
    "ip",
    "netstat",
    "ss",
    "ping",
    "nslookup",
    "traceroute",
    "tracepath",
    "dig",
    "curl",
    "wget",
    "stat",
    "file",
    "type",
    "which",
    "env",
    "printenv",
    "id",
    "groups",
    "getent",
    "systemctl",
    "service",
    "journalctl",
    "dmesg",
    "lsof",
    "strace",
    "vmstat",
    "iostat",
    "sar",
}

# Expose the right set as the canonical name tests use
ALLOWED_COMMANDS = ALLOWED_COMMANDS_WINDOWS if _IS_WINDOWS else ALLOWED_COMMANDS_LINUX

# ── Blocked patterns (both platforms) ────────────────────────────────────────
# Windows-specific
BLOCKED_PATTERNS_WINDOWS = [
    r"\brm\b",
    r"\bdel\b",
    r"\bremove-item\b",
    r"\bformat\b(?!-)",
    r"\breg\b",
    r"\bnet\s+user\b",
    r"\binvoke-webrequest\b",
    r"\binvoke-restmethod\b",
    r"\bstart-process\b",
    r"\binvoke-expression\b",
    r"\biex\b",
    r"\bset-executionpolicy\b",
    r"\bstop-computer\b",
    r"\brestart-computer\b",
    r"\bclear-content\b",
    r"\bnew-item\b",
    r"\bset-content\b",
    r"\bout-file\b",
    r"[|;].*\b(rm|del|remove)\b",
]

# Linux-specific
BLOCKED_PATTERNS_LINUX = [
    r"\brm\b",
    r"\bmv\b",
    r"\bcp\b(?!u)",          # cp but not cpu
    r"\bchmod\b",
    r"\bchown\b",
    r"\bdd\b",
    r"\bmkfs\b",
    r"\bkill\b",
    r"\bkillall\b",
    r"\bpkill\b",
    r"\bshutdown\b",
    r"\breboot\b",
    r"\bhalt\b",
    r"\bpoweroff\b",
    r"\bsudo\b",
    r"\bsu\b",
    r"\bpasswd\b",
    r"\buseradd\b",
    r"\buserdel\b",
    r"\bchpasswd\b",
    r"\bcrontab\b",
    r"\bat\b\s",
    r"\bnohup\b",
    r"\bscreen\b",
    r"\btmux\b",
    r">\s*/",                 # redirect to absolute path
    r"\beval\b",
    r"\bexec\b",
    r"\bsource\b",
    r"\b\.\s+/",             # . /some/script (dot-source)
    r"[|;`].*\b(rm|dd|mkfs|chmod|chown)\b",
]

BLOCKED_PATTERNS = BLOCKED_PATTERNS_WINDOWS if _IS_WINDOWS else BLOCKED_PATTERNS_LINUX

TIMEOUT_SECONDS = 15

# Patterns that indicate the model wrapped the command in a powershell invocation.
# We strip these so the model can write either style and we handle it correctly.
_POWERSHELL_WRAPPER = re.compile(
    r'^powershell(?:\.exe)?\s+(?:-noprofile\s+)?(?:-noninteractive\s+)?'
    r'(?:-executionpolicy\s+\S+\s+)?(?:-(?:command|c)\s+)',
    re.IGNORECASE,
)


def _normalize_command(command: str) -> str:
    """Strip any 'powershell -Command ...' wrapper the model might add (Windows only)."""
    cmd = command.strip()
    if _IS_WINDOWS:
        m = _POWERSHELL_WRAPPER.match(cmd)
        if m:
            cmd = cmd[m.end():]
            # Strip surrounding quotes added by -Command "..."
            if (cmd.startswith('"') and cmd.endswith('"')) or \
               (cmd.startswith("'") and cmd.endswith("'")):
                cmd = cmd[1:-1]
    return cmd.strip()


def _make_description() -> str:
    if _IS_WINDOWS:
        return (
            "Run a read-only PowerShell command on the local Windows system and return its output. "
            "Pass the PowerShell expression directly — do NOT prefix with 'powershell' or 'powershell -Command'. "
            "PowerShell flags use -Parameter style, NOT cmd.exe /Switch style.\n"
            "Examples of correct usage:\n"
            "  Get-ChildItem | Select-Object Name, Length | Sort-Object Length -Descending\n"
            "  Get-ChildItem | Measure-Object | Select-Object -ExpandProperty Count\n"
            "  Get-Process | Sort-Object CPU -Descending | Select-Object -First 10\n"
            "  Get-NetTcpConnection -State Established | Measure-Object | Select-Object -ExpandProperty Count\n"
            "  systeminfo\n"
            "Calculated properties (correct syntax):\n"
            "  Select-Object -Property Name, @{Name='CPU(s)'; Expression={$_.CPU}}\n"
            "  NEVER use @{Name='Label'}={Expression} — that is invalid.\n"
            "Only read-only / monitoring commands are permitted.\n"
            "Example call:\n"
            '{"command": "Get-ChildItem | Select-Object Name, Length | Sort-Object Length -Descending"}'
        )
    else:
        return (
            "Run a read-only shell command on the local Linux/macOS system and return its output.\n"
            "Examples of correct usage:\n"
            "  ls -lah | sort -k5 -rh\n"
            "  find . -maxdepth 1 -type f | wc -l\n"
            "  ps aux --sort=-%cpu | head -10\n"
            "  df -h\n"
            "  free -m\n"
            "  ip addr show\n"
            "  cat /proc/cpuinfo | grep 'model name' | head -1\n"
            "Only read-only / monitoring commands are permitted. No rm, kill, sudo, etc.\n"
            "Example call:\n"
            '{"command": "ls -lah | sort -k5 -rh"}'
        )


def _make_input_description() -> str:
    if _IS_WINDOWS:
        return (
            "The PowerShell expression to run. "
            "Write it directly, e.g. 'Get-Process | Measure-Object | Select-Object -ExpandProperty Count'. "
            "Do NOT wrap in 'powershell -Command \"...\"'."
        )
    return "The shell command to run, e.g. 'ps aux --sort=-%cpu | head -10'."


class ShellCommandTool(Tool):
    name = "run_shell"
    description = _make_description()
    inputs = {
        "command": {
            "type": "string",
            "description": _make_input_description(),
        }
    }
    output_type = "string"

    def forward(self, command: str) -> str:
        # Strip any powershell -Command wrapper the model may have added (Windows)
        command = _normalize_command(command)

        # Safety: check blocklist first (before allowlist, catches piped attacks)
        for pattern in BLOCKED_PATTERNS:
            if re.search(pattern, command, re.IGNORECASE):
                return "BLOCKED: Command matches a restricted pattern."

        # Safety: extract the first verb and check allowlist.
        base_cmd = command.strip().split()[0].lower().rstrip(";") if command.strip() else ""
        if base_cmd not in ALLOWED_COMMANDS:
            allowed_sorted = ", ".join(sorted(ALLOWED_COMMANDS))
            return (
                f"BLOCKED: '{base_cmd}' is not in the allowed command list.\n"
                f"Allowed commands: {allowed_sorted}"
            )

        try:
            if _IS_WINDOWS:
                proc_args = ["powershell", "-NoProfile", "-NonInteractive", "-Command", command]
            else:
                proc_args = ["bash", "-c", command]

            result = subprocess.run(
                proc_args,
                capture_output=True,
                text=True,
                timeout=TIMEOUT_SECONDS,
            )
            output = result.stdout.strip()
            if len(output) > 4000:
                output = output[:2000] + f"\n\n... [TRUNCATED {len(output) - 4000} chars] ...\n\n" + output[-2000:]

            if result.returncode != 0:
                error = result.stderr.strip()
                if len(error) > 4000:
                    error = error[:2000] + f"\n\n... [TRUNCATED {len(error) - 4000} chars] ...\n\n" + error[-2000:]
                return f"Error (exit {result.returncode}):\n{error}" if error else f"Error (exit {result.returncode})"
            return output if output else "(no output)"
        except subprocess.TimeoutExpired:
            return f"TIMEOUT: Command exceeded {TIMEOUT_SECONDS}s limit."

