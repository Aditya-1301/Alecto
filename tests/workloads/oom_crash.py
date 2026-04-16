"""OOM crash workload — allocates memory until the system kills it or a limit is hit.

Grows a list of large byte buffers in a loop, printing progress. On a typical
16 GB machine this will be killed by the OS (exit 137 on Linux, or
MemoryError on Windows) within seconds.  A safety cap of 8 GB prevents
runaway consumption on high-memory machines during CI.
"""
import sys
import os

CHUNK_MB = 64
MAX_TOTAL_MB = int(os.environ.get("OOM_LIMIT_MB", "8192"))  # safety cap

allocated: list[bytes] = []
total_mb = 0

print(f"oom_crash: start — allocating {CHUNK_MB}MB chunks up to {MAX_TOTAL_MB}MB", flush=True)
try:
    while total_mb < MAX_TOTAL_MB:
        allocated.append(b"\x00" * (CHUNK_MB * 1024 * 1024))
        total_mb += CHUNK_MB
        print(f"oom_crash: allocated {total_mb}MB", flush=True)
except MemoryError:
    print(f"ERROR: MemoryError after allocating {total_mb}MB", flush=True)
    print("Traceback (most recent call last):", flush=True)
    print(f'  File "{__file__}", line {sys._getframe().f_lineno}, in <module>', flush=True)
    print("MemoryError: unable to allocate buffer", flush=True)
    sys.exit(137)

# If we hit the safety cap without OOM, simulate the crash exit code.
print(f"oom_crash: hit safety cap at {total_mb}MB — simulating OOM exit", flush=True)
sys.exit(137)
