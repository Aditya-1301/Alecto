"""Long logger workload — generates a realistic log file with sparse errors.

Writes 5000+ log lines at varying rates, embedding genuine ERROR/WARNING
entries at realistic intervals.  The log file is written incrementally so
the monitor's LogAnalyzer can tail it.
"""
from pathlib import Path
import random
import time
import os

random.seed(99)

LOG_PATH = Path("tests/workloads/long_logger_output.log")
SCALE = max(1, int(os.environ.get("XPU_WORKLOAD_SCALE", "1")))
NUM_LINES = int(os.environ.get("LONG_LOGGER_LINES", str(5000 * SCALE)))
ERROR_INTERVAL = random.sample(range(NUM_LINES), k=15)  # 15 random error positions
WARNING_INTERVAL = random.sample(range(NUM_LINES), k=30)  # 30 warnings

MESSAGES = [
    "Processing batch {i}",
    "Heartbeat OK — uptime {i}s",
    "Cache hit ratio: {ratio:.2f}",
    "Request processed in {ms}ms",
    "Connection pool: {active}/{total} active",
    "Metrics flush — {n} datapoints",
]

print(f"long_logger: writing {NUM_LINES} lines to {LOG_PATH}", flush=True)
t0 = time.monotonic()

with LOG_PATH.open("w", encoding="utf-8") as f:
    for i in range(NUM_LINES):
        ts = f"2026-04-15T12:{i // 60:02d}:{i % 60:02d}.{random.randint(0,999):03d}Z"

        if i in ERROR_INTERVAL:
            err_type = random.choice([
                f"ERROR: Connection refused to db-replica-{random.randint(1,5)}",
                f"ERROR: Timeout after 30s waiting for response from service-{random.choice(['auth','billing','search'])}",
                f"CRITICAL: Unhandled exception in worker thread-{random.randint(0,7)}",
                f"ERROR: Failed to write checkpoint — disk I/O error (errno={random.randint(1,30)})",
            ])
            f.write(f"{ts} {err_type}\n")
        elif i in WARNING_INTERVAL:
            warn_type = random.choice([
                f"WARNING: Slow query detected ({random.randint(500,5000)}ms)",
                f"WARNING: Memory usage at {random.randint(75,95)}%",
                f"WARNING: Retry attempt {random.randint(1,3)} for request {random.randint(1000,9999)}",
            ])
            f.write(f"{ts} {warn_type}\n")
        else:
            msg = random.choice(MESSAGES).format(
                i=i, ratio=random.uniform(0.7, 0.99),
                ms=random.randint(1, 200),
                active=random.randint(1, 10), total=10,
                n=random.randint(50, 500),
            )
            f.write(f"{ts} INFO: {msg}\n")

        # Flush periodically to let log tailer see incremental progress
        if i % 100 == 0:
            f.flush()
            time.sleep(0.01)  # simulate real log rate

elapsed = time.monotonic() - t0
print(f"long_logger: wrote {NUM_LINES} lines in {elapsed:.2f}s to {LOG_PATH}", flush=True)
