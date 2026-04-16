"""Slow success workload — does real CPU work (sorting, hashing) and exits 0.

Performs several rounds of generating random data, sorting it, and computing
checksums.  Takes ~10-15 seconds of actual CPU time.
"""
import hashlib
import os
import random
import sys
import time

random.seed(123)

SCALE = max(1, int(os.environ.get("XPU_WORKLOAD_SCALE", "1")))
ROUNDS = int(os.environ.get("SLOW_SUCCESS_ROUNDS", str(5 * SCALE)))
N = int(os.environ.get("SLOW_SUCCESS_N", str(500_000 * SCALE)))

print(f"slow_success: start — {ROUNDS} rounds of sort+hash on {N} items", flush=True)
t0 = time.monotonic()

for r in range(1, ROUNDS + 1):
    data = [random.randint(0, 10**9) for _ in range(N)]
    data.sort()
    digest = hashlib.sha256(",".join(str(x) for x in data[:1000]).encode()).hexdigest()[:16]
    elapsed = time.monotonic() - t0
    print(f"Step {r}/{ROUNDS} completed — min={data[0]}, max={data[-1]}, hash={digest}, elapsed={elapsed:.1f}s", flush=True)

total = time.monotonic() - t0
print(f"All steps completed successfully in {total:.1f}s", flush=True)
sys.exit(0)
