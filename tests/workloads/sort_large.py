"""Sort workload — sorts a large dataset with real CPU cost and progress reporting.

Generates a large random integer list, performs timsort, then verifies the
result.  Progress is reported as the generation and sort phases complete.
"""
import random
import os
import sys
import time

random.seed(7)

SCALE = max(1, int(os.environ.get("XPU_WORKLOAD_SCALE", "1")))
default_n = 5_000_000 + (SCALE - 1) * 2_000_000
N = int(os.environ.get("SORT_LARGE_N", str(default_n)))
print(f"sort_large: generating {N:,} random integers", flush=True)
t0 = time.monotonic()
data = [random.randint(0, 10**9) for _ in range(N)]
gen_time = time.monotonic() - t0
print(f"sort_large: generation done in {gen_time:.2f}s", flush=True)

print("sort_large: progress 0%", flush=True)
t1 = time.monotonic()
data.sort()
sort_time = time.monotonic() - t1
print("sort_large: progress 100%", flush=True)

# Verify
assert data == sorted(data), "sort verification failed"
print(f"sort_large: min={data[0]:,} max={data[-1]:,}", flush=True)
print(f"sort_large: complete — sort took {sort_time:.2f}s, total {time.monotonic() - t0:.2f}s", flush=True)
sys.exit(0)
