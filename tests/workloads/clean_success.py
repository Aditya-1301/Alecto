"""Clean success workload — does real work (compute + I/O) and exits 0.

Computes SHA-256 hashes of progressively larger random payloads.  Quick
but exercises real CPU and memory allocation, giving the monitor actual
RSS and CPU metrics to observe.
"""
import hashlib
import os
import sys
import time

print("clean_success: start", flush=True)
t0 = time.monotonic()

for i in range(1, 4):
    size_mb = i * 2
    data = os.urandom(size_mb * 1024 * 1024)
    digest = hashlib.sha256(data).hexdigest()
    elapsed = time.monotonic() - t0
    print(f"clean_success: step {i}/3 — hashed {size_mb}MB, sha256={digest[:16]}..., elapsed={elapsed:.2f}s", flush=True)

total = time.monotonic() - t0
print(f"clean_success: done in {total:.2f}s", flush=True)
sys.exit(0)
