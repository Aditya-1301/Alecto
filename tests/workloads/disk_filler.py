"""Disk filler workload — writes data to disk to trigger storage threshold/rate events.

Writes progressively larger chunks (simulating checkpoint saves) into a temp
directory, printing throughput stats.  Total write is capped at ~200 MB so it
won't actually fill a disk in CI, but the write rate should trigger
STORAGE_RATE_SPIKE detection.
"""
from pathlib import Path
import os
import time
import hashlib

OUT_DIR = Path("tests/workloads/tmp_disk_fill")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TOTAL_MB = int(os.environ.get("DISK_FILL_MB", "200"))
CHUNK_MB = 10
NUM_CHUNKS = TOTAL_MB // CHUNK_MB

print(f"disk_filler: writing {TOTAL_MB}MB in {NUM_CHUNKS} chunks to {OUT_DIR}", flush=True)
t0 = time.monotonic()
total_bytes = 0

for i in range(NUM_CHUNKS):
    # Write a chunk with semi-random data (compressible but not trivial)
    chunk_data = os.urandom(CHUNK_MB * 1024 * 1024)
    p = OUT_DIR / f"checkpoint_{i:04d}.bin"
    p.write_bytes(chunk_data)
    total_bytes += len(chunk_data)
    elapsed = time.monotonic() - t0
    rate_mbs = total_bytes / (1024 * 1024 * max(elapsed, 0.001))
    h = hashlib.md5(chunk_data).hexdigest()[:8]
    print(f"disk_filler: chunk {i+1}/{NUM_CHUNKS} — {total_bytes / (1024*1024):.0f}MB written, {rate_mbs:.1f}MB/s, md5={h}", flush=True)
    time.sleep(0.1)

elapsed = time.monotonic() - t0
print(f"disk_filler: complete — {total_bytes / (1024*1024):.0f}MB in {elapsed:.1f}s ({total_bytes / (1024*1024*max(elapsed,0.001)):.1f}MB/s)", flush=True)

# Cleanup
for f in OUT_DIR.iterdir():
    f.unlink()
print("disk_filler: cleaned up temporary files", flush=True)
