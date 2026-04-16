"""Missing output workload — does work but fails to create expected output files.

Computes results but "forgets" to write them to disk, simulating a common
bug where a training script completes without saving the final checkpoint.
The monitor's MISSING_OUTPUT event should fire when --expected-output is specified.
"""
import hashlib
import os
import random
import sys
import time

random.seed(55)

EXPECTED_OUTPUT = "tests/workloads/tmp_disk_fill/model_checkpoint.pt"
EXPECTED_METRICS = "tests/workloads/tmp_disk_fill/metrics.json"

print(f"missing_output: running — expected outputs: {EXPECTED_OUTPUT}, {EXPECTED_METRICS}", flush=True)

# Do real computation work
data = [random.gauss(0, 1) for _ in range(100_000)]
data.sort()
digest = hashlib.sha256(str(data).encode()).hexdigest()
print(f"missing_output: computed result hash={digest[:16]}", flush=True)

# BUG: accidentally skip the file write
# (Simulating a common issue where save_checkpoint() is guarded by a condition that's False)
save_checkpoint = False  # oops
if save_checkpoint:
    from pathlib import Path
    Path(EXPECTED_OUTPUT).parent.mkdir(parents=True, exist_ok=True)
    Path(EXPECTED_OUTPUT).write_text(f"checkpoint: {digest}")
    Path(EXPECTED_METRICS).write_text(f'{{"loss": 0.1, "hash": "{digest}"}}')

print("missing_output: done (no outputs created)", flush=True)
sys.exit(0)
