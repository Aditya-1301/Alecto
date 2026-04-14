"""Simulates a slow but successful process."""
import sys
import time

print("Starting workload...", flush=True)
for i in range(1, 6):
    print(f"Step {i}/5 completed", flush=True)
    time.sleep(1)
print("All steps completed successfully.", flush=True)
sys.exit(0)
