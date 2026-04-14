"""Simulates a process that crashes with a traceback."""
import sys
import time

print("Starting workload...", flush=True)
time.sleep(1)
print("WARNING: memory usage increasing rapidly", flush=True)
time.sleep(1)
print("ERROR: allocation failed", flush=True)
time.sleep(1)

# Simulate traceback output
print("Traceback (most recent call last):", flush=True)
print('  File "train.py", line 42, in <module>', flush=True)
print("    model.forward(batch)", flush=True)
print('  File "model.py", line 100, in forward', flush=True)
print("    return self.layer(x)", flush=True)
print("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB", flush=True)

sys.exit(1)
