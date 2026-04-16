"""Subprocess spawner — forks workers like a real parallel pipeline.

Spawns multiple child processes that each do some CPU work (sorting random
data), waits for them, and collects results.  The monitor should detect
the child processes via psutil.
"""
import subprocess
import sys
import time
import json

WORKER_SCRIPT = '''
import random, sys, json, time
random.seed(int(sys.argv[1]))
n = 200_000
data = [random.randint(0, 10**7) for _ in range(n)]
time.sleep(0.5)  # give monitor time to observe the child
data.sort()
result = {"worker": int(sys.argv[1]), "n": n, "min": data[0], "max": data[-1]}
print(json.dumps(result), flush=True)
'''

NUM_WORKERS = 4

print(f"subprocess_spawner: launching {NUM_WORKERS} worker processes", flush=True)
children = []
for i in range(NUM_WORKERS):
    p = subprocess.Popen(
        [sys.executable, "-c", WORKER_SCRIPT, str(i)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    children.append(p)
    print(f"subprocess_spawner: spawned worker {i} (pid={p.pid})", flush=True)

# Wait and collect
results = []
for i, p in enumerate(children):
    stdout, stderr = p.communicate(timeout=30)
    if p.returncode == 0 and stdout.strip():
        result = json.loads(stdout.strip())
        results.append(result)
        print(f"subprocess_spawner: worker {i} done — sorted {result['n']} items", flush=True)
    else:
        print(f"subprocess_spawner: worker {i} FAILED (exit={p.returncode})", flush=True)
        if stderr:
            print(f"  stderr: {stderr.strip()}", flush=True)

print(f"subprocess_spawner: all workers complete — {len(results)}/{NUM_WORKERS} succeeded", flush=True)
