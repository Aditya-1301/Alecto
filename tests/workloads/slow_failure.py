"""Slow failure workload — does real CPU work then crashes with a traceback.

Performs matrix multiplications (using only stdlib) with increasing size,
simulating a training loop that eventually hits an error.  Produces a
realistic traceback with multiple frames.
"""
import sys
import time
import random
import os

random.seed(42)


def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Naive matrix multiply (no numpy dependency)."""
    rows_a, cols_a = len(a), len(a[0])
    cols_b = len(b[0])
    result = [[0.0] * cols_b for _ in range(rows_a)]
    for i in range(rows_a):
        for j in range(cols_b):
            s = 0.0
            for k in range(cols_a):
                s += a[i][k] * b[k][j]
            result[i][j] = s
    return result


def make_matrix(rows: int, cols: int) -> list[list[float]]:
    return [[random.gauss(0, 1) for _ in range(cols)] for _ in range(rows)]


def train_step(step: int, size: int):
    """Single training step — multiply two random matrices."""
    a = make_matrix(size, size)
    b = make_matrix(size, size)
    result = matmul(a, b)
    loss = sum(abs(result[i][i]) for i in range(min(size, len(result)))) / size
    return loss


def training_loop():
    print("Starting training loop...", flush=True)
    scale = max(1, int(os.environ.get("XPU_WORKLOAD_SCALE", "1")))
    sizes = [30, 40, 50, 60, 70, 80] * scale
    for step, size in enumerate(sizes, 1):
        t0 = time.monotonic()
        loss = train_step(step, size)
        dt = time.monotonic() - t0
        print(f"Step {step}/{len(sizes)} — size={size}, loss={loss:.4f}, time={dt:.2f}s", flush=True)
        if step == 3:
            print("WARNING: memory usage increasing rapidly", flush=True)
        if step == 5:
            print("ERROR: gradient overflow detected", flush=True)

    # Simulate the crash
    raise RuntimeError(
        "CUDA out of memory. Tried to allocate 2.00 GiB "
        "(GPU 0; 4.00 GiB total capacity; 3.21 GiB already allocated)"
    )


if __name__ == "__main__":
    try:
        training_loop()
    except RuntimeError:
        import traceback
        traceback.print_exc()
        sys.exit(1)
