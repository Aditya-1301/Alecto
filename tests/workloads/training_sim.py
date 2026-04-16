"""Training simulation workload — realistic ML training loop with metrics.

Implements a simple neural network (2-layer MLP) trained via gradient descent
on synthetic data, using only stdlib (no numpy/torch).  Emits per-epoch
metrics in standard ML training format, plus a final eval pass that looks like
pytest output.
"""
import math
import os
import random
import sys
import time

random.seed(42)


# ── Simple MLP (2 layers, sigmoid activation) ──────────────────────────────

def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-500, min(500, x))))


def sigmoid_deriv(x: float) -> float:
    s = sigmoid(x)
    return s * (1.0 - s)


class MLP:
    """Tiny 2-layer network: input_dim -> hidden_dim -> 1."""

    def __init__(self, input_dim: int, hidden_dim: int):
        self.w1 = [[random.gauss(0, 0.5) for _ in range(input_dim)] for _ in range(hidden_dim)]
        self.b1 = [0.0] * hidden_dim
        self.w2 = [random.gauss(0, 0.5) for _ in range(hidden_dim)]
        self.b2 = 0.0

    def forward(self, x: list[float]) -> tuple[float, list[float], list[float]]:
        # Hidden layer
        z1 = [sum(w * xi for w, xi in zip(row, x)) + b for row, b in zip(self.w1, self.b1)]
        h = [sigmoid(z) for z in z1]
        # Output
        z2 = sum(w * hi for w, hi in zip(self.w2, h)) + self.b2
        out = sigmoid(z2)
        return out, h, z1

    def train_step(self, x: list[float], target: float, lr: float) -> float:
        out, h, z1 = self.forward(x)
        # Binary cross-entropy loss
        eps = 1e-7
        loss = -(target * math.log(out + eps) + (1 - target) * math.log(1 - out + eps))

        # Backprop
        d_out = out - target
        d_w2 = [d_out * hi for hi in h]
        d_b2 = d_out
        d_h = [d_out * w for w in self.w2]
        d_z1 = [dh * sigmoid_deriv(z) for dh, z in zip(d_h, z1)]

        # Update weights
        for j in range(len(self.w2)):
            self.w2[j] -= lr * d_w2[j]
        self.b2 -= lr * d_b2
        for j in range(len(self.w1)):
            for k in range(len(self.w1[j])):
                self.w1[j][k] -= lr * d_z1[j] * x[k]
            self.b1[j] -= lr * d_z1[j]

        return loss


# ── Generate synthetic classification data ──────────────────────────────────

SCALE = max(1, int(os.environ.get("XPU_WORKLOAD_SCALE", "1")))

N_TRAIN = int(os.environ.get("TRAIN_SIM_N_TRAIN", str(2000 * SCALE)))
N_TEST = int(os.environ.get("TRAIN_SIM_N_TEST", str(500 * SCALE)))
N_FEATURES = 4
N_EPOCHS = int(os.environ.get("TRAIN_SIM_N_EPOCHS", str(10 * SCALE)))
HIDDEN_DIM = int(os.environ.get("TRAIN_SIM_HIDDEN_DIM", "8"))

X_train = [[random.gauss(0, 1) for _ in range(N_FEATURES)] for _ in range(N_TRAIN)]
y_train = [1.0 if (x[0] + x[1] > 0.5) else 0.0 for x in X_train]
X_test = [[random.gauss(0, 1) for _ in range(N_FEATURES)] for _ in range(N_TEST)]
y_test = [1.0 if (x[0] + x[1] > 0.5) else 0.0 for x in X_test]

print("=== Training Configuration ===", flush=True)
print(f"Model: MLP({N_FEATURES} -> {HIDDEN_DIM} -> 1), Dataset: synthetic, Epochs: {N_EPOCHS}", flush=True)
print(f"Train samples: {N_TRAIN}, Test samples: {N_TEST}", flush=True)
print("", flush=True)

model = MLP(N_FEATURES, HIDDEN_DIM)
lr = 0.1
t0 = time.monotonic()

for epoch in range(1, N_EPOCHS + 1):
    print(f"Epoch {epoch}/{N_EPOCHS}", flush=True)
    epoch_loss = 0.0
    correct = 0

    # Shuffle training data
    indices = list(range(N_TRAIN))
    random.shuffle(indices)

    for idx in indices:
        loss = model.train_step(X_train[idx], y_train[idx], lr)
        epoch_loss += loss
        pred = model.forward(X_train[idx])[0]
        if (pred >= 0.5) == (y_train[idx] >= 0.5):
            correct += 1

    avg_loss = epoch_loss / N_TRAIN
    accuracy = correct / N_TRAIN * 100
    elapsed = time.monotonic() - t0
    samples_per_s = N_TRAIN / (elapsed / epoch) if elapsed > 0 else 0
    print(f"Epoch {epoch}/{N_EPOCHS} complete — loss: {avg_loss:.4f}, accuracy: {accuracy:.1f}%, {samples_per_s:.0f} samples/s", flush=True)
    print("", flush=True)

    # Learning rate decay
    lr *= 0.95

print("Training complete!", flush=True)
print("", flush=True)

# ── Evaluation ──────────────────────────────────────────────────────────────

print("Running evaluation...", flush=True)
test_correct = 0
for x, y in zip(X_test, y_test):
    pred = model.forward(x)[0]
    if (pred >= 0.5) == (y >= 0.5):
        test_correct += 1

test_acc = test_correct / N_TEST * 100
# Emit pytest-style summary
n_pass = test_correct
n_fail = N_TEST - test_correct
n_skip = random.randint(0, 3)
print(f"====== {n_pass} passed, {n_fail} failed, {n_skip} skipped ======", flush=True)
print(f"Final test accuracy: {test_acc:.1f}%", flush=True)
total_time = time.monotonic() - t0
print(f"Total time: {total_time:.1f}s", flush=True)

sys.exit(0)
