"""XGBoost-style training workload — trains a gradient-boosted model from scratch.

Uses only stdlib to avoid hard dependency on xgboost.  Implements a simplified
gradient boosting regressor (decision stumps) that trains on synthetic data,
emitting loss and accuracy metrics each round — mimicking real XGBoost output.
"""
import math
import os
import random
import sys
import time

random.seed(11)

# Generate synthetic regression dataset
SCALE = max(1, int(os.environ.get("XPU_WORKLOAD_SCALE", "1")))
N_SAMPLES = int(os.environ.get("XGB_N_SAMPLES", str(10_000 + (SCALE - 1) * 5_000)))
N_FEATURES = 4
N_ROUNDS = int(os.environ.get("XGB_N_ROUNDS", str(20 * SCALE)))

print("train_xgboost: generating synthetic dataset", flush=True)
X = [[random.gauss(0, 1) for _ in range(N_FEATURES)] for _ in range(N_SAMPLES)]
# True function: y = 2*x0 - x1 + 0.5*x2 + noise
y = [2 * x[0] - x[1] + 0.5 * x[2] + random.gauss(0, 0.3) for x in X]


def mse(predictions: list[float], targets: list[float]) -> float:
    return sum((p - t) ** 2 for p, t in zip(predictions, targets)) / len(targets)


def find_best_split(residuals: list[float], feature_col: list[float]) -> tuple[float, float, float]:
    """Find the best split point for a single feature (decision stump)."""
    paired = sorted(zip(feature_col, residuals))
    n = len(paired)
    best_threshold = 0.0
    best_score = float("inf")
    best_left_mean = 0.0
    best_right_mean = 0.0

    left_sum = 0.0
    right_sum = sum(r for _, r in paired)

    for i in range(1, min(n, 100)):  # check up to 100 splits for speed
        _, r = paired[i - 1]
        left_sum += r
        right_sum -= r
        left_mean = left_sum / i
        right_mean = right_sum / (n - i) if (n - i) > 0 else 0

        score = sum((r - left_mean) ** 2 for _, r in paired[:i]) + \
                sum((r - right_mean) ** 2 for _, r in paired[i:])

        if score < best_score:
            best_score = score
            best_threshold = (paired[i - 1][0] + paired[i][0]) / 2 if i < n else paired[i - 1][0]
            best_left_mean = left_mean
            best_right_mean = right_mean

    return best_threshold, best_left_mean, best_right_mean


print(f"train_xgboost: starting {N_ROUNDS} boosting rounds", flush=True)
t0 = time.monotonic()

predictions = [0.0] * N_SAMPLES
learning_rate = 0.3
trees: list[tuple[int, float, float, float]] = []  # (feature, threshold, left_val, right_val)

for round_num in range(1, N_ROUNDS + 1):
    # Compute residuals
    residuals = [yi - pi for yi, pi in zip(y, predictions)]

    # Find best stump across all features
    best_feature = 0
    best_thresh = 0.0
    best_left = 0.0
    best_right = 0.0
    best_mse = float("inf")

    for f in range(N_FEATURES):
        col = [x[f] for x in X]
        thresh, left_val, right_val = find_best_split(residuals, col)
        # Evaluate
        preds = [left_val if x[f] <= thresh else right_val for x in X]
        score = mse(preds, residuals)
        if score < best_mse:
            best_mse = score
            best_feature = f
            best_thresh = thresh
            best_left = left_val
            best_right = right_val

    # Update predictions
    for i, x in enumerate(X):
        update = best_left if x[best_feature] <= best_thresh else best_right
        predictions[i] += learning_rate * update

    trees.append((best_feature, best_thresh, best_left, best_right))
    loss = mse(predictions, y)
    elapsed = time.monotonic() - t0
    print(f"round {round_num}/{N_ROUNDS} loss: {loss:.6f} elapsed: {elapsed:.2f}s", flush=True)

final_loss = mse(predictions, y)
total_time = time.monotonic() - t0
print(f"train_xgboost: final loss={final_loss:.6f}, {N_ROUNDS} rounds in {total_time:.2f}s", flush=True)
print("train_xgboost: success", flush=True)
sys.exit(0)
