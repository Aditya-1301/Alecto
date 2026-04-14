"""Synthetic test workloads for validating the monitor infrastructure.

Run individually:
    python tests/workloads/slow_success.py    — exits 0 after 5s
    python tests/workloads/slow_failure.py    — exits 1 after 3s with traceback
    python tests/workloads/training_sim.py    — simulates epoch-based ML training
"""
