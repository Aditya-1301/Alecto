"""Flaky test suite — runs real pytest-style tests where some randomly fail.

Each run has a 40% chance per test to fail, producing realistic pytest output.
Exits 0 even when tests fail (like pytest --no-header -q with exit-override),
so the monitor should catch the failures from log analysis, not exit code.
"""
import random
import sys
import time
import traceback

TESTS = [
    ("test_login.py::test_valid_credentials", 0.9),
    ("test_login.py::test_expired_token", 0.5),
    ("test_api.py::test_get_users", 0.8),
    ("test_api.py::test_create_user_race_condition", 0.4),
    ("test_api.py::test_delete_user", 0.7),
    ("test_db.py::test_connection_pool", 0.6),
    ("test_db.py::test_transaction_rollback", 0.5),
    ("test_cache.py::test_ttl_expiry", 0.55),
    ("test_cache.py::test_cache_invalidation", 0.85),
    ("test_search.py::test_fuzzy_match", 0.7),
    ("test_search.py::test_empty_query", 0.95),
]

passed = 0
failed = 0
skipped = 0
failures: list[str] = []

print("============================= test session starts ==============================", flush=True)
print(f"collected {len(TESTS)} items\n", flush=True)

for test_id, pass_rate in TESTS:
    time.sleep(random.uniform(0.05, 0.2))  # real-ish timing variance
    roll = random.random()
    if roll < 0.05:
        print(f"{test_id} SKIPPED", flush=True)
        skipped += 1
    elif roll < (1.0 - pass_rate):
        print(f"{test_id} FAILED", flush=True)
        failed += 1
        failures.append(test_id)
    else:
        print(f"{test_id} PASSED", flush=True)
        passed += 1

# Print failure details like pytest short summary
if failures:
    print("\n=========================== short test summary info ============================", flush=True)
    for f in failures:
        print(f"FAILED {f} - AssertionError: flaky assertion", flush=True)

summary_parts = []
if passed:
    summary_parts.append(f"{passed} passed")
if failed:
    summary_parts.append(f"{failed} failed")
if skipped:
    summary_parts.append(f"{skipped} skipped")
print(f"\n============================== {', '.join(summary_parts)} ==============================", flush=True)

sys.exit(0)
