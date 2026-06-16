---
name: Log error
event_types: [LOG_ERROR, TEST_FAILURE]
keywords: [Traceback, RuntimeError, AssertionError, failed]
---

Treat the first concrete exception or failing assertion as the primary lead.
Reproduce the command with the same arguments and inspect the full failing test
or stack frame before changing monitor thresholds.

