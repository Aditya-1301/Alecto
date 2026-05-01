---
name: Process crashed
event_types: [PROCESS_CRASHED, PROCESS_EXITED]
exit_codes: [-9, 137]
keywords: [killed, signal, segfault, access violation]
---

Check the final stderr lines, exit signal, and OS event logs. On GPU workloads,
compare the crash timestamp with driver resets and memory pressure.
