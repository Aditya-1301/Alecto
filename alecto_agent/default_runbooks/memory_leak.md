---
name: Memory leak
event_types: [MEMORY_LEAK]
keywords: [out of memory, OOM, allocation, RSS]
---

Validate whether RSS growth maps to expected cache/batch growth. If not, reduce
context, batch size, parallelism, or retained intermediate objects and rerun.

