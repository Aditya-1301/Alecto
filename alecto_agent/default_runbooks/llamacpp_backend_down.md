---
name: llama.cpp backend down
backend_failures: [llamacpp, connection, health, backend unavailable]
process_names: [llama-server.exe, llama-server]
---

Start or repair the local llama.cpp server, confirm `/health` returns 200, then
rerun if LLM-assisted analysis is required. Deterministic RCA should still work.

