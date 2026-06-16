# Alecto Control Flow

```text
alecto init
  -> write .alecto.toml in the current project

alecto doctor
  -> load .alecto.toml or defaults
  -> detect GPU profile with shell probes
  -> discover ./models/**/*.gguf
  -> report llama-server availability
  -> print generated server command

alecto server
  -> load .alecto.toml
  -> resolve auto or explicit GPU profile
  -> select configured model or first project-local GGUF
  -> build llama.cpp command
  -> launch user-installed llama-server in the foreground

alecto monitor
  -> attach to or launch target process
  -> detect process, log, storage, network, child-process events
  -> write evidence.jsonl
  -> call local llama.cpp only when backend is healthy
  -> fall back to deterministic RCA on disabled, down, or malformed inference
  -> write rca_report.md and audit_trail.jsonl

alecto bench
  -> attach to an already-running llama.cpp-compatible server
  -> run RCA-shaped prompts
  -> write JSONL measurements and Markdown summary
```
