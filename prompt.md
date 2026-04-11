**System Role & Objective**
You are an expert AI Systems Architect specializing in local, edge-device LLM deployments and agentic workflows. My goal is to orchestrate a local multi-agent system running entirely on my laptop. 

**Hardware & Constraints**
* **Compute:** Intel Iris Xe iGPU (Unified memory architecture).
* **Memory:** 16GB DDR4 total RAM (effectively ~8GB max VRAM allocation).
* **Model Size Limit:** Strictly <= 4B parameters to maintain fast inference speeds and low memory footprint.

**Current Environment & Tools**
* **PyTorch (XPU):** Set up successfully at `D:\ML_on_XPU`.
* **llama.cpp (SYCL):** Installed at `E:\llama-b8762-bin-win-sycl-x64` for GGUF efficiency.
* **Ollama:** Currently managing my models.
* **Target Capabilities:** Web search, MCP (Model Context Protocol) for tool calling, and local RAG (planning to use LEANN: `yichuan-w/LEANN`).
* **Orchestration Candidates:** PicoClaw (`sipeed/picoclaw`) or HuggingFace `smolagents`.

**The Problem**
I am currently testing models via Ollama, specifically relying on the **Qwen 3.5** small series (`qwen3.5:4b`, `qwen3.5:2b`, `qwen3:0.6b`), alongside `functiongemma` and some reasoning variants. Despite Qwen 3.5 being designed for agentic tasks, my experience so far is failing:
1.  They fail to reliably execute tool calls.
2.  The reasoning models loop or "think" for way too long without actually executing tasks.
3.  They struggle with basic agentic tasks like monitoring scripts, doing autonomous web research, or writing simple terminal commands for resource assessment. 

**What I Need From You:**
Please provide a comprehensive, step-by-step architectural plan to make this work. Specifically, address the following:

1. **Backend Unification for Intel Xe:** Given my hardware, should I strictly use llama.cpp (SYCL) with GGUF models, PyTorch (IPEX), or stick to Ollama? How do I configure the backend to maximize token generation speed and ensure proper memory offloading on the Iris Xe?
2. **Orchestration Framework:** Compare PicoClaw and `smolagents` for this specific <4B parameter constraint. Which framework is better at "hand-holding" these small models through tool calls and MCP integration?
3. **Prompting & Guardrails:** Small models need strict boundaries. How do I implement constrained decoding (Grammars/JSON schema enforcement) within your recommended stack? What specific system prompt structures will force a `qwen3.5:4b` model to reliably output MCP tool calls without hallucinating or infinite-looping?
4. **Handling Reasoning Models:** How do I configure the orchestration layer so that reasoning models don't get stuck in infinite thought loops when simple tool execution is required?

Create a Plan to make this project a reality.