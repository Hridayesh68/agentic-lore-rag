# Agentic Lore-RAG & Domain LLM Fine-Tuning

**Tech Stack:** Ollama (`stheno-8k`), PyTorch, Hugging Face PEFT, LangGraph, Qdrant, FastAPI

## Overview
- Fine-tuned a quantized 8B-parameter local LLM using QLoRA and PEFT to natively understand complex narrative terminology without catastrophic forgetting.
- Architected a cyclic multi-agent LangGraph pipeline backed by Qdrant to dynamically retrieve state data and structured rules from vector-stored lorebooks.
- Wrapped the backend logic in an asynchronous FastAPI service to seamlessly stream context-aware, lore-accurate prose directly into a local frontend interface.
