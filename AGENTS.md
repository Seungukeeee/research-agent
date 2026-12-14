# AGENTS.md — Black Swan Research Agent (DART · FRED · Supply Chain)

## Project Purpose
This repository implements an end-to-end financial disclosure & macro-stress research AI Agent extending the **Bottleneck Score (Parts 1–4)** research into **Part 5 (Black Swan Stress Analysis)** for the US–KR AI/Semiconductor supply chain.
It combines:
- **DART OpenAPI** (Korean financial statements) & **FRED API** (US macro/credit stress indicators)
- **Multi-format document parsing** (PDF & XLSX, comparing naive text extraction vs. table-preserving Markdown extraction)
- **Hybrid RAG** (SQLite FTS5 keyword search + vector similarity merged via Reciprocal Rank Fusion)
- **Cross-border US–KR Supply Chain Graph** (`NetworkX`: `NVDA, MSFT, AMAT` ↔ `SK하이닉스, 삼성전자, 한미반도체, 삼성전기`)
- **MCP Server** (`FastMCP`, 5 domain tools over Stdio) & **Agent Core** (plan → tool execution → context budgeting → Pydantic structured output)
- **Quantitative Evaluation Harness** (`eval/` comparing Baseline Naive RAG vs. Full Agent and `Ollama llama3.1` vs. `Gemini API`)

## Environment & Python Rules
- Always use the project's Python 3.11 virtual environment: `.venv/bin/python` and `.venv/bin/pytest`.
- Never commit `.env`, API keys, or large raw PDF dumps. Only commit `.env.example` and lightweight fixtures.
- Keep dependencies lightweight; do not add heavy GPU/torch packages unless explicitly requested.

## Engineering & Verification Rules (Mandatory Closed Loop)
1. **No LLM Arithmetic**: Financial ratios, YoY growth rates, and macro spreads must ALWAYS be computed via deterministic Python tools (`calculate_financial_metrics`), never approximated in prompts.
2. **Citation Grounding**: Every numeric claim in `StructuredResearchReport` must trace back to a DART record, FRED series, parsed document chunk (file + page/sheet), or supply-chain edge. If evidence is missing, the agent must abstain rather than hallucinate.
3. **Context Budgeting**: Never dump raw full-length tables or unpaginated SQL results into LLM prompts. Always enforce `MAX_TOOL_OUTPUT_CHARS` truncation/summarization in the orchestrator.
4. **Mandatory Verification After Every Code Change**:
   - Run `.venv/bin/pytest -q` and confirm all tests pass.
   - If modifying parsers, RAG, MCP tools, or orchestrator, also run `.venv/bin/python scripts/run_eval.py --provider mock` to confirm no regression in Baseline vs. Agent metrics.
   - Do not report a task complete until verification commands succeed cleanly.
