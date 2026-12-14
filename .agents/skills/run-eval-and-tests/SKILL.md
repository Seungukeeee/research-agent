---
name: run-eval-and-tests
description: >-
  Run the full verification loop for the DART·FRED Research Agent: pytest unit/integration
  suite, parser comparison check, and quantitative Baseline-vs-Agent evaluation report.
---

# Verification & Evaluation Skill (`run-eval-and-tests`)

Use this skill whenever modifying data pipelines, document parsers, Hybrid RAG retrieval,
MCP tools, Agent orchestration, or LLM adapters.

## Procedure
1. **Bootstrap offline database (if missing or schema changed)**:
   ```bash
   .venv/bin/python scripts/bootstrap_data.py --offline
   ```
2. **Run full test suite**:
   ```bash
   .venv/bin/pytest -v
   ```
3. **Run quantitative evaluation**:
   - Fast deterministic regression check:
     ```bash
     .venv/bin/python scripts/run_eval.py --provider mock --output eval_report_mock.md
     ```
   - Live model comparison (when Ollama or Gemini API key is configured):
     ```bash
     .venv/bin/python scripts/run_eval.py --provider ollama --output eval_report_ollama.md
     .venv/bin/python scripts/run_eval.py --provider gemini --output eval_report_gemini.md
     ```
4. **Review & Summarize**:
   - Report test pass/fail counts.
   - Highlight Baseline (Naive PDF RAG) vs. Full Agent deltas across:
     - Numeric Exact Match
     - Tool Selection Accuracy
     - Citation Recall
     - Hallucination Defense (Abstention Rate on unanswerable queries)
   - List any failure cases and concrete root causes.
