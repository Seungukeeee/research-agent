from __future__ import annotations

import argparse
import json

from research_agent.agent.orchestrator import BaselineNaiveRAG, BlackSwanResearchAgent
from research_agent.config import get_settings
from research_agent.db.store import ResearchStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Black Swan Research Agent on a financial/macro query.")
    parser.add_argument("query", help="Research question in Korean or English.")
    parser.add_argument("--provider", choices=["mock", "ollama", "gemini"], default=None, help="Override LLM_PROVIDER.")
    parser.add_argument("--baseline", action="store_true", help="Run Baseline Naive PDF RAG instead of Full Agent.")
    args = parser.parse_args()

    settings = get_settings()
    store = ResearchStore(settings.resolved_db_path)
    runner = (
        BaselineNaiveRAG(store, settings, provider_override=args.provider)
        if args.baseline
        else BlackSwanResearchAgent(store, settings, provider_override=args.provider)
    )
    report = runner.run(args.query)
    print(json.dumps(report.model_dump(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
