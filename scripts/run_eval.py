from __future__ import annotations

import argparse
from pathlib import Path

from research_agent.config import get_settings
from research_agent.db.store import ResearchStore
from research_agent.eval.runner import render_markdown_report, run_evaluation
from research_agent.pipelines.bootstrap import bootstrap_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Run quantitative Baseline vs. Agent evaluation.")
    parser.add_argument("--provider", choices=["mock", "ollama", "gemini"], default="mock")
    parser.add_argument("--output", default="", help="Optional path to save Markdown report.")
    args = parser.parse_args()

    settings = get_settings()
    if not settings.resolved_db_path.exists():
        bootstrap_all(settings, live=False)

    store = ResearchStore(settings.resolved_db_path)
    result = run_evaluation(store, settings, provider=args.provider)
    md = render_markdown_report(result)
    print(md)

    if args.output:
        Path(args.output).write_text(md, encoding="utf-8")
        print(f"Saved report to {args.output}")


if __name__ == "__main__":
    main()
