from __future__ import annotations

import argparse
import json

from research_agent.config import get_settings
from research_agent.parsers.document_parser import compare_pdf_parsers
from research_agent.pipelines.bootstrap import bootstrap_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap DART, FRED, Supply Chain Graph, and Sample PDF/XLSX RAG DB.")
    parser.add_argument("--live", action="store_true", help="Fetch live data from DART & FRED APIs (requires keys in .env).")
    parser.add_argument("--offline", action="store_true", help="Use offline fixtures (default).")
    args = parser.parse_args()

    settings = get_settings()
    summary = bootstrap_all(settings, live=args.live)
    print("=== Bootstrap Summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    print("\n=== PDF Parser Comparison (Naive pypdf vs. Table-Preserving pdfplumber) ===")
    for pdf in sorted(settings.samples_dir.glob("*.pdf")):
        print(json.dumps(compare_pdf_parsers(pdf), ensure_ascii=False))


if __name__ == "__main__":
    main()
