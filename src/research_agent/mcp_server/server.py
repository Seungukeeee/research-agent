from __future__ import annotations

import json
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer as _MCPServerClass
except ImportError:  # pragma: no cover - fallback for mcp<2
    from mcp.server.fastmcp import FastMCP as _MCPServerClass

from research_agent.agent.tools import ResearchToolkit
from research_agent.config import get_settings
from research_agent.db.store import ResearchStore


mcp = _MCPServerClass("black-swan-research-agent")


def _get_toolkit() -> ResearchToolkit:
    settings = get_settings()
    store = ResearchStore(settings.resolved_db_path)
    return ResearchToolkit(store)


@mcp.tool()
def get_dart_financials(corp_name: str, start_year: int = 2022, end_year: int = 2025) -> str:
    """Query structured DART financial statements (KRW Billions) for Korean semiconductor/IT supply-chain firms."""
    result = _get_toolkit().get_dart_financials(corp_name=corp_name, start_year=start_year, end_year=end_year)
    return json.dumps(result, ensure_ascii=False)


@mcp.tool()
def get_fred_macro(series_id: str, start_date: str = "2022-01-01", end_date: str = "2025-12-31") -> str:
    """Query FRED macroeconomic stress indicators (FEDFUNDS, T10Y2Y, BAMLH0A0HYM2, DEXKOUS, CPIAUCSL)."""
    result = _get_toolkit().get_fred_macro(series_id=series_id, start_date=start_date, end_date=end_date)
    return json.dumps(result, ensure_ascii=False)


@mcp.tool()
def search_disclosure_docs(query: str, corp_name: str | None = None, top_k: int = 4) -> str:
    """Search parsed business report PDFs and financial XLSX sheets using Hybrid RAG (FTS5 BM25 + Vector RRF)."""
    result = _get_toolkit().search_disclosure_docs(query=query, corp_name=corp_name, top_k=top_k)
    return json.dumps(result, ensure_ascii=False)


@mcp.tool()
def query_supply_chain_graph(company: str) -> str:
    """Inspect US-KR AI/Semiconductor supply chain dependencies, bottleneck weights, and NVDA/MSFT transmission paths."""
    result = _get_toolkit().query_supply_chain_graph(company=company)
    return json.dumps(result, ensure_ascii=False)


@mcp.tool()
def calculate_financial_metrics(metric: str, values: dict[str, Any]) -> str:
    """Deterministically compute financial metrics (operating_margin, yoy_growth, debt_to_equity, inventory_to_revenue, capex_ratio, spread_change)."""
    numeric_values = {k: float(v) for k, v in values.items()}
    result = _get_toolkit().calculate_financial_metrics(metric=metric, values=numeric_values)
    return json.dumps(result, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run(transport="stdio")
