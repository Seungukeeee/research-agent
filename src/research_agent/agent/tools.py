from __future__ import annotations

from typing import Any

from research_agent.db.store import ResearchStore
from research_agent.pipelines.supply_chain import SupplyChainGraph
from research_agent.rag.retriever import HybridRetriever


SUPPORTED_KR_COMPANIES = ("SK하이닉스", "삼성전자", "한미반도체", "삼성전기")
SUPPORTED_FRED_SERIES = ("FEDFUNDS", "T10Y2Y", "BAMLH0A0HYM2", "DEXKOUS", "CPIAUCSL")


class ResearchToolkit:
    """Shared deterministic toolkit powering both the FastMCP server and the Agent orchestrator."""

    def __init__(self, store: ResearchStore):
        self.store = store
        self.retriever = HybridRetriever(store)
        self.supply_chain = SupplyChainGraph(store)

    def get_dart_financials(
        self,
        corp_name: str,
        start_year: int = 2022,
        end_year: int = 2025,
    ) -> dict[str, Any]:
        rows = self.store.query_dart(corp_name=corp_name, start_year=start_year, end_year=end_year)
        if not rows:
            return {
                "found": False,
                "corp_name": corp_name,
                "error": f"No DART financial records found for '{corp_name}' ({start_year}-{end_year}).",
                "supported_companies": list(SUPPORTED_KR_COMPANIES),
            }
        return {
            "found": True,
            "corp_name": corp_name,
            "unit": "KRW Billions (십억원)",
            "records": rows,
        }

    def get_fred_macro(
        self,
        series_id: str,
        start_date: str = "2022-01-01",
        end_date: str = "2025-12-31",
    ) -> dict[str, Any]:
        sid = series_id.upper().strip()
        rows = self.store.query_fred(series_id=sid, start_date=start_date, end_date=end_date)
        if not rows:
            return {
                "found": False,
                "series_id": sid,
                "error": f"No FRED macro observations found for '{sid}' ({start_date}..{end_date}).",
                "supported_series": list(SUPPORTED_FRED_SERIES),
            }
        values = [r["value"] for r in rows]
        first = rows[0]
        last = rows[-1]
        return {
            "found": True,
            "series_id": sid,
            "series_name": first["series_name"],
            "unit": first["unit"],
            "summary": {
                "start_date": first["obs_date"],
                "start_value": first["value"],
                "end_date": last["obs_date"],
                "end_value": last["value"],
                "min_value": min(values),
                "max_value": max(values),
                "change": round(last["value"] - first["value"], 4),
            },
            "observations": rows,
        }

    def search_disclosure_docs(
        self,
        query: str,
        corp_name: str | None = None,
        top_k: int = 4,
    ) -> dict[str, Any]:
        hits = self.retriever.search_hybrid(query=query, corp_name=corp_name, top_k=top_k)
        return {
            "found": bool(hits),
            "query": query,
            "corp_name": corp_name,
            "hits": hits,
        }

    def query_supply_chain_graph(self, company: str) -> dict[str, Any]:
        result = self.supply_chain.query_company(company)
        if result["found"]:
            result["bottleneck_ranking"] = self.supply_chain.rank_bottlenecks()[:5]
        return result

    def calculate_financial_metrics(
        self,
        metric: str,
        values: dict[str, float],
    ) -> dict[str, Any]:
        """Deterministic Python financial calculator to eliminate LLM arithmetic hallucination."""
        m = metric.strip().lower()
        try:
            if m == "operating_margin":
                rev = float(values["revenue"])
                op = float(values["operating_income"])
                if rev == 0:
                    raise ZeroDivisionError("revenue is zero")
                val = round((op / rev) * 100.0, 2)
                return {"ok": True, "metric": m, "value": val, "unit": "%", "formula": "(operating_income / revenue) * 100"}

            if m == "yoy_growth":
                prev = float(values["previous"])
                curr = float(values["current"])
                if prev == 0:
                    raise ZeroDivisionError("previous value is zero")
                val = round(((curr - prev) / abs(prev)) * 100.0, 2)
                return {"ok": True, "metric": m, "value": val, "unit": "%", "formula": "((current - previous) / |previous|) * 100"}

            if m == "debt_to_equity":
                liab = float(values["total_liabilities"])
                eq = float(values["total_equity"])
                if eq == 0:
                    raise ZeroDivisionError("total_equity is zero")
                val = round((liab / eq) * 100.0, 2)
                return {"ok": True, "metric": m, "value": val, "unit": "%", "formula": "(total_liabilities / total_equity) * 100"}

            if m == "inventory_to_revenue":
                inv = float(values["inventory"])
                rev = float(values["revenue"])
                if rev == 0:
                    raise ZeroDivisionError("revenue is zero")
                val = round((inv / rev) * 100.0, 2)
                return {"ok": True, "metric": m, "value": val, "unit": "%", "formula": "(inventory / revenue) * 100"}

            if m == "capex_ratio":
                capex = float(values["capex"])
                rev = float(values["revenue"])
                if rev == 0:
                    raise ZeroDivisionError("revenue is zero")
                val = round((capex / rev) * 100.0, 2)
                return {"ok": True, "metric": m, "value": val, "unit": "%", "formula": "(capex / revenue) * 100"}

            if m == "spread_change":
                start_v = float(values["start"])
                end_v = float(values["end"])
                val = round(end_v - start_v, 4)
                return {"ok": True, "metric": m, "value": val, "unit": "%p", "formula": "end - start"}

            return {
                "ok": False,
                "error": f"Unsupported metric '{metric}'. Supported: operating_margin, yoy_growth, debt_to_equity, inventory_to_revenue, capex_ratio, spread_change",
            }
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            return {"ok": False, "metric": m, "error": str(exc)}
