from __future__ import annotations

from research_agent.agent.tools import ResearchToolkit
from research_agent.db.store import ResearchStore


def test_dart_financials_tool_valid_and_missing(store: ResearchStore) -> None:
    tk = ResearchToolkit(store)
    ok = tk.get_dart_financials("SK하이닉스", 2023, 2024)
    assert ok["found"] is True
    assert len(ok["records"]) == 2
    assert ok["records"][0]["operating_income_krw_b"] == -7730.3
    assert ok["records"][1]["operating_income_krw_b"] == 23467.3

    missing = tk.get_dart_financials("없는기업", 2023, 2024)
    assert missing["found"] is False
    assert "supported_companies" in missing


def test_fred_macro_tool_valid_and_missing(store: ResearchStore) -> None:
    tk = ResearchToolkit(store)
    ok = tk.get_fred_macro("FEDFUNDS", "2022-01-01", "2023-12-31")
    assert ok["found"] is True
    assert ok["summary"]["max_value"] == 5.33
    assert ok["summary"]["change"] == 5.25

    missing = tk.get_fred_macro("UNKNOWN_SERIES")
    assert missing["found"] is False


def test_financial_calculator_precision_and_zero_guard(store: ResearchStore) -> None:
    tk = ResearchToolkit(store)
    margin = tk.calculate_financial_metrics("operating_margin", {"revenue": 558.9, "operating_income": 255.4})
    assert margin["ok"] is True
    assert margin["value"] == 45.7

    yoy = tk.calculate_financial_metrics("yoy_growth", {"previous": 159.0, "current": 558.9})
    assert yoy["ok"] is True
    assert yoy["value"] == 251.51

    div_zero = tk.calculate_financial_metrics("operating_margin", {"revenue": 0.0, "operating_income": 100.0})
    assert div_zero["ok"] is False

    bad_metric = tk.calculate_financial_metrics("magic_ratio", {"a": 1.0})
    assert bad_metric["ok"] is False


def test_mcp_server_registers_all_five_tools() -> None:
    from research_agent.mcp_server import server as mcp_mod

    assert mcp_mod.mcp.name == "black-swan-research-agent"
    for fn_name in (
        "get_dart_financials",
        "get_fred_macro",
        "search_disclosure_docs",
        "query_supply_chain_graph",
        "calculate_financial_metrics",
    ):
        assert hasattr(mcp_mod, fn_name)

