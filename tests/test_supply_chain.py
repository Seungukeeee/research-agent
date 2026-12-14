from __future__ import annotations

from research_agent.db.store import ResearchStore
from research_agent.pipelines.supply_chain import SupplyChainGraph


def test_us_to_kr_bottleneck_transmission_path(store: ResearchStore) -> None:
    sc = SupplyChainGraph(store)
    hanmi = sc.query_company("한미반도체")
    assert hanmi["found"] is True
    assert hanmi["market"] == "KR"
    assert ["MSFT", "NVDA", "SK하이닉스", "한미반도체"] in hanmi["us_anchor_transmission_paths"]
    assert hanmi["weighted_bottleneck_in_degree"] == 0.88


def test_bottleneck_ranking_highlights_core_nodes(store: ResearchStore) -> None:
    sc = SupplyChainGraph(store)
    ranking = sc.rank_bottlenecks()
    companies = [r["company"] for r in ranking]
    assert "AMAT" in companies[:3]
    assert "SK하이닉스" in companies[:5]
    assert "한미반도체" in companies
