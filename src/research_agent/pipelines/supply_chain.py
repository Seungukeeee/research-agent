from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx

from research_agent.db.store import ResearchStore


SUBSTITUTABILITY_WEIGHT = {"low": 1.0, "medium": 0.6, "high": 0.25}


class SupplyChainGraph:
    """US-KR cross-border AI/Semiconductor supply chain knowledge graph extending Bottleneck Score Parts 1-4."""

    def __init__(self, store: ResearchStore):
        self.store = store

    def ingest_fixtures(self, fixtures_dir: Path) -> int:
        path = fixtures_dir / "sample_supply_chain.json"
        rows = json.loads(path.read_text(encoding="utf-8"))
        return self.store.upsert_supply_chain_edges(rows)

    def build_graph(self) -> nx.DiGraph:
        g = nx.DiGraph()
        for edge in self.store.get_supply_chain_edges():
            src = edge["source_company"]
            dst = edge["target_company"]
            sub_w = SUBSTITUTABILITY_WEIGHT.get(edge["substitutability"], 0.5)
            bottleneck_weight = round(float(edge["demand_leverage"]) * sub_w, 4)
            g.add_node(src, market=edge["source_market"])
            g.add_node(dst, market=edge["target_market"])
            g.add_edge(
                src,
                dst,
                relation_type=edge["relation_type"],
                demand_leverage=float(edge["demand_leverage"]),
                substitutability=edge["substitutability"],
                bottleneck_weight=bottleneck_weight,
                evidence_summary=edge["evidence_summary"],
                source_doc=edge["source_doc"],
            )
        return g

    def query_company(self, company: str) -> dict[str, Any]:
        g = self.build_graph()
        if company not in g:
            return {
                "found": False,
                "company": company,
                "available_companies": sorted(g.nodes()),
            }

        upstream_customers = []
        for src, _, data in g.in_edges(company, data=True):
            upstream_customers.append(
                {
                    "from_company": src,
                    "relation_type": data["relation_type"],
                    "demand_leverage": data["demand_leverage"],
                    "substitutability": data["substitutability"],
                    "bottleneck_weight": data["bottleneck_weight"],
                    "evidence_summary": data["evidence_summary"],
                    "source_doc": data["source_doc"],
                }
            )

        downstream_suppliers = []
        for _, dst, data in g.out_edges(company, data=True):
            downstream_suppliers.append(
                {
                    "to_company": dst,
                    "relation_type": data["relation_type"],
                    "demand_leverage": data["demand_leverage"],
                    "substitutability": data["substitutability"],
                    "bottleneck_weight": data["bottleneck_weight"],
                    "evidence_summary": data["evidence_summary"],
                    "source_doc": data["source_doc"],
                }
            )

        weighted_in_degree = round(sum(e["bottleneck_weight"] for e in upstream_customers), 4)
        # Trace paths from US anchors (MSFT/NVDA) to this company
        anchor_paths: list[list[str]] = []
        for anchor in ("MSFT", "NVDA"):
            if anchor in g and anchor != company:
                for path in nx.all_simple_paths(g, source=anchor, target=company, cutoff=4):
                    anchor_paths.append(path)

        return {
            "found": True,
            "company": company,
            "market": g.nodes[company].get("market", "UNKNOWN"),
            "in_degree": g.in_degree(company),
            "out_degree": g.out_degree(company),
            "weighted_bottleneck_in_degree": weighted_in_degree,
            "upstream_demand_drivers": upstream_customers,
            "downstream_dependencies": downstream_suppliers,
            "us_anchor_transmission_paths": anchor_paths,
        }

    def rank_bottlenecks(self) -> list[dict[str, Any]]:
        g = self.build_graph()
        ranked = []
        for node in g.nodes():
            w_in = sum(data["bottleneck_weight"] for _, _, data in g.in_edges(node, data=True))
            ranked.append(
                {
                    "company": node,
                    "market": g.nodes[node].get("market", "UNKNOWN"),
                    "in_degree": g.in_degree(node),
                    "weighted_bottleneck_score": round(w_in, 4),
                }
            )
        ranked.sort(key=lambda x: (-x["weighted_bottleneck_score"], -x["in_degree"], x["company"]))
        return ranked
