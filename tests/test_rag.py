from __future__ import annotations

from research_agent.db.store import ResearchStore
from research_agent.rag.retriever import HybridRetriever


def test_hybrid_retriever_returns_table_preserving_chunk_with_citation(store: ResearchStore) -> None:
    retriever = HybridRetriever(store)
    hits = retriever.search_hybrid(
        query="SK하이닉스 2024년 DRAM HBM 매출비중",
        corp_name="SK하이닉스",
        top_k=3,
    )
    assert hits
    combined = "\n".join(h["content"] for h in hits)
    assert "71.4" in combined
    assert any(h["has_table"] for h in hits)
    assert all(h["retrieval_mode"] == "hybrid_rrf_table_preserving" for h in hits)


def test_hybrid_retriever_finds_samsung_ds_operating_loss(store: ResearchStore) -> None:
    retriever = HybridRetriever(store)
    hits = retriever.search_hybrid(
        query="삼성전자 2023년 DS 반도체 사업부문 영업이익 리스크",
        corp_name="삼성전자",
        top_k=3,
    )
    assert hits
    combined = "\n".join(h["content"] for h in hits)
    assert "-14880.0" in combined


def test_baseline_naive_retriever_returns_naive_mode_chunks(store: ResearchStore) -> None:
    retriever = HybridRetriever(store)
    hits = retriever.search_baseline_naive(query="한미반도체 TC Bonder", corp_name="한미반도체", top_k=2)
    assert hits
    assert all(h["retrieval_mode"] == "baseline_naive" for h in hits)
    assert all(not h["has_table"] for h in hits)
