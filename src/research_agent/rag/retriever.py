from __future__ import annotations

import re
from typing import Any

from research_agent.db.store import ResearchStore
from research_agent.rag.embeddings import LocalHashEmbedder, cosine_similarity


TOKEN_RE = re.compile(r"[0-9A-Za-z가-힣]+")


def _build_fts_query(query: str) -> str:
    tokens = [t for t in TOKEN_RE.findall(query) if len(t) >= 2]
    if not tokens:
        return ""
    # OR-join sanitized terms for recall; BM25 ranks multi-term matches highest
    unique = list(dict.fromkeys(tokens))[:12]
    return " OR ".join(f'"{t}"' for t in unique)


class HybridRetriever:
    """Compares Baseline Naive Vector RAG (naive PDF/XLSX text) vs. Hybrid RRF RAG (table-preserving)."""

    def __init__(self, store: ResearchStore, embedder: LocalHashEmbedder | None = None):
        self.store = store
        self.embedder = embedder or LocalHashEmbedder()

    def search_baseline_naive(
        self,
        query: str,
        corp_name: str | None = None,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Baseline: vector-only retrieval over naive flat-text chunks."""
        q_vec = self.embedder.embed(query)
        candidates = self.store.get_all_chunks(parser_mode="naive", corp_name=corp_name)
        scored = []
        for c in candidates:
            sim = cosine_similarity(q_vec, c["embedding"])
            scored.append((sim, c))
        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, item in scored[:top_k]:
            results.append(
                {
                    "chunk_id": item["id"],
                    "corp_name": item["corp_name"],
                    "file_name": item["file_name"],
                    "page_or_sheet": item["page_or_sheet"],
                    "section_title": item["section_title"],
                    "has_table": bool(item["has_table"]),
                    "score": round(score, 4),
                    "retrieval_mode": "baseline_naive",
                    "content": item["content"],
                }
            )
        return results

    def search_hybrid(
        self,
        query: str,
        corp_name: str | None = None,
        top_k: int = 4,
        rrf_k: int = 60,
    ) -> list[dict[str, Any]]:
        """Hybrid RAG: Reciprocal Rank Fusion over SQLite FTS5 BM25 + Vector Similarity on table-preserving chunks."""
        q_vec = self.embedder.embed(query)
        candidates = self.store.get_all_chunks(parser_mode="table_preserving", corp_name=corp_name)
        if not candidates:
            return []

        by_id = {c["id"]: c for c in candidates}

        # 1. Vector ranking
        vec_scored = sorted(
            ((cosine_similarity(q_vec, c["embedding"]), c["id"]) for c in candidates),
            key=lambda x: x[0],
            reverse=True,
        )
        vec_rank = {cid: rank for rank, (_, cid) in enumerate(vec_scored, start=1)}

        # 2. FTS5 BM25 keyword ranking
        fts_rank: dict[int, int] = {}
        fts_query = _build_fts_query(query)
        if fts_query:
            try:
                fts_hits = self.store.search_fts(
                    fts_query=fts_query,
                    parser_mode="table_preserving",
                    corp_name=corp_name,
                    limit=max(top_k * 3, 12),
                )
                for rank, hit in enumerate(fts_hits, start=1):
                    fts_rank[hit["id"]] = rank
            except Exception:
                pass

        # 3. Reciprocal Rank Fusion (RRF) with small table boost when numeric/financial query detected
        numeric_intent = any(
            kw in query
            for kw in ("매출", "영업이익", "부채", "재고", "비중", "HBM", "CapEx", "투자", "마진", "실적", "표", "수치")
        )

        fused = []
        for cid, item in by_id.items():
            score = 0.0
            if cid in vec_rank:
                score += 1.0 / (rrf_k + vec_rank[cid])
            if cid in fts_rank:
                score += 1.25 / (rrf_k + fts_rank[cid])
            if numeric_intent and item["has_table"]:
                score += 0.0025
            fused.append((score, item))

        fused.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, item in fused[:top_k]:
            results.append(
                {
                    "chunk_id": item["id"],
                    "corp_name": item["corp_name"],
                    "file_name": item["file_name"],
                    "page_or_sheet": item["page_or_sheet"],
                    "section_title": item["section_title"],
                    "has_table": bool(item["has_table"]),
                    "score": round(score, 5),
                    "retrieval_mode": "hybrid_rrf_table_preserving",
                    "content": item["content"],
                }
            )
        return results
