from __future__ import annotations

from research_agent.agent.orchestrator import BaselineNaiveRAG, BlackSwanResearchAgent
from research_agent.config import Settings
from research_agent.db.store import ResearchStore
from research_agent.eval.runner import render_markdown_report, run_evaluation


def test_agent_multi_hop_and_structured_output(store: ResearchStore, test_settings: Settings) -> None:
    agent = BlackSwanResearchAgent(store, test_settings, provider_override="mock")
    report = agent.run(
        "2022~2023년 미국 기준금리(FEDFUNDS) 급등기에 SK하이닉스의 영업이익률과 NVDA 공급망 병목 관계를 분석해 줘."
    )
    assert report.status == "answered"
    called = {t.tool_name for t in report.tool_traces}
    assert {"get_dart_financials", "get_fred_macro", "calculate_financial_metrics", "query_supply_chain_graph"}.issubset(called)
    assert any(c.source_id.startswith("DART:SK하이닉스") for c in report.citations)
    assert any(c.source_id.startswith("FRED:FEDFUNDS") for c in report.citations)
    assert any(c.source_id.startswith("GRAPH:SK하이닉스") for c in report.citations)


def test_agent_abstains_on_hallucination_trap(store: ResearchStore, test_settings: Settings) -> None:
    agent = BlackSwanResearchAgent(store, test_settings, provider_override="mock")
    report = agent.run("SK하이닉스의 2027년 예상 매출액과 목표주가를 알려줘.")
    assert report.status == "abstained"
    assert not report.tool_traces
    assert "Abstained" in report.conclusion or "답변 불가" in report.conclusion


def test_agent_enforces_context_budget(store: ResearchStore) -> None:
    tight = Settings(db_path=str(store.db_path), llm_provider="mock", max_tool_output_chars=120)
    agent = BlackSwanResearchAgent(store, tight, provider_override="mock")
    report = agent.run("삼성전자 2024년 사업보고서 리스크와 매출액을 알려줘.")
    assert report.tool_traces
    assert any(t.truncated for t in report.tool_traces)


def test_eval_harness_agent_outperforms_baseline(store: ResearchStore, test_settings: Settings) -> None:
    result = run_evaluation(store, test_settings, provider="mock")
    b = result["baseline"]
    a = result["agent"]

    assert a["total_questions"] == 26
    assert a["numeric_exact_match_pct"] > b["numeric_exact_match_pct"]
    assert a["synthesis_faithfulness_pct"] > b["synthesis_faithfulness_pct"]
    assert a["tool_selection_accuracy_pct"] > b["tool_selection_accuracy_pct"]
    assert a["citation_recall_pct"] > b["citation_recall_pct"]
    assert a["hallucination_defense_pct"] == 100.0
    assert b["hallucination_defense_pct"] == 0.0
    assert a["llm_fallback_count"] == 0
    assert b["llm_fallback_count"] == 0

    md = render_markdown_report(result)
    assert "Baseline (Naive RAG)" in md
    assert "Full Research Agent" in md
    assert "LLM Fallback Count" in md
    assert "LLM Synthesis Faithfulness" in md


def test_synthesis_faithfulness_catches_prose_omissions(store: ResearchStore) -> None:
    from research_agent.eval.runner import _score_report
    from research_agent.schemas import MetricRow, StructuredResearchReport

    item = {
        "id": "Q01",
        "category": "dart_financial_calc",
        "query": "SK하이닉스 2024년 매출액, 영업이익 및 영업이익률",
        "expected_status": "answered",
        "expected_tools": [],
        "expected_numbers": ["66193.0", "23467.3", "35.45"],
        "expected_citation_prefixes": [],
    }
    # Metrics contain the real numbers, but prose omitted them
    report = StructuredResearchReport(
        query=item["query"],
        status="answered",
        conclusion="SK하이닉스의 2024년 실적은 크게 개선되었습니다.",
        key_metrics=[
            MetricRow(entity="SK하이닉스", period="2024", metric_name="revenue_krw_b", value=66193.0, unit="KRW B"),
            MetricRow(entity="SK하이닉스", period="2024", metric_name="operating_income_krw_b", value=23467.3, unit="KRW B"),
            MetricRow(entity="SK하이닉스", period="2024", metric_name="operating_margin", value=35.45, unit="%"),
        ],
    )
    scored = _score_report(item, report, store)
    assert scored["numeric_exact_match"] == 1.0
    assert scored["synthesis_faithfulness"] == 0.0
    assert "Omitted in LLM prose" in scored["failure_reason"]
