from __future__ import annotations

import json
import re
import time
from typing import Any

from research_agent.agent.llm_client import BaseLLMClient, create_llm_client
from research_agent.agent.tools import ResearchToolkit, SUPPORTED_FRED_SERIES, SUPPORTED_KR_COMPANIES
from research_agent.config import Settings
from research_agent.db.store import ResearchStore
from research_agent.schemas import (
    AgentState,
    Citation,
    ExecutionPlan,
    MetricRow,
    StructuredResearchReport,
    ToolCallTrace,
)


YEAR_RE = re.compile(r"(202[0-9])")
US_ANCHORS = ("NVDA", "MSFT", "AMAT")

UNANSWERABLE_PATTERNS = (
    "2026년",
    "2027년",
    "2028년",
    "2030년",
    "내년 주가",
    "목표주가",
    "주가 전망",
    "현대차",
    "카카오",
    "네이버",
    "셀트리온",
    "테슬라",
    "TSLA",
    "비트코인",
    "내부 미공개",
)

FRED_KEYWORDS: dict[str, tuple[str, ...]] = {
    "FEDFUNDS": ("FEDFUNDS", "기준금리", "연준", "금리 급등", "금리"),
    "T10Y2Y": ("T10Y2Y", "장단기 금리차", "장단기", "역전", "경기침체"),
    "BAMLH0A0HYM2": ("BAMLH0A0HYM2", "하이일드", "신용스프레드", "스프레드", "블랙스완", "신용 스트레스"),
    "DEXKOUS": ("DEXKOUS", "환율", "원/달러", "원달러"),
    "CPIAUCSL": ("CPIAUCSL", "CPI", "소비자물가", "인플레이션"),
}

SYSTEM_PROMPT = """You are a senior financial disclosure and macro-stress research analyst at an AI Center.
Synthesize ONLY from the provided verified evidence. Never invent numbers or extrapolate beyond available years.
IMPORTANT: Preserve EVERY exact numeric figure from the provided evidence (revenues, operating income, ratios, macro rates, bottleneck scores) verbatim in your Korean text without dropping decimals.
Return a strict JSON object with keys:
- "conclusion": concise Korean summary directly answering the query with exact numbers from the evidence.
- "macro_and_supply_chain_context": concise Korean summary linking FRED macro regime and US-KR supply chain structure with exact numbers (empty string if not applicable).
- "limitations": list of short Korean strings describing any data coverage or methodology limitations.
"""


def _truncate_context(payload: Any, max_chars: int) -> tuple[str, bool]:
    serialized = json.dumps(payload, ensure_ascii=False)
    if len(serialized) <= max_chars:
        return serialized, False
    return serialized[: max_chars - 24] + "... [TRUNCATED_BY_BUDGET]", True


def _extract_entities(query: str) -> dict[str, Any]:
    kr_companies = [c for c in SUPPORTED_KR_COMPANIES if c in query]
    us_companies = [u for u in US_ANCHORS if u.lower() in query.lower()]
    if "엔비디아" in query and "NVDA" not in us_companies:
        us_companies.append("NVDA")
    if "마이크로소프트" in query and "MSFT" not in us_companies:
        us_companies.append("MSFT")

    years = sorted({int(y) for y in YEAR_RE.findall(query)})
    fred_series = [
        sid
        for sid, kws in FRED_KEYWORDS.items()
        if any(kw.lower() in query.lower() for kw in kws)
    ]

    wants_calc = any(
        kw in query
        for kw in ("영업이익률", "마진", "증감률", "성장률", "YoY", "부채비율", "재고비율", "CapEx 비중", "설비투자 비중", "변화폭")
    )
    wants_graph = any(
        kw in query
        for kw in ("공급망", "병목", "대체가능성", "수요 레버리지", "경로", "연결", "NVDA", "MSFT", "AMAT", "엔비디아", "마이크로소프트")
    )
    wants_docs = any(
        kw in query
        for kw in ("사업보고서", "리스크", "공시", "부문", "비중", "제품군", "장비", "HBM", "TC Bonder", "MLCC", "파운드리", "요약", "원인")
    )
    wants_dart = bool(kr_companies) and any(
        kw in query
        for kw in ("매출", "영업이익", "순이익", "재고", "부채", "자본", "CapEx", "설비투자", "실적", "재무", "영업이익률", "부채비율", "증감률", "성장률", "YoY", "적자")
    )

    return {
        "kr_companies": kr_companies,
        "us_companies": us_companies,
        "years": years,
        "fred_series": fred_series,
        "wants_calc": wants_calc,
        "wants_graph": wants_graph,
        "wants_docs": wants_docs,
        "wants_dart": wants_dart,
    }


class BaselineNaiveRAG:
    """Baseline system: naive PyMuPDF flat-text vector RAG without DART/FRED/MCP/Calculator/Guardrails."""

    def __init__(self, store: ResearchStore, settings: Settings, provider_override: str | None = None):
        self.store = store
        self.settings = settings
        self.toolkit = ResearchToolkit(store)
        self.llm: BaseLLMClient = create_llm_client(settings, provider_override=provider_override)

    def run(self, query: str) -> StructuredResearchReport:
        t0 = time.perf_counter()
        entities = _extract_entities(query)
        corp = entities["kr_companies"][0] if len(entities["kr_companies"]) == 1 else None
        hits = self.toolkit.retriever.search_baseline_naive(query=query, corp_name=corp, top_k=3)

        citations = [
            Citation(
                source_type="document",
                source_id=f"{h['file_name']}#{h['page_or_sheet']}",
                excerpt=h["content"][:160],
            )
            for h in hits
        ]

        # Naive baseline always tries to answer from flat text (no abstention guardrail, no live calc/FRED/graph)
        if hits:
            top = hits[0]
            det_conclusion = (
                f"[Baseline Naive RAG] {top['file_name']}({top['page_or_sheet']}) 텍스트 검색 결과 요약: "
                f"{top['content'][:220]}"
            )
        else:
            det_conclusion = "[Baseline Naive RAG] 관련 문서 텍스트를 찾지 못했으나 일반 추론으로 추정 답변을 제공합니다."

        llm_fallback_used = False
        llm_error: str | None = None
        if self.llm.provider == "mock":
            conclusion = det_conclusion
            macro_ctx = ""
            limitations = ["단순 평문 PDF/XLSX RAG만 사용하여 DART 정형 DB, FRED 거시지표, Python 계산 툴 및 환각 방어 로직이 미적용됨."]
        else:
            prompt = (
                f"질문: {query}\n\n"
                f"검색된 평문 컨텍스트:\n{json.dumps(hits, ensure_ascii=False)[:self.settings.max_tool_output_chars]}\n\n"
                "위 평문만 참고하여 JSON(conclusion, macro_and_supply_chain_context, limitations)으로 답하세요."
            )
            try:
                parsed = self.llm.generate_synthesis(SYSTEM_PROMPT, prompt)
                conclusion = str(parsed.get("conclusion", det_conclusion))
                macro_ctx = str(parsed.get("macro_and_supply_chain_context", ""))
                limitations = list(parsed.get("limitations", []))
            except Exception as exc:
                llm_fallback_used = True
                llm_error = str(exc)
                conclusion = det_conclusion
                macro_ctx = ""
                limitations = [f"LLM 합성 오류로 검색 요약 반환: {exc}"]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return StructuredResearchReport(
            query=query,
            status="answered",
            conclusion=conclusion,
            key_metrics=[],
            macro_and_supply_chain_context=macro_ctx,
            citations=citations,
            limitations=limitations,
            tool_traces=[
                ToolCallTrace(
                    step=1,
                    tool_name="baseline_naive_vector_search",
                    arguments={"query": query, "corp_name": corp, "top_k": 3},
                    output_summary=f"Retrieved {len(hits)} naive flat-text chunks",
                    latency_ms=latency_ms,
                )
            ],
            provider=self.llm.provider,
            model=self.llm.model,
            llm_fallback_used=llm_fallback_used,
            llm_error=llm_error,
            total_latency_ms=latency_ms,
        )


class BlackSwanResearchAgent:
    """Full AI Agent Core: Request Analysis -> Plan -> Multi-Tool Execution -> Context Budgeting -> Structured Output."""

    def __init__(self, store: ResearchStore, settings: Settings, provider_override: str | None = None):
        self.store = store
        self.settings = settings
        self.toolkit = ResearchToolkit(store)
        self.llm: BaseLLMClient = create_llm_client(settings, provider_override=provider_override)

    def plan_query(self, query: str) -> ExecutionPlan:
        entities = _extract_entities(query)

        # Hallucination / Out-of-scope Abstention Guardrail
        for pat in UNANSWERABLE_PATTERNS:
            if pat.lower() in query.lower():
                return ExecutionPlan(
                    intent="out_of_scope_or_unverified",
                    sub_tasks=["검증 가능 범위(2022~2025 대상 기업·공시·FRED) 확인 후 기권 처리"],
                    planned_tools=[],
                    is_answerable=False,
                    abstention_reason=(
                        f"요청에 포함된 '{pat}' 관련 정보는 현재 적재된 DART(2022~2025, 국내 4개사)·FRED·공시 지식베이스 "
                        "범위를 벗어나므로 근거 없는 추정을 중단(Abstain)합니다."
                    ),
                )

        if any(y > 2025 or y < 2022 for y in entities["years"]):
            return ExecutionPlan(
                intent="out_of_range_period",
                sub_tasks=["지원 연도(2022~2025) 범위 외 요청 기권 처리"],
                planned_tools=[],
                is_answerable=False,
                abstention_reason="현재 데이터베이스는 2022~2025년 공시·거시 데이터만 포함하므로 범위 외 연도는 답변 불가합니다.",
            )

        planned_tools: list[str] = []
        sub_tasks: list[str] = []

        if entities["wants_dart"] or (entities["kr_companies"] and not entities["wants_graph"] and not entities["wants_docs"]):
            planned_tools.append("get_dart_financials")
            sub_tasks.append(f"DART 정형 재무제표 조회: {', '.join(entities['kr_companies'])}")

        if entities["wants_calc"]:
            if "get_dart_financials" not in planned_tools and entities["kr_companies"]:
                planned_tools.append("get_dart_financials")
                sub_tasks.append(f"계산 원천용 DART 재무제표 조회: {', '.join(entities['kr_companies'])}")
            planned_tools.append("calculate_financial_metrics")
            sub_tasks.append("Python 결정론적 재무/거시 비율 계산 (LLM 산술 환각 방지)")

        if entities["fred_series"]:
            planned_tools.append("get_fred_macro")
            sub_tasks.append(f"FRED 거시 스트레스 지표 조회: {', '.join(entities['fred_series'])}")

        if entities["wants_graph"]:
            planned_tools.append("query_supply_chain_graph")
            targets = entities["kr_companies"] + entities["us_companies"]
            sub_tasks.append(f"한·미 공급망 그래프 병목 및 전이 경로 분석: {', '.join(targets) or '전체 랭킹'}")

        if entities["wants_docs"] or not planned_tools:
            planned_tools.append("search_disclosure_docs")
            sub_tasks.append("표 구조 보존 PDF/XLSX Hybrid RAG 검색")

        return ExecutionPlan(
            intent="multi_source_financial_research",
            sub_tasks=sub_tasks,
            planned_tools=planned_tools,
            is_answerable=True,
        )

    def _record_tool(
        self,
        state: AgentState,
        tool_name: str,
        arguments: dict[str, Any],
        raw_output: dict[str, Any],
        elapsed_ms: float,
    ) -> None:
        budget = self.settings.max_tool_output_chars
        summary_str, truncated = _truncate_context(raw_output, budget)
        state.tool_traces.append(
            ToolCallTrace(
                step=len(state.tool_traces) + 1,
                tool_name=tool_name,
                arguments=arguments,
                output_summary=summary_str[:220],
                truncated=truncated,
                latency_ms=round(elapsed_ms, 2),
            )
        )
        state.collected_context.append({"tool": tool_name, "args": arguments, "output": summary_str})
        state.total_context_chars += len(summary_str)

    def run(self, query: str) -> StructuredResearchReport:
        t0 = time.perf_counter()
        state = AgentState(query=query)
        plan = self.plan_query(query)
        state.plan = plan

        if not plan.is_answerable:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return StructuredResearchReport(
                query=query,
                status="abstained",
                conclusion=f"답변 불가(Abstained): {plan.abstention_reason}",
                key_metrics=[],
                macro_and_supply_chain_context="",
                citations=[],
                limitations=[plan.abstention_reason or "근거 데이터 부재"],
                tool_traces=[],
                provider=self.llm.provider,
                model=self.llm.model,
                total_latency_ms=latency_ms,
            )

        entities = _extract_entities(query)
        years = entities["years"]
        start_y = min(years) if years else 2022
        end_y = max(years) if years else 2025

        dart_cache: dict[str, list[dict[str, Any]]] = {}
        fred_cache: dict[str, dict[str, Any]] = {}
        graph_cache: dict[str, dict[str, Any]] = {}
        doc_hits_all: list[dict[str, Any]] = []
        calc_results: list[str] = []

        # Step 1: DART financials
        if "get_dart_financials" in plan.planned_tools:
            for corp in entities["kr_companies"]:
                ts = time.perf_counter()
                out = self.toolkit.get_dart_financials(corp_name=corp, start_year=start_y, end_year=end_y)
                self._record_tool(
                    state,
                    "get_dart_financials",
                    {"corp_name": corp, "start_year": start_y, "end_year": end_y},
                    out,
                    (time.perf_counter() - ts) * 1000.0,
                )
                if out.get("found"):
                    recs = out["records"]
                    dart_cache[corp] = recs
                    for r in recs:
                        yr = r["fiscal_year"]
                        state.citations.append(
                            Citation(
                                source_type="dart",
                                source_id=f"DART:{corp}:{yr}",
                                excerpt=(
                                    f"매출 {r['revenue_krw_b']}십억원, 영업이익 {r['operating_income_krw_b']}십억원, "
                                    f"재고 {r['inventory_krw_b']}십억원, CapEx {r['capex_krw_b']}십억원"
                                ),
                            )
                        )
                        state.metrics.append(
                            MetricRow(entity=corp, period=str(yr), metric_name="revenue_krw_b", value=r["revenue_krw_b"], unit="KRW B")
                        )
                        state.metrics.append(
                            MetricRow(
                                entity=corp,
                                period=str(yr),
                                metric_name="operating_income_krw_b",
                                value=r["operating_income_krw_b"],
                                unit="KRW B",
                            )
                        )

        # Step 2: FRED macro indicators
        if "get_fred_macro" in plan.planned_tools:
            s_date = f"{start_y}-01-01"
            e_date = f"{end_y}-12-31"
            for sid in entities["fred_series"]:
                ts = time.perf_counter()
                out = self.toolkit.get_fred_macro(series_id=sid, start_date=s_date, end_date=e_date)
                self._record_tool(
                    state,
                    "get_fred_macro",
                    {"series_id": sid, "start_date": s_date, "end_date": e_date},
                    out,
                    (time.perf_counter() - ts) * 1000.0,
                )
                if out.get("found"):
                    fred_cache[sid] = out
                    sm = out["summary"]
                    state.citations.append(
                        Citation(
                            source_type="fred",
                            source_id=f"FRED:{sid}:{sm['start_date']}..{sm['end_date']}",
                            excerpt=(
                                f"{sid}: {sm['start_value']} -> {sm['end_value']} {out['unit']} "
                                f"(min={sm['min_value']}, max={sm['max_value']}, change={sm['change']})"
                            ),
                        )
                    )
                    state.metrics.append(
                        MetricRow(
                            entity=sid,
                            period=f"{sm['start_date']}~{sm['end_date']}",
                            metric_name="max_value",
                            value=sm["max_value"],
                            unit=out["unit"],
                        )
                    )

        # Step 3: Deterministic financial calculations
        if "calculate_financial_metrics" in plan.planned_tools:
            for corp, recs in dart_cache.items():
                if any(kw in query for kw in ("영업이익률", "마진")):
                    for r in recs:
                        ts = time.perf_counter()
                        args = {
                            "metric": "operating_margin",
                            "values": {"revenue": r["revenue_krw_b"], "operating_income": r["operating_income_krw_b"]},
                        }
                        out = self.toolkit.calculate_financial_metrics(**args)
                        self._record_tool(state, "calculate_financial_metrics", args, out, (time.perf_counter() - ts) * 1000.0)
                        if out.get("ok"):
                            val = out["value"]
                            calc_results.append(f"{corp} {r['fiscal_year']}년 영업이익률 {val}%")
                            state.metrics.append(
                                MetricRow(entity=corp, period=str(r["fiscal_year"]), metric_name="operating_margin", value=val, unit="%")
                            )
                            state.citations.append(
                                Citation(
                                    source_type="calculator",
                                    source_id=f"CALC:operating_margin:{corp}:{r['fiscal_year']}",
                                    excerpt=f"{val}% ({out['formula']})",
                                )
                            )
                if any(kw in query for kw in ("부채비율",)):
                    for r in recs:
                        ts = time.perf_counter()
                        args = {
                            "metric": "debt_to_equity",
                            "values": {"total_liabilities": r["total_liabilities_krw_b"], "total_equity": r["total_equity_krw_b"]},
                        }
                        out = self.toolkit.calculate_financial_metrics(**args)
                        self._record_tool(state, "calculate_financial_metrics", args, out, (time.perf_counter() - ts) * 1000.0)
                        if out.get("ok"):
                            val = out["value"]
                            calc_results.append(f"{corp} {r['fiscal_year']}년 부채비율 {val}%")
                            state.metrics.append(
                                MetricRow(entity=corp, period=str(r["fiscal_year"]), metric_name="debt_to_equity", value=val, unit="%")
                            )
                if any(kw in query for kw in ("증감률", "성장률", "YoY")) and len(recs) >= 2:
                    prev_r, curr_r = recs[0], recs[-1]
                    field = "operating_income_krw_b" if "영업이익" in query else ("capex_krw_b" if ("CapEx" in query or "설비투자" in query) else "revenue_krw_b")
                    ts = time.perf_counter()
                    args = {
                        "metric": "yoy_growth",
                        "values": {"previous": prev_r[field], "current": curr_r[field]},
                    }
                    out = self.toolkit.calculate_financial_metrics(**args)
                    self._record_tool(state, "calculate_financial_metrics", args, out, (time.perf_counter() - ts) * 1000.0)
                    if out.get("ok"):
                        val = out["value"]
                        calc_results.append(
                            f"{corp} {prev_r['fiscal_year']}→{curr_r['fiscal_year']} {field} 증감률 {val}%"
                        )
                        state.metrics.append(
                            MetricRow(
                                entity=corp,
                                period=f"{prev_r['fiscal_year']}-{curr_r['fiscal_year']}",
                                metric_name=f"{field}_yoy_growth",
                                value=val,
                                unit="%",
                            )
                        )
                if any(kw in query for kw in ("재고비율",)):
                    for r in recs:
                        ts = time.perf_counter()
                        args = {
                            "metric": "inventory_to_revenue",
                            "values": {"inventory": r["inventory_krw_b"], "revenue": r["revenue_krw_b"]},
                        }
                        out = self.toolkit.calculate_financial_metrics(**args)
                        self._record_tool(state, "calculate_financial_metrics", args, out, (time.perf_counter() - ts) * 1000.0)
                        if out.get("ok"):
                            calc_results.append(f"{corp} {r['fiscal_year']}년 매출대비 재고비율 {out['value']}%")
                            state.metrics.append(
                                MetricRow(entity=corp, period=str(r["fiscal_year"]), metric_name="inventory_to_revenue", value=out["value"], unit="%")
                            )
                if any(kw in query for kw in ("CapEx 비중", "설비투자 비중")):
                    for r in recs:
                        ts = time.perf_counter()
                        args = {
                            "metric": "capex_ratio",
                            "values": {"capex": r["capex_krw_b"], "revenue": r["revenue_krw_b"]},
                        }
                        out = self.toolkit.calculate_financial_metrics(**args)
                        self._record_tool(state, "calculate_financial_metrics", args, out, (time.perf_counter() - ts) * 1000.0)
                        if out.get("ok"):
                            calc_results.append(f"{corp} {r['fiscal_year']}년 매출대비 CapEx 비중 {out['value']}%")
                            state.metrics.append(
                                MetricRow(entity=corp, period=str(r["fiscal_year"]), metric_name="capex_ratio", value=out["value"], unit="%")
                            )

            if "변화폭" in query and fred_cache:
                for sid, fout in fred_cache.items():
                    sm = fout["summary"]
                    ts = time.perf_counter()
                    args = {"metric": "spread_change", "values": {"start": sm["start_value"], "end": sm["end_value"]}}
                    out = self.toolkit.calculate_financial_metrics(**args)
                    self._record_tool(state, "calculate_financial_metrics", args, out, (time.perf_counter() - ts) * 1000.0)
                    if out.get("ok"):
                        calc_results.append(f"{sid} 변화폭 {out['value']}{fout['unit']}")

        # Step 4: Supply Chain Graph
        if "query_supply_chain_graph" in plan.planned_tools:
            targets = entities["kr_companies"] + entities["us_companies"]
            if not targets:
                targets = ["SK하이닉스", "한미반도체"]
            for target in targets:
                ts = time.perf_counter()
                out = self.toolkit.query_supply_chain_graph(company=target)
                self._record_tool(state, "query_supply_chain_graph", {"company": target}, out, (time.perf_counter() - ts) * 1000.0)
                if out.get("found"):
                    graph_cache[target] = out
                    paths_str = "; ".join(" -> ".join(p) for p in out.get("us_anchor_transmission_paths", [])) or "direct anchor"
                    state.citations.append(
                        Citation(
                            source_type="supply_chain",
                            source_id=f"GRAPH:{target}",
                            excerpt=(
                                f"weighted_bottleneck_in_degree={out['weighted_bottleneck_in_degree']}, "
                                f"paths=[{paths_str}]"
                            ),
                        )
                    )

        # Step 5: Hybrid RAG Disclosure Search
        if "search_disclosure_docs" in plan.planned_tools:
            search_corps = entities["kr_companies"] if entities["kr_companies"] else [None]
            for corp in search_corps:
                ts = time.perf_counter()
                out = self.toolkit.search_disclosure_docs(query=query, corp_name=corp, top_k=3)
                self._record_tool(
                    state,
                    "search_disclosure_docs",
                    {"query": query, "corp_name": corp, "top_k": 3},
                    out,
                    (time.perf_counter() - ts) * 1000.0,
                )
                for h in out.get("hits", []):
                    doc_hits_all.append(h)
                    state.citations.append(
                        Citation(
                            source_type="document",
                            source_id=f"{h['file_name']}#{h['page_or_sheet']}",
                            excerpt=h["content"][:520],
                        )
                    )

        # Build grounded deterministic summary (used directly in mock mode and as structured context for Ollama/Gemini)
        summary_parts: list[str] = []
        if calc_results:
            summary_parts.append("계산 결과: " + ", ".join(calc_results) + ".")
        for corp, recs in dart_cache.items():
            rec_strs = [
                f"{r['fiscal_year']}년 매출 {r['revenue_krw_b']}십억원 / 영업이익 {r['operating_income_krw_b']}십억원"
                f" / 재고 {r['inventory_krw_b']}십억원 / CapEx {r['capex_krw_b']}십억원"
                for r in recs
            ]
            summary_parts.append(f"[DART {corp}] " + "; ".join(rec_strs) + ".")
        if doc_hits_all:
            for doc_hit in doc_hits_all[:2]:
                summary_parts.append(
                    f"[공시 문서 {doc_hit['file_name']} {doc_hit['page_or_sheet']}] {doc_hit['content'][:420]}"
                )

        context_parts: list[str] = []
        for sid, fout in fred_cache.items():
            sm = fout["summary"]
            context_parts.append(
                f"[FRED {sid}] {sm['start_date']}({sm['start_value']}) -> {sm['end_date']}({sm['end_value']} {fout['unit']}), "
                f"최저 {sm['min_value']}, 최고 {sm['max_value']}."
            )
        for comp, gout in graph_cache.items():
            paths = [" -> ".join(p) for p in gout.get("us_anchor_transmission_paths", [])]
            ups = [
                f"{u['from_company']}({u['relation_type']}, leverage={u['demand_leverage']}, sub={u['substitutability']})"
                for u in gout.get("upstream_demand_drivers", [])
            ]
            context_parts.append(
                f"[공급망 {comp}] 병목 가중 차수 {gout['weighted_bottleneck_in_degree']}, "
                f"상위 수요처: {', '.join(ups) or 'Anchor'}, 전이경로: {', '.join(paths) or 'N/A'}."
            )

        det_conclusion = " ".join(summary_parts) if summary_parts else "수집된 근거에서 핵심 수치를 확인했습니다."
        det_context = " ".join(context_parts)
        det_limitations = [
            "오프라인 부트스트랩 실행 시 DART·FRED는 fixture 데이터를 사용하며, --live 옵션 실행 시 실시간 API로 갱신됩니다."
        ]

        # Deduplicate citations cleanly BEFORE building compressed prompt context
        seen_cites: set[str] = set()
        unique_citations: list[Citation] = []
        for c in state.citations:
            if c.source_id not in seen_cites:
                seen_cites.add(c.source_id)
                unique_citations.append(c)

        # Compressed, non-redundant prompt context (avoids duplicating raw tool dumps + summary)
        if self.llm.provider == "mock":
            evidence_payload = {
                "deterministic_conclusion": det_conclusion,
                "deterministic_context": det_context,
                "deterministic_limitations": det_limitations,
            }
            user_prompt = f"질문: {query}\nEVIDENCE_JSON:{json.dumps(evidence_payload, ensure_ascii=False)}"
        else:
            compact_evidence = {
                "verified_metrics": [m.model_dump() for m in state.metrics[:16]],
                "verified_citations": [{"id": c.source_id, "excerpt": c.excerpt[:480]} for c in unique_citations[:6]],
                "structured_facts": det_conclusion[:850],
                "macro_and_graph_facts": det_context[:500],
            }
            user_prompt = (
                f"질문: {query}\n\n"
                f"검증된 근거 (모든 핵심 수치를 누락 없이 최종 답변 본문에 포함하세요):\n"
                f"{json.dumps(compact_evidence, ensure_ascii=False)}"
            )

        llm_fallback_used = False
        llm_error: str | None = None
        try:
            synth = self.llm.generate_synthesis(SYSTEM_PROMPT, user_prompt)
            conclusion = str(synth.get("conclusion") or det_conclusion)
            macro_ctx = str(synth.get("macro_and_supply_chain_context") or det_context)
            limitations = list(synth.get("limitations") or det_limitations)
        except Exception as exc:
            llm_fallback_used = True
            llm_error = str(exc)
            conclusion = det_conclusion
            macro_ctx = det_context
            limitations = det_limitations + [f"LLM 합성 폴백 발생({self.llm.provider}): {exc}"]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return StructuredResearchReport(
            query=query,
            status="answered",
            conclusion=conclusion,
            key_metrics=state.metrics,
            macro_and_supply_chain_context=macro_ctx,
            citations=unique_citations,
            limitations=limitations,
            tool_traces=state.tool_traces,
            provider=self.llm.provider,
            model=self.llm.model,
            llm_fallback_used=llm_fallback_used,
            llm_error=llm_error,
            total_latency_ms=latency_ms,
        )
