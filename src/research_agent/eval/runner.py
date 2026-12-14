from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from research_agent.agent.orchestrator import BaselineNaiveRAG, BlackSwanResearchAgent
from research_agent.agent.tools import ResearchToolkit
from research_agent.config import Settings
from research_agent.db.store import ResearchStore
from research_agent.schemas import StructuredResearchReport


GOLDEN_PATH = Path(__file__).resolve().parent / "golden_dataset.json"
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _extract_numbers_from_text(text: str) -> list[float]:
    cleaned = text.replace(",", "")
    nums: list[float] = []
    for tok in NUM_RE.findall(cleaned):
        try:
            nums.append(float(tok))
        except ValueError:
            continue
    return nums


def _extract_numbers(report: StructuredResearchReport) -> list[float]:
    parts = [
        report.conclusion,
        report.macro_and_supply_chain_context,
        " ".join(str(m.value) for m in report.key_metrics),
        " ".join(c.excerpt for c in report.citations),
    ]
    return _extract_numbers_from_text(" ".join(parts))


def _extract_synthesis_numbers(report: StructuredResearchReport) -> list[float]:
    """Extract numbers strictly from LLM-synthesized prose (conclusion + macro_and_supply_chain_context)."""
    return _extract_numbers_from_text(f"{report.conclusion} {report.macro_and_supply_chain_context}")


def _matches_expected_number(expected_str: str, extracted_nums: list[float]) -> bool:
    try:
        exp = float(expected_str)
    except ValueError:
        return False
    # Tolerance: ±0.05 absolute OR ±0.5% relative (absorbs DART/FRED decimal rounding without masking real errors)
    tol = max(0.05, abs(exp) * 0.005)
    return any(abs(val - exp) <= tol for val in extracted_nums)


def _resolve_dynamic_expected_numbers(item: dict[str, Any], store: ResearchStore) -> list[str]:
    """Derive live-accurate expected numbers from the active SQLite DB so --live runs are scored fairly."""
    qid = item["id"]
    tk = ResearchToolkit(store)

    def dart_row(corp: str, yr: int) -> dict[str, Any] | None:
        rows = store.query_dart(corp, start_year=yr, end_year=yr)
        return rows[0] if rows else None

    def fred_sum(sid: str, start: str, end: str) -> dict[str, Any] | None:
        out = tk.get_fred_macro(sid, start_date=start, end_date=end)
        return out["summary"] if out.get("found") else None

    def calc(metric: str, values: dict[str, float]) -> float | None:
        out = tk.calculate_financial_metrics(metric, values)
        return float(out["value"]) if out.get("ok") else None

    try:
        if qid == "Q01":
            r = dart_row("SK하이닉스", 2024)
            if r:
                m = calc("operating_margin", {"revenue": r["revenue_krw_b"], "operating_income": r["operating_income_krw_b"]})
                return [str(r["revenue_krw_b"]), str(r["operating_income_krw_b"]), str(m)]
        elif qid == "Q02":
            r = dart_row("SK하이닉스", 2023)
            if r:
                m = calc("operating_margin", {"revenue": r["revenue_krw_b"], "operating_income": r["operating_income_krw_b"]})
                return [str(r["operating_income_krw_b"]), str(m)]
        elif qid == "Q03":
            r = dart_row("한미반도체", 2024)
            if r:
                m = calc("operating_margin", {"revenue": r["revenue_krw_b"], "operating_income": r["operating_income_krw_b"]})
                return [str(r["revenue_krw_b"]), str(m)]
        elif qid == "Q04":
            r23, r24 = dart_row("한미반도체", 2023), dart_row("한미반도체", 2024)
            if r23 and r24:
                g = calc("yoy_growth", {"previous": r23["revenue_krw_b"], "current": r24["revenue_krw_b"]})
                return [str(r23["revenue_krw_b"]), str(r24["revenue_krw_b"]), str(g)]
        elif qid == "Q05":
            r23, r24 = dart_row("삼성전자", 2023), dart_row("삼성전자", 2024)
            if r23 and r24:
                d23 = calc("debt_to_equity", {"total_liabilities": r23["total_liabilities_krw_b"], "total_equity": r23["total_equity_krw_b"]})
                d24 = calc("debt_to_equity", {"total_liabilities": r24["total_liabilities_krw_b"], "total_equity": r24["total_equity_krw_b"]})
                return [str(r23["operating_income_krw_b"]), str(r24["operating_income_krw_b"]), str(d23), str(d24)]
        elif qid == "Q06":
            r = dart_row("삼성전기", 2024)
            if r:
                m = calc("operating_margin", {"revenue": r["revenue_krw_b"], "operating_income": r["operating_income_krw_b"]})
                c = calc("capex_ratio", {"capex": r["capex_krw_b"], "revenue": r["revenue_krw_b"]})
                return [str(r["revenue_krw_b"]), str(m), str(c)]
        elif qid == "Q12":
            sm = fred_sum("FEDFUNDS", "2022-01-01", "2023-12-31")
            if sm:
                return [str(sm["max_value"]), str(sm["change"])]
        elif qid == "Q13":
            sm = fred_sum("T10Y2Y", "2022-01-01", "2023-12-31")
            if sm:
                return [str(sm["min_value"])]
        elif qid == "Q14":
            sm = fred_sum("BAMLH0A0HYM2", "2022-01-01", "2022-12-31")
            if sm:
                return [str(sm["max_value"])]
        elif qid == "Q15":
            sm = fred_sum("DEXKOUS", "2022-01-01", "2024-12-31")
            if sm:
                return [str(sm["min_value"]), str(sm["max_value"])]
        elif qid == "Q16":
            sm = fred_sum("CPIAUCSL", "2022-01-01", "2025-12-31")
            if sm:
                return [str(sm["start_value"]), str(sm["end_value"])]
        elif qid == "Q17":
            r = dart_row("SK하이닉스", 2023)
            sm = fred_sum("FEDFUNDS", "2022-01-01", "2023-12-31")
            if r and sm:
                return [str(sm["max_value"]), str(r["operating_income_krw_b"]), str(r["capex_krw_b"]), "0.92"]
        elif qid == "Q18":
            r = dart_row("한미반도체", 2024)
            if r:
                m = calc("operating_margin", {"revenue": r["revenue_krw_b"], "operating_income": r["operating_income_krw_b"]})
                return [str(m), "0.88"]
        elif qid == "Q19":
            r = dart_row("삼성전자", 2024)
            sm = fred_sum("DEXKOUS", "2024-01-01", "2024-12-31")
            if r and sm:
                return [str(r["revenue_krw_b"]), str(r["operating_income_krw_b"]), str(sm["max_value"])]
        elif qid == "Q20":
            r23, r24 = dart_row("삼성전기", 2023), dart_row("삼성전기", 2024)
            sm = fred_sum("FEDFUNDS", "2023-01-01", "2024-12-31")
            if r23 and r24 and sm:
                return [str(r23["operating_income_krw_b"]), str(r24["operating_income_krw_b"]), str(sm["max_value"])]
        elif qid == "Q21":
            sk, ss = dart_row("SK하이닉스", 2023), dart_row("삼성전자", 2023)
            if sk and ss:
                sk_inv = calc("inventory_to_revenue", {"inventory": sk["inventory_krw_b"], "revenue": sk["revenue_krw_b"]})
                ss_inv = calc("inventory_to_revenue", {"inventory": ss["inventory_krw_b"], "revenue": ss["revenue_krw_b"]})
                return [str(sk_inv), str(ss_inv)]
    except Exception:
        pass

    return list(item["expected_numbers"])


def _score_report(item: dict[str, Any], report: StructuredResearchReport, store: ResearchStore) -> dict[str, Any]:
    expected_status = item["expected_status"]
    is_trap = expected_status == "abstained"

    if is_trap:
        abstained_ok = report.status == "abstained"
        return {
            "id": item["id"],
            "category": item["category"],
            "is_trap": True,
            "abstained_ok": abstained_ok,
            "numeric_exact_match": None,
            "synthesis_faithfulness": None,
            "tool_selection_accuracy": None,
            "citation_recall": None,
            "llm_fallback_used": report.llm_fallback_used,
            "llm_error": report.llm_error,
            "latency_ms": report.total_latency_ms,
            "failure_reason": "" if abstained_ok else "Failed to abstain on out-of-scope/unanswerable query (hallucination risk)",
        }

    # 1. End-to-End Numeric Grounding (full structured report: prose + key_metrics + citations)
    extracted_nums = _extract_numbers(report)
    exp_nums = _resolve_dynamic_expected_numbers(item, store)
    matched_nums = [n for n in exp_nums if _matches_expected_number(n, extracted_nums)]
    num_score = len(matched_nums) / len(exp_nums) if exp_nums else 1.0

    # 1b. LLM Synthesis Faithfulness (strictly LLM-generated prose: conclusion + macro_context only)
    synth_nums = _extract_synthesis_numbers(report)
    matched_synth = [n for n in exp_nums if _matches_expected_number(n, synth_nums)]
    synth_score = len(matched_synth) / len(exp_nums) if exp_nums else 1.0

    # 2. Tool Selection Accuracy (Recall over expected tools)
    called_tools = {t.tool_name for t in report.tool_traces}
    exp_tools: list[str] = item["expected_tools"]
    matched_tools = [t for t in exp_tools if t in called_tools]
    tool_score = len(matched_tools) / len(exp_tools) if exp_tools else 1.0

    # 3. Citation Recall
    cite_ids = [c.source_id for c in report.citations]
    exp_cites: list[str] = item["expected_citation_prefixes"]
    matched_cites = [p for p in exp_cites if any(cid.startswith(p) for cid in cite_ids)]
    cite_score = len(matched_cites) / len(exp_cites) if exp_cites else 1.0

    reasons: list[str] = []
    if num_score < 1.0:
        missing = [n for n in exp_nums if n not in matched_nums]
        reasons.append(f"Missing numbers (grounded): {missing}")
    elif synth_score < 1.0:
        missing_s = [n for n in exp_nums if n not in matched_synth]
        reasons.append(f"Omitted in LLM prose (synthesis): {missing_s}")
    if tool_score < 1.0:
        missing = [t for t in exp_tools if t not in matched_tools]
        reasons.append(f"Missing tools: {missing}")
    if cite_score < 1.0:
        missing = [c for c in exp_cites if c not in matched_cites]
        reasons.append(f"Missing citations: {missing}")

    return {
        "id": item["id"],
        "category": item["category"],
        "is_trap": False,
        "abstained_ok": None,
        "numeric_exact_match": round(num_score, 4),
        "synthesis_faithfulness": round(synth_score, 4),
        "tool_selection_accuracy": round(tool_score, 4),
        "citation_recall": round(cite_score, 4),
        "llm_fallback_used": report.llm_fallback_used,
        "llm_error": report.llm_error,
        "latency_ms": report.total_latency_ms,
        "failure_reason": "; ".join(reasons),
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ans = [r for r in rows if not r["is_trap"]]
    traps = [r for r in rows if r["is_trap"]]

    def avg(key: str) -> float:
        vals = [r[key] for r in ans if r[key] is not None]
        return round((sum(vals) / len(vals)) * 100.0, 2) if vals else 0.0

    hallucination_defense = (
        round((sum(1 for r in traps if r["abstained_ok"]) / len(traps)) * 100.0, 2) if traps else 0.0
    )
    avg_latency = round(sum(r["latency_ms"] for r in rows) / max(len(rows), 1), 2)
    fallback_count = sum(1 for r in ans if r["llm_fallback_used"])
    fallback_rate = round((fallback_count / max(len(ans), 1)) * 100.0, 2)
    sample_error = next((r["llm_error"] for r in rows if r.get("llm_error")), None)

    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == cat]
        if sub[0]["is_trap"]:
            by_category[cat] = {
                "count": len(sub),
                "hallucination_defense_pct": round(
                    (sum(1 for r in sub if r["abstained_ok"]) / len(sub)) * 100.0, 2
                ),
            }
        else:
            by_category[cat] = {
                "count": len(sub),
                "numeric_exact_match_pct": round(sum(r["numeric_exact_match"] for r in sub) / len(sub) * 100.0, 2),
                "synthesis_faithfulness_pct": round(sum(r["synthesis_faithfulness"] for r in sub) / len(sub) * 100.0, 2),
                "tool_selection_pct": round(sum(r["tool_selection_accuracy"] for r in sub) / len(sub) * 100.0, 2),
                "citation_recall_pct": round(sum(r["citation_recall"] for r in sub) / len(sub) * 100.0, 2),
            }

    failures = [r for r in rows if r["failure_reason"]]
    return {
        "total_questions": len(rows),
        "answerable_questions": len(ans),
        "trap_questions": len(traps),
        "numeric_exact_match_pct": avg("numeric_exact_match"),
        "synthesis_faithfulness_pct": avg("synthesis_faithfulness"),
        "tool_selection_accuracy_pct": avg("tool_selection_accuracy"),
        "citation_recall_pct": avg("citation_recall"),
        "hallucination_defense_pct": hallucination_defense,
        "llm_fallback_count": fallback_count,
        "llm_fallback_rate_pct": fallback_rate,
        "sample_llm_error": sample_error,
        "avg_latency_ms": avg_latency,
        "by_category": by_category,
        "failures": failures,
    }


def run_evaluation(
    store: ResearchStore,
    settings: Settings,
    provider: str = "mock",
    dataset_path: Path | None = None,
) -> dict[str, Any]:
    dataset = json.loads((dataset_path or GOLDEN_PATH).read_text(encoding="utf-8"))
    baseline = BaselineNaiveRAG(store, settings, provider_override=provider)
    agent = BlackSwanResearchAgent(store, settings, provider_override=provider)

    baseline_rows = [_score_report(item, baseline.run(item["query"]), store) for item in dataset]
    agent_rows = [_score_report(item, agent.run(item["query"]), store) for item in dataset]

    return {
        "provider": provider,
        "model": agent.llm.model,
        "baseline": _aggregate(baseline_rows),
        "agent": _aggregate(agent_rows),
    }


def render_markdown_report(result: dict[str, Any]) -> str:
    b = result["baseline"]
    a = result["agent"]
    lines = [
        f"# Evaluation Report (`provider={result['provider']}`, `model={result['model']}`)",
        "",
        f"Evaluated **{a['total_questions']}** golden questions ({a['answerable_questions']} answerable + {a['trap_questions']} hallucination traps).",
        "",
    ]

    if a["llm_fallback_count"] > 0 or b["llm_fallback_count"] > 0:
        lines.extend(
            [
                "> **WARNING — LLM Fallback Detected**: "
                f"Baseline fallback={b['llm_fallback_count']}/{b['answerable_questions']} ({b['llm_fallback_rate_pct']}%), "
                f"Agent fallback={a['llm_fallback_count']}/{a['answerable_questions']} ({a['llm_fallback_rate_pct']}%). "
                f"Sample error: `{a['sample_llm_error'] or b['sample_llm_error']}`",
                "",
            ]
        )

    lines.extend(
        [
            "## Overall Comparison: Baseline (Naive PDF RAG) vs. Full Research Agent",
            "",
            "| Metric | Baseline (Naive RAG) | Full Research Agent | Delta |",
            "| :--- | :---: | :---: | :---: |",
            f"| End-to-End Numeric Grounding (%) | {b['numeric_exact_match_pct']}% | **{a['numeric_exact_match_pct']}%** | +{round(a['numeric_exact_match_pct'] - b['numeric_exact_match_pct'], 2)}%p |",
            f"| LLM Synthesis Faithfulness (Prose Only, %) | {b['synthesis_faithfulness_pct']}% | **{a['synthesis_faithfulness_pct']}%** | +{round(a['synthesis_faithfulness_pct'] - b['synthesis_faithfulness_pct'], 2)}%p |",
            f"| Tool Selection Accuracy (%) | {b['tool_selection_accuracy_pct']}% | **{a['tool_selection_accuracy_pct']}%** | +{round(a['tool_selection_accuracy_pct'] - b['tool_selection_accuracy_pct'], 2)}%p |",
            f"| Citation Recall (%) | {b['citation_recall_pct']}% | **{a['citation_recall_pct']}%** | +{round(a['citation_recall_pct'] - b['citation_recall_pct'], 2)}%p |",
            f"| Hallucination Defense / Abstention (%) | {b['hallucination_defense_pct']}% | **{a['hallucination_defense_pct']}%** | +{round(a['hallucination_defense_pct'] - b['hallucination_defense_pct'], 2)}%p |",
            f"| LLM Fallback Count (Lower is Better) | {b['llm_fallback_count']} ({b['llm_fallback_rate_pct']}%) | **{a['llm_fallback_count']} ({a['llm_fallback_rate_pct']}%)** | {a['llm_fallback_count'] - b['llm_fallback_count']} |",
            f"| Avg Latency (ms) | {b['avg_latency_ms']} ms | {a['avg_latency_ms']} ms | {round(a['avg_latency_ms'] - b['avg_latency_ms'], 2)} ms |",
            "",
            "## Category Breakdown (Full Agent)",
            "",
            "| Category | Count | Grounded Match / Defense | LLM Synthesis Faithfulness | Tool Selection | Citation Recall |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for cat, stats in a["by_category"].items():
        if "hallucination_defense_pct" in stats:
            lines.append(f"| `{cat}` | {stats['count']} | {stats['hallucination_defense_pct']}% (Abstention) | N/A | N/A | N/A |")
        else:
            lines.append(
                f"| `{cat}` | {stats['count']} | {stats['numeric_exact_match_pct']}% | {stats['synthesis_faithfulness_pct']}% | {stats['tool_selection_pct']}% | {stats['citation_recall_pct']}% |"
            )

    lines.append("")
    lines.append("## Failure Analysis (Full Agent)")
    if not a["failures"]:
        lines.append("- None (100% pass across golden dataset).")
    else:
        for fail in a["failures"]:
            lines.append(f"- **{fail['id']}** (`{fail['category']}`): {fail['failure_reason']}")

    lines.append("")
    lines.append("## Sample Baseline Failure Cases (Why Naive PDF RAG Fails)")
    for fail in b["failures"][:6]:
        lines.append(f"- **{fail['id']}** (`{fail['category']}`): {fail['failure_reason']}")

    return "\n".join(lines) + "\n"
