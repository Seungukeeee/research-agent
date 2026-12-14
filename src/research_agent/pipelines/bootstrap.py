from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import openpyxl
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from research_agent.config import Settings
from research_agent.db.store import ResearchStore
from research_agent.parsers.chunker import chunk_pages
from research_agent.parsers.document_parser import parse_pdf, parse_xlsx
from research_agent.pipelines.dart_client import DartPipeline
from research_agent.pipelines.fred_client import FredPipeline
from research_agent.pipelines.supply_chain import SupplyChainGraph
from research_agent.rag.embeddings import LocalHashEmbedder


SAMPLE_DISCLOSURES: list[dict[str, Any]] = [
    {
        "corp_name": "SK하이닉스",
        "slug": "SKHynix",
        "summary_title": "SK하이닉스 사업보고서 핵심 요약 및 리스크 공시 (2022~2025)",
        "risk_paragraphs": [
            "1. 거시경제 및 메모리 다운사이클 리스크 (2022~2023): 미국 연방준비제도 기준금리 급등(FEDFUNDS 5% 상회) 및 IT 전방 수요 위축으로 2023년 메모리 판가가 급락하며 영업손실(-7,730.3십억원)을 기록함. 감산 및 CapEx 축소(19,010 -> 8,320십억원)로 재고자산 건전화를 추진함.",
            "2. AI 서버 및 HBM 공급망 병목 우위 (2024~2025): NVIDIA(NVDA) 및 Microsoft(MSFT) 등 글로벌 하이퍼스케일러의 AI 데이터센터 투자 확대로 HBM3 및 HBM3E 수요가 급증함. 2024년 매출 66,193.0십억원, 영업이익 23,467.3십억원으로 사상 최대 수준 반등. HBM 패키지 적층 공정에서 한미반도체 Dual TC Bonder 장비 의존도가 높음.",
        ],
        "segment_table": [
            ["제품군(Segment)", "2022 매출비중(%)", "2023 매출비중(%)", "2024 매출비중(%)", "핵심 수요처"],
            ["DRAM (HBM 포함)", "63.8", "65.1", "71.4", "NVDA / MSFT AI Server"],
            ["NAND Flash / eSSD", "30.4", "28.6", "24.8", "Cloud Data Center"],
            ["기타(CIS/Foundry)", "5.8", "6.3", "3.8", "Mobile / Consumer"],
        ],
    },
    {
        "corp_name": "삼성전자",
        "slug": "SamsungElectronics",
        "summary_title": "삼성전자 사업보고서 핵심 요약 및 리스크 공시 (2022~2025)",
        "risk_paragraphs": [
            "1. 복합 사업부 구조 및 다운사이클 충격 (2022~2023): DS(반도체) 부문 적자 전환으로 2023년 전사 영업이익이 43,376.6십억원에서 6,567.0십억원으로 급감함. 다만 MX(모바일)·디스플레이 사업의 완충 효과와 연간 53조원 규모의 유지적 CapEx 집행을 지속함.",
            "2. 공급·경쟁 혼재 리스크 (2024~2025): NVIDIA(NVDA)향 차세대 HBM 인증 지연 및 파운드리 선단 공정 수율 확보가 주요 리스크 요인으로 공시됨. 메모리 공급자이면서 동시에 파운드리 생태계에서 간접 경쟁 관계가 혼재함. 원/달러 환율 상승(DEXKOUS 1,400원대)은 부품 수출 채산성에 우호적으로 작용함.",
        ],
        "segment_table": [
            ["사업부문(Division)", "2022 영업이익(십억원)", "2023 영업이익(십억원)", "2024 영업이익(십억원)", "리스크 요인"],
            ["DS (반도체)", "23820.0", "-14880.0", "15100.0", "HBM 인증 및 파운드리 수율"],
            ["DX (모바일/가전)", "12750.0", "14380.0", "12440.0", "글로벌 소비 경기 민감도"],
            ["SDC (디스플레이)", "5950.0", "5570.0", "3710.0", "프리미엄 패널 경쟁 심화"],
            ["Harman / 기타", "856.6", "1497.0", "1476.0", "전장 수요 변동성"],
        ],
    },
    {
        "corp_name": "한미반도체",
        "slug": "HanmiSemiconductor",
        "summary_title": "한미반도체 사업보고서 핵심 요약 및 리스크 공시 (2022~2025)",
        "risk_paragraphs": [
            "1. 중소형 핵심 병목(Hidden Bottleneck) 구조: AI 반도체용 HBM 3D 적층 필수 공정인 Dual TC Bonder 장비를 SK하이닉스 등에 공급하는 대체가능성이 낮은(Low Substitutability) 핵심 장비사임.",
            "2. 고객사 CapEx 집중 리스크 (2022~2025): 2023년 메모리 업황 부진 시 매출이 327.6십억원에서 159.0십억원으로 반토막났으나, 2024년 HBM 증설 사이클에서 매출 558.9십억원, 영업이익 255.4십억원(영업이익률 45.7%)으로 폭발적 레버리지를 기록함. 특정 대형 고객사 발주 집중도 및 경쟁사 진입 여부가 핵심 리스크임.",
        ],
        "segment_table": [
            ["장비군(Equipment)", "2022 매출(십억원)", "2023 매출(십억원)", "2024 매출(십억원)", "대체가능성"],
            ["TC Bonder (HBM용)", "18.5", "46.2", "378.4", "Low (핵심 병목)"],
            ["MSVP / EMI Shield", "245.1", "82.4", "134.5", "Medium"],
            ["소모품 및 부품", "64.0", "30.4", "46.0", "Medium"],
        ],
    },
    {
        "corp_name": "삼성전기",
        "slug": "Semco",
        "summary_title": "삼성전기 사업보고서 핵심 요약 및 리스크 공시 (2022~2025)",
        "risk_paragraphs": [
            "1. IT 수요 및 환율·금리 민감도: MLCC 및 카메라 모듈은 스마트폰·PC 등 소비자 IT 경기와 미국 금리 사이클(FEDFUNDS)에 민감하게 연동됨. 2023년 영업이익은 1,182.8십억원에서 639.4십억원으로 감소함.",
            "2. AI 서버 및 전장 전환 (2024~2025): NVIDIA(NVDA) AI 서버 보드용 고용량 MLCC 및 FC-BGA 패키지 기판 비중을 확대하며 전장·AI 중심 포트폴리오로 체질을 개선 중임. 원/달러 환율 상승 시 수출 수익성이 개선되는 구조임.",
        ],
        "segment_table": [
            ["사업부문(Division)", "2022 매출(십억원)", "2023 매출(십억원)", "2024 매출(십억원)", "성장 동력"],
            ["컴포넌트 (MLCC)", "4112.0", "3890.0", "4485.0", "AI 서버 / 전장 MLCC"],
            ["광학통신솔루션", "3240.0", "3305.0", "3820.0", "플래그십 카메라 모듈"],
            ["패키지솔루션 (FC-BGA)", "2072.6", "1714.4", "1989.1", "서버용 고다층 기판"],
        ],
    },
]


def _register_korean_font() -> str:
    candidates = [
        "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
        "/Library/Fonts/NanumGothic.ttf",
    ]
    for c in candidates:
        if Path(c).exists():
            if "KorFont" not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont("KorFont", c))
            return "KorFont"
    return "Helvetica"


def _make_pdf_table(table_rows: list[list[str]], font_name: str) -> Table:
    col_count = len(table_rows[0])
    col_widths = [515.0 / col_count] * col_count
    tbl = Table(table_rows, colWidths=col_widths)
    tbl.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), font_name),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF7")),
                ("GRID", (0, 0), (-1, -1), 0.75, colors.HexColor("#404040")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def generate_sample_documents(samples_dir: Path, dart_rows: list[dict[str, Any]]) -> list[tuple[str, Path]]:
    """Generate realistic multi-format (PDF with bordered tables + XLSX) disclosure samples."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    font_name = _register_korean_font()

    title_style = ParagraphStyle("TitleKor", fontName=font_name, fontSize=12, leading=16, spaceAfter=8)
    sub_style = ParagraphStyle("SubKor", fontName=font_name, fontSize=10, leading=14, spaceBefore=8, spaceAfter=6)
    body_style = ParagraphStyle("BodyKor", fontName=font_name, fontSize=9, leading=13, spaceAfter=6)

    dart_by_corp: dict[str, list[dict[str, Any]]] = {}
    for row in dart_rows:
        dart_by_corp.setdefault(row["corp_name"], []).append(row)

    generated: list[tuple[str, Path]] = []

    for spec in SAMPLE_DISCLOSURES:
        corp = spec["corp_name"]
        slug = spec["slug"]
        fin_rows = sorted(dart_by_corp.get(corp, []), key=lambda x: x["fiscal_year"])

        fin_table = [["항목(KRW B)", "2022", "2023", "2024", "2025"]]
        metric_labels = [
            ("매출액", "revenue_krw_b"),
            ("영업이익", "operating_income_krw_b"),
            ("당기순이익", "net_income_krw_b"),
            ("재고자산", "inventory_krw_b"),
            ("설비투자(CapEx)", "capex_krw_b"),
            ("부채총계", "total_liabilities_krw_b"),
            ("자본총계", "total_equity_krw_b"),
        ]
        by_year = {r["fiscal_year"]: r for r in fin_rows}
        for label, key in metric_labels:
            fin_table.append([label] + [str(by_year.get(yr, {}).get(key, "-")) for yr in (2022, 2023, 2024, 2025)])

        # 1) Generate PDF with prose + bordered financial & segment tables
        pdf_path = samples_dir / f"{slug}_2024_BusinessReport_Sample.pdf"
        doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=40, rightMargin=40, topMargin=40, bottomMargin=40)
        story: list[Any] = [Paragraph(spec["summary_title"], title_style)]
        for para in spec["risk_paragraphs"]:
            story.append(Paragraph(para, body_style))
        story.append(Paragraph("[사업부문별 실적 및 공급망 현황]", sub_style))
        story.append(_make_pdf_table(spec["segment_table"], font_name))
        story.append(PageBreak())
        story.append(Paragraph(f"{corp} 요약 연결재무제표 (단위: 십억원, 2022~2025)", title_style))
        story.append(Spacer(1, 6))
        story.append(_make_pdf_table(fin_table, font_name))
        doc.build(story)
        generated.append((corp, pdf_path))

        # 2) Generate XLSX with multi-sheet financial statements & segments
        xlsx_path = samples_dir / f"{slug}_Financials_2022_2025.xlsx"
        wb = openpyxl.Workbook()
        ws1 = wb.active
        ws1.title = "Summary_Financials"
        for row in fin_table:
            ws1.append(row)

        ws2 = wb.create_sheet(title="Segment_Breakdown")
        for row in spec["segment_table"]:
            ws2.append(row)

        wb.save(str(xlsx_path))
        wb.close()
        generated.append((corp, xlsx_path))

    return generated


def bootstrap_all(settings: Settings, live: bool = False) -> dict[str, Any]:
    """Initialize SQLite DB, ingest DART/FRED/SupplyChain, generate/parse PDF & XLSX docs in both modes."""
    store = ResearchStore(settings.resolved_db_path)
    dart = DartPipeline(store, api_key=settings.dart_api_key, fixtures_dir=settings.fixtures_dir)
    fred = FredPipeline(store, api_key=settings.fred_api_key, fixtures_dir=settings.fixtures_dir)
    graph = SupplyChainGraph(store)

    if live:
        dart_count = dart.ingest_live()
        fred_count = fred.ingest_live()
        mode_used = "live"
    else:
        dart_count = dart.ingest_fixtures()
        fred_count = fred.ingest_fixtures()
        mode_used = "fixture"

    edge_count = graph.ingest_fixtures(settings.fixtures_dir)

    dart_rows = json.loads((settings.fixtures_dir / "sample_dart_financials.json").read_text(encoding="utf-8"))
    generated_files = generate_sample_documents(settings.samples_dir, dart_rows)

    embedder = LocalHashEmbedder(
        ollama_base_url=settings.ollama_base_url,
        ollama_embed_model=settings.ollama_embed_model,
    )

    naive_chunks_total = 0
    structured_chunks_total = 0

    for corp_name, file_path in generated_files:
        file_type = file_path.suffix.lstrip(".").lower()
        doc_id = f"{corp_name}:{file_path.name}"

        for mode in ("naive", "table_preserving"):
            if file_type == "pdf":
                pages = parse_pdf(file_path, mode=mode)  # type: ignore[arg-type]
            else:
                pages = parse_xlsx(file_path, mode=mode)  # type: ignore[arg-type]

            chunks = chunk_pages(
                pages,
                doc_id=doc_id,
                corp_name=corp_name,
                file_name=file_path.name,
                file_type=file_type,
                parser_mode=mode,
            )
            payload = [
                {
                    "doc_id": ch.doc_id,
                    "corp_name": ch.corp_name,
                    "file_name": ch.file_name,
                    "file_type": ch.file_type,
                    "parser_mode": ch.parser_mode,
                    "page_or_sheet": ch.page_or_sheet,
                    "section_title": ch.section_title,
                    "has_table": 1 if ch.has_table else 0,
                    "content": ch.content,
                    "embedding_json": json.dumps(embedder.embed(ch.content)),
                }
                for ch in chunks
            ]
            inserted = store.replace_doc_chunks(doc_id, mode, payload)
            if mode == "naive":
                naive_chunks_total += inserted
            else:
                structured_chunks_total += inserted

    return {
        "mode": mode_used,
        "db_path": str(settings.resolved_db_path),
        "dart_rows": dart_count,
        "fred_rows": fred_count,
        "supply_chain_edges": edge_count,
        "documents_indexed": len(generated_files),
        "naive_chunks": naive_chunks_total,
        "table_preserving_chunks": structured_chunks_total,
    }
