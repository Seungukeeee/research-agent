from __future__ import annotations

from research_agent.config import Settings
from research_agent.parsers.document_parser import compare_pdf_parsers, parse_pdf, parse_xlsx


def test_pdf_table_preserving_beats_naive(test_settings: Settings) -> None:
    pdf_path = test_settings.samples_dir / "SKHynix_2024_BusinessReport_Sample.pdf"
    assert pdf_path.exists()

    comparison = compare_pdf_parsers(pdf_path)
    assert comparison["page_count"] == 2
    assert comparison["naive_markdown_table_rows"] == 0
    assert comparison["table_preserving_tables_detected"] >= 2
    assert comparison["table_preserving_markdown_rows"] >= 10

    structured_pages = parse_pdf(pdf_path, mode="table_preserving")
    full_text = "\n".join(p.content for p in structured_pages)
    assert "| ---" in full_text
    assert "71.4" in full_text
    assert "66193.0" in full_text


def test_xlsx_table_preserving_formats_markdown_tables(test_settings: Settings) -> None:
    xlsx_path = test_settings.samples_dir / "HanmiSemiconductor_Financials_2022_2025.xlsx"
    assert xlsx_path.exists()

    naive_pages = parse_xlsx(xlsx_path, mode="naive")
    structured_pages = parse_xlsx(xlsx_path, mode="table_preserving")

    assert len(naive_pages) == 2
    assert len(structured_pages) == 2
    assert all(not p.has_table for p in naive_pages)
    assert all(p.has_table and "| ---" in p.content for p in structured_pages)
    assert any("378.4" in p.content for p in structured_pages)
