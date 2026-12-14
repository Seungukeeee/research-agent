from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import openpyxl
import pdfplumber
from pypdf import PdfReader


ParserMode = Literal["naive", "table_preserving"]


@dataclass
class ParsedPage:
    page_or_sheet: str
    section_title: str
    content: str
    has_table: bool
    table_count: int = 0


def _table_to_markdown(rows: list[list[Any]]) -> str:
    cleaned_rows: list[list[str]] = []
    for row in rows:
        if not row:
            continue
        cells = [("" if c is None else str(c)).replace("\n", " ").strip() for c in row]
        if any(cells):
            cleaned_rows.append(cells)
    if not cleaned_rows:
        return ""
    col_count = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
    header = padded[0]
    sep = ["---"] * col_count
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for r in padded[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _infer_section_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        s = line.strip()
        if s and not s.startswith("|") and len(s) <= 80:
            return s
    return fallback


def parse_pdf(pdf_path: Path, mode: ParserMode = "table_preserving") -> list[ParsedPage]:
    """Parse PDF in either naive plain-text mode (pypdf) or table-preserving Markdown mode (pdfplumber)."""
    pages: list[ParsedPage] = []

    if mode == "naive":
        reader = PdfReader(str(pdf_path))
        for idx, page in enumerate(reader.pages, start=1):
            # Intentionally naive flat text extraction without table structure preservation
            raw_text = (page.extract_text() or "").strip()
            flat_text = " ".join(line.strip() for line in raw_text.splitlines() if line.strip())
            pages.append(
                ParsedPage(
                    page_or_sheet=f"p.{idx}",
                    section_title=_infer_section_title(raw_text, f"Page {idx}"),
                    content=flat_text,
                    has_table=False,
                    table_count=0,
                )
            )
        return pages

    # Table-preserving mode using pdfplumber
    with pdfplumber.open(str(pdf_path)) as pdf:
        for idx, page in enumerate(pdf.pages, start=1):
            tables = page.extract_tables() or []
            md_tables = [_table_to_markdown(t) for t in tables]
            md_tables = [t for t in md_tables if t]

            # Extract non-table text cleanly
            table_bboxes = [t.bbox for t in page.find_tables()] if tables else []
            if table_bboxes:
                filtered = page
                for bbox in table_bboxes:
                    x0, top, x1, bottom = bbox
                    filtered = filtered.filter(
                        lambda obj, x0=x0, top=top, x1=x1, bottom=bottom: not (
                            obj.get("x0", 0) >= x0 - 1
                            and obj.get("x1", 0) <= x1 + 1
                            and obj.get("top", 0) >= top - 1
                            and obj.get("bottom", 0) <= bottom + 1
                        )
                    )
                body_text = (filtered.extract_text() or "").strip()
            else:
                body_text = (page.extract_text() or "").strip()

            sections: list[str] = []
            if body_text:
                sections.append(body_text)
            for t_idx, md in enumerate(md_tables, start=1):
                sections.append(f"[Table {t_idx}]\n{md}")

            combined = "\n\n".join(sections).strip()
            pages.append(
                ParsedPage(
                    page_or_sheet=f"p.{idx}",
                    section_title=_infer_section_title(body_text or combined, f"Page {idx}"),
                    content=combined,
                    has_table=bool(md_tables),
                    table_count=len(md_tables),
                )
            )
    return pages


def parse_xlsx(xlsx_path: Path, mode: ParserMode = "table_preserving") -> list[ParsedPage]:
    """Parse XLSX workbook in naive flattened mode or Markdown table-preserving mode."""
    wb = openpyxl.load_workbook(str(xlsx_path), data_only=True)
    pages: list[ParsedPage] = []
    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = [list(r) for r in ws.iter_rows(values_only=True)]
            non_empty = [r for r in rows if any(c is not None and str(c).strip() != "" for c in r)]
            if not non_empty:
                continue

            if mode == "naive":
                flat = " ".join(
                    str(c).strip()
                    for r in non_empty
                    for c in r
                    if c is not None and str(c).strip() != ""
                )
                pages.append(
                    ParsedPage(
                        page_or_sheet=f"sheet:{sheet_name}",
                        section_title=sheet_name,
                        content=flat,
                        has_table=False,
                        table_count=0,
                    )
                )
            else:
                md_table = _table_to_markdown(non_empty)
                content = f"### Sheet: {sheet_name}\n\n{md_table}"
                pages.append(
                    ParsedPage(
                        page_or_sheet=f"sheet:{sheet_name}",
                        section_title=sheet_name,
                        content=content,
                        has_table=True,
                        table_count=1,
                    )
                )
    finally:
        wb.close()
    return pages


def compare_pdf_parsers(pdf_path: Path) -> dict[str, Any]:
    """Compare naive PyMuPDF extraction vs. table-preserving pdfplumber Markdown extraction."""
    naive_pages = parse_pdf(pdf_path, mode="naive")
    structured_pages = parse_pdf(pdf_path, mode="table_preserving")

    naive_md_rows = sum(
        1 for p in naive_pages for line in p.content.splitlines() if line.strip().startswith("|")
    )
    structured_md_rows = sum(
        1 for p in structured_pages for line in p.content.splitlines() if line.strip().startswith("|")
    )
    tables_detected = sum(p.table_count for p in structured_pages)

    return {
        "file_name": pdf_path.name,
        "page_count": len(structured_pages),
        "naive_markdown_table_rows": naive_md_rows,
        "table_preserving_tables_detected": tables_detected,
        "table_preserving_markdown_rows": structured_md_rows,
        "naive_avg_chars_per_page": round(
            sum(len(p.content) for p in naive_pages) / max(len(naive_pages), 1), 1
        ),
        "table_preserving_avg_chars_per_page": round(
            sum(len(p.content) for p in structured_pages) / max(len(structured_pages), 1), 1
        ),
    }
