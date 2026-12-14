from __future__ import annotations

from dataclasses import dataclass

from research_agent.parsers.document_parser import ParsedPage


@dataclass
class DocumentChunk:
    doc_id: str
    corp_name: str
    file_name: str
    file_type: str
    parser_mode: str
    page_or_sheet: str
    section_title: str
    has_table: bool
    content: str


def chunk_pages(
    pages: list[ParsedPage],
    *,
    doc_id: str,
    corp_name: str,
    file_name: str,
    file_type: str,
    parser_mode: str,
    max_chars: int = 900,
    overlap_chars: int = 120,
) -> list[DocumentChunk]:
    """Section- and table-aware chunker that avoids splitting Markdown tables mid-row."""
    chunks: list[DocumentChunk] = []

    for page in pages:
        text = page.content.strip()
        if not text:
            continue

        # In table_preserving mode, keep Markdown table blocks atomic whenever possible
        if parser_mode == "table_preserving" and page.has_table:
            blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
            buf = ""
            for block in blocks:
                if not buf:
                    buf = block
                elif len(buf) + len(block) + 2 <= max_chars:
                    buf = f"{buf}\n\n{block}"
                else:
                    chunks.append(
                        DocumentChunk(
                            doc_id=doc_id,
                            corp_name=corp_name,
                            file_name=file_name,
                            file_type=file_type,
                            parser_mode=parser_mode,
                            page_or_sheet=page.page_or_sheet,
                            section_title=page.section_title,
                            has_table=("| ---" in buf),
                            content=buf,
                        )
                    )
                    buf = block
            if buf:
                chunks.append(
                    DocumentChunk(
                        doc_id=doc_id,
                        corp_name=corp_name,
                        file_name=file_name,
                        file_type=file_type,
                        parser_mode=parser_mode,
                        page_or_sheet=page.page_or_sheet,
                        section_title=page.section_title,
                        has_table=("| ---" in buf),
                        content=buf,
                    )
                )
            continue

        # Standard sliding-window chunking (used for naive mode or long prose)
        if len(text) <= max_chars:
            chunks.append(
                DocumentChunk(
                    doc_id=doc_id,
                    corp_name=corp_name,
                    file_name=file_name,
                    file_type=file_type,
                    parser_mode=parser_mode,
                    page_or_sheet=page.page_or_sheet,
                    section_title=page.section_title,
                    has_table=page.has_table,
                    content=text,
                )
            )
        else:
            start = 0
            while start < len(text):
                end = min(len(text), start + max_chars)
                piece = text[start:end].strip()
                if piece:
                    chunks.append(
                        DocumentChunk(
                            doc_id=doc_id,
                            corp_name=corp_name,
                            file_name=file_name,
                            file_type=file_type,
                            parser_mode=parser_mode,
                            page_or_sheet=page.page_or_sheet,
                            section_title=page.section_title,
                            has_table=page.has_table,
                            content=piece,
                        )
                    )
                if end >= len(text):
                    break
                start = max(end - overlap_chars, start + 1)

    return chunks
