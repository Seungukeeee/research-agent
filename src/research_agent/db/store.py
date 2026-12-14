from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS dart_financials (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    corp_name TEXT NOT NULL,
    corp_code TEXT NOT NULL,
    stock_code TEXT NOT NULL,
    fiscal_year INTEGER NOT NULL,
    report_type TEXT NOT NULL DEFAULT '11011',
    revenue_krw_b REAL NOT NULL,
    operating_income_krw_b REAL NOT NULL,
    net_income_krw_b REAL NOT NULL,
    total_assets_krw_b REAL NOT NULL,
    total_liabilities_krw_b REAL NOT NULL,
    total_equity_krw_b REAL NOT NULL,
    inventory_krw_b REAL NOT NULL,
    capex_krw_b REAL NOT NULL,
    source_mode TEXT NOT NULL DEFAULT 'fixture',
    UNIQUE(corp_name, fiscal_year, report_type)
);

CREATE TABLE IF NOT EXISTS fred_macro (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    series_id TEXT NOT NULL,
    series_name TEXT NOT NULL,
    obs_date TEXT NOT NULL,
    value REAL NOT NULL,
    unit TEXT NOT NULL,
    source_mode TEXT NOT NULL DEFAULT 'fixture',
    UNIQUE(series_id, obs_date)
);

CREATE TABLE IF NOT EXISTS doc_chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL,
    corp_name TEXT NOT NULL,
    file_name TEXT NOT NULL,
    file_type TEXT NOT NULL,
    parser_mode TEXT NOT NULL,
    page_or_sheet TEXT NOT NULL,
    section_title TEXT NOT NULL,
    has_table INTEGER NOT NULL DEFAULT 0,
    content TEXT NOT NULL,
    embedding_json TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS doc_chunks_fts USING fts5(
    content,
    corp_name,
    section_title,
    parser_mode,
    content='doc_chunks',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS doc_chunks_ai AFTER INSERT ON doc_chunks BEGIN
    INSERT INTO doc_chunks_fts(rowid, content, corp_name, section_title, parser_mode)
    VALUES (new.id, new.content, new.corp_name, new.section_title, new.parser_mode);
END;

CREATE TRIGGER IF NOT EXISTS doc_chunks_ad AFTER DELETE ON doc_chunks BEGIN
    INSERT INTO doc_chunks_fts(doc_chunks_fts, rowid, content, corp_name, section_title, parser_mode)
    VALUES ('delete', old.id, old.content, old.corp_name, old.section_title, old.parser_mode);
END;

CREATE TABLE IF NOT EXISTS supply_chain_edges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_company TEXT NOT NULL,
    target_company TEXT NOT NULL,
    source_market TEXT NOT NULL,
    target_market TEXT NOT NULL,
    relation_type TEXT NOT NULL,
    demand_leverage REAL NOT NULL,
    substitutability TEXT NOT NULL,
    evidence_summary TEXT NOT NULL,
    source_doc TEXT NOT NULL,
    UNIQUE(source_company, target_company, relation_type)
);
"""


class ResearchStore:
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def upsert_dart_financials(self, rows: list[dict[str, Any]]) -> int:
        sql = """
        INSERT INTO dart_financials (
            corp_name, corp_code, stock_code, fiscal_year, report_type,
            revenue_krw_b, operating_income_krw_b, net_income_krw_b,
            total_assets_krw_b, total_liabilities_krw_b, total_equity_krw_b,
            inventory_krw_b, capex_krw_b, source_mode
        ) VALUES (
            :corp_name, :corp_code, :stock_code, :fiscal_year, :report_type,
            :revenue_krw_b, :operating_income_krw_b, :net_income_krw_b,
            :total_assets_krw_b, :total_liabilities_krw_b, :total_equity_krw_b,
            :inventory_krw_b, :capex_krw_b, :source_mode
        )
        ON CONFLICT(corp_name, fiscal_year, report_type) DO UPDATE SET
            revenue_krw_b=excluded.revenue_krw_b,
            operating_income_krw_b=excluded.operating_income_krw_b,
            net_income_krw_b=excluded.net_income_krw_b,
            total_assets_krw_b=excluded.total_assets_krw_b,
            total_liabilities_krw_b=excluded.total_liabilities_krw_b,
            total_equity_krw_b=excluded.total_equity_krw_b,
            inventory_krw_b=excluded.inventory_krw_b,
            capex_krw_b=excluded.capex_krw_b,
            source_mode=excluded.source_mode
        """
        with self.connect() as conn:
            conn.executemany(sql, rows)
        return len(rows)

    def upsert_fred_macro(self, rows: list[dict[str, Any]]) -> int:
        sql = """
        INSERT INTO fred_macro (
            series_id, series_name, obs_date, value, unit, source_mode
        ) VALUES (
            :series_id, :series_name, :obs_date, :value, :unit, :source_mode
        )
        ON CONFLICT(series_id, obs_date) DO UPDATE SET
            value=excluded.value,
            series_name=excluded.series_name,
            unit=excluded.unit,
            source_mode=excluded.source_mode
        """
        with self.connect() as conn:
            conn.executemany(sql, rows)
        return len(rows)

    def upsert_supply_chain_edges(self, rows: list[dict[str, Any]]) -> int:
        sql = """
        INSERT INTO supply_chain_edges (
            source_company, target_company, source_market, target_market,
            relation_type, demand_leverage, substitutability, evidence_summary, source_doc
        ) VALUES (
            :source_company, :target_company, :source_market, :target_market,
            :relation_type, :demand_leverage, :substitutability, :evidence_summary, :source_doc
        )
        ON CONFLICT(source_company, target_company, relation_type) DO UPDATE SET
            demand_leverage=excluded.demand_leverage,
            substitutability=excluded.substitutability,
            evidence_summary=excluded.evidence_summary,
            source_doc=excluded.source_doc
        """
        with self.connect() as conn:
            conn.executemany(sql, rows)
        return len(rows)

    def replace_doc_chunks(self, doc_id: str, parser_mode: str, chunks: list[dict[str, Any]]) -> int:
        with self.connect() as conn:
            conn.execute(
                "DELETE FROM doc_chunks WHERE doc_id = ? AND parser_mode = ?",
                (doc_id, parser_mode),
            )
            sql = """
            INSERT INTO doc_chunks (
                doc_id, corp_name, file_name, file_type, parser_mode,
                page_or_sheet, section_title, has_table, content, embedding_json
            ) VALUES (
                :doc_id, :corp_name, :file_name, :file_type, :parser_mode,
                :page_or_sheet, :section_title, :has_table, :content, :embedding_json
            )
            """
            conn.executemany(sql, chunks)
        return len(chunks)

    def query_dart(
        self,
        corp_name: str,
        start_year: int | None = None,
        end_year: int | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["corp_name = ?"]
        params: list[Any] = [corp_name]
        if start_year is not None:
            clauses.append("fiscal_year >= ?")
            params.append(start_year)
        if end_year is not None:
            clauses.append("fiscal_year <= ?")
            params.append(end_year)
        sql = f"SELECT * FROM dart_financials WHERE {' AND '.join(clauses)} ORDER BY fiscal_year ASC"
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def query_fred(
        self,
        series_id: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["series_id = ?"]
        params: list[Any] = [series_id.upper()]
        if start_date:
            clauses.append("obs_date >= ?")
            params.append(start_date)
        if end_date:
            clauses.append("obs_date <= ?")
            params.append(end_date)
        sql = f"SELECT * FROM fred_macro WHERE {' AND '.join(clauses)} ORDER BY obs_date ASC"
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def get_supply_chain_edges(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM supply_chain_edges").fetchall()
        return [dict(r) for r in rows]

    def get_all_chunks(self, parser_mode: str, corp_name: str | None = None) -> list[dict[str, Any]]:
        clauses = ["parser_mode = ?"]
        params: list[Any] = [parser_mode]
        if corp_name:
            clauses.append("corp_name = ?")
            params.append(corp_name)
        sql = f"SELECT * FROM doc_chunks WHERE {' AND '.join(clauses)}"
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["embedding"] = json.loads(item["embedding_json"])
            result.append(item)
        return result

    def search_fts(
        self,
        fts_query: str,
        parser_mode: str,
        corp_name: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        clauses = ["doc_chunks.parser_mode = ?"]
        params: list[Any] = [fts_query, parser_mode]
        if corp_name:
            clauses.append("doc_chunks.corp_name = ?")
            params.append(corp_name)
        params.append(limit)
        sql = f"""
        SELECT doc_chunks.*, bm25(doc_chunks_fts) AS fts_score
        FROM doc_chunks_fts
        JOIN doc_chunks ON doc_chunks_fts.rowid = doc_chunks.id
        WHERE doc_chunks_fts MATCH ? AND {' AND '.join(clauses)}
        ORDER BY fts_score ASC
        LIMIT ?
        """
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]
