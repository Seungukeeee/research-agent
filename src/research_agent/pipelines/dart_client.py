from __future__ import annotations

import io
import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import httpx

from research_agent.db.store import ResearchStore


DEFAULT_COMPANIES: dict[str, dict[str, str]] = {
    "SK하이닉스": {"corp_code": "00164779", "stock_code": "000660"},
    "삼성전자": {"corp_code": "00126380", "stock_code": "005930"},
    "한미반도체": {"corp_code": "00161170", "stock_code": "042700"},
    "삼성전기": {"corp_code": "00126371", "stock_code": "009150"},
}

DART_FNLS_URL = "https://opendart.fss.or.kr/api/fnlttSinglAcntAll.json"
DART_CORPCODE_URL = "https://opendart.fss.or.kr/api/corpCode.xml"


def _parse_krw_billions(raw_amount: str | None) -> float:
    if not raw_amount or raw_amount.strip() in {"-", ""}:
        return 0.0
    cleaned = raw_amount.replace(",", "").strip()
    return round(float(cleaned) / 1e9, 2)


class DartPipeline:
    """OpenDART financial statement collector with live API, dynamic corp_code lookup, CFS->OFS fallback, and fixture fallback."""

    def __init__(self, store: ResearchStore, api_key: str = "", fixtures_dir: Path | None = None):
        self.store = store
        self.api_key = api_key.strip()
        self.fixtures_dir = fixtures_dir
        self._resolved_corp_codes: dict[str, str] | None = None

    def ingest_fixtures(self) -> int:
        if not self.fixtures_dir:
            raise ValueError("fixtures_dir is required for offline ingestion.")
        path = self.fixtures_dir / "sample_dart_financials.json"
        rows = json.loads(path.read_text(encoding="utf-8"))
        return self.store.upsert_dart_financials(rows)

    def resolve_corp_codes(self) -> dict[str, str]:
        """Download OpenDART corpCode.xml ZIP once and map stock_code -> authoritative 8-digit corp_code."""
        if self._resolved_corp_codes is not None:
            return self._resolved_corp_codes
        if not self.api_key:
            return {}

        stock_to_corp: dict[str, str] = {}
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.get(DART_CORPCODE_URL, params={"crtfc_key": self.api_key})
                resp.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                xml_name = next((n for n in zf.namelist() if n.endswith(".xml")), None)
                if xml_name:
                    root = ET.fromstring(zf.read(xml_name))
                    for elem in root.findall("list"):
                        sc = (elem.findtext("stock_code") or "").strip()
                        cc = (elem.findtext("corp_code") or "").strip()
                        if sc and cc:
                            stock_to_corp[sc] = cc
        except Exception:
            stock_to_corp = {}

        self._resolved_corp_codes = stock_to_corp
        return stock_to_corp

    def _query_fnltt_items(self, corp_code: str, fiscal_year: int, report_type: str, fs_div: str) -> list[dict[str, Any]]:
        params = {
            "crtfc_key": self.api_key,
            "corp_code": corp_code,
            "bsns_year": str(fiscal_year),
            "reprt_code": report_type,
            "fs_div": fs_div,
        }
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(DART_FNLS_URL, params=params)
            resp.raise_for_status()
            payload = resp.json()
        if payload.get("status") != "000":
            return []
        return payload.get("list", [])

    def fetch_live_year(
        self,
        corp_name: str,
        fiscal_year: int,
        report_type: str = "11011",
        fs_div: str = "CFS",
    ) -> dict[str, Any] | None:
        if not self.api_key:
            raise RuntimeError("DART_API_KEY is not configured. Use ingest_fixtures() or set DART_API_KEY in .env.")
        meta = DEFAULT_COMPANIES.get(corp_name)
        if not meta:
            raise ValueError(f"Unsupported company: {corp_name}. Supported: {list(DEFAULT_COMPANIES)}")

        # Resolve authoritative corp_code by stock_code (prevents stale hardcoded corp_code misses e.g. 한미반도체)
        resolved = self.resolve_corp_codes()
        corp_code = resolved.get(meta["stock_code"], meta["corp_code"])

        # Try CFS (consolidated) first, then fall back to OFS (separate) automatically
        items = self._query_fnltt_items(corp_code, fiscal_year, report_type, fs_div)
        if not items and fs_div == "CFS":
            items = self._query_fnltt_items(corp_code, fiscal_year, report_type, "OFS")
        if not items:
            return None

        metrics = {
            "revenue_krw_b": 0.0,
            "operating_income_krw_b": 0.0,
            "net_income_krw_b": 0.0,
            "total_assets_krw_b": 0.0,
            "total_liabilities_krw_b": 0.0,
            "total_equity_krw_b": 0.0,
            "inventory_krw_b": 0.0,
            "capex_krw_b": 0.0,
        }
        account_map = {
            "ifrs-full_Revenue": "revenue_krw_b",
            "dart_OperatingIncomeLoss": "operating_income_krw_b",
            "ifrs-full_ProfitLoss": "net_income_krw_b",
            "ifrs-full_Assets": "total_assets_krw_b",
            "ifrs-full_Liabilities": "total_liabilities_krw_b",
            "ifrs-full_Equity": "total_equity_krw_b",
            "ifrs-full_Inventories": "inventory_krw_b",
            "ifrs-full_PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities": "capex_krw_b",
        }
        name_fallback = {
            "매출액": "revenue_krw_b",
            "수익(매출액)": "revenue_krw_b",
            "영업이익": "operating_income_krw_b",
            "영업이익(손실)": "operating_income_krw_b",
            "당기순이익": "net_income_krw_b",
            "당기순이익(손실)": "net_income_krw_b",
            "자산총계": "total_assets_krw_b",
            "부채총계": "total_liabilities_krw_b",
            "자본총계": "total_equity_krw_b",
            "재고자산": "inventory_krw_b",
            "유형자산의 취득": "capex_krw_b",
            "유형자산의취득": "capex_krw_b",
        }
        for item in items:
            acc_id = item.get("account_id", "")
            acc_nm = (item.get("account_nm") or "").strip()
            target = account_map.get(acc_id) or name_fallback.get(acc_nm)
            if target and metrics[target] == 0.0:
                metrics[target] = _parse_krw_billions(item.get("thstrm_amount"))

        return {
            "corp_name": corp_name,
            "corp_code": corp_code,
            "stock_code": meta["stock_code"],
            "fiscal_year": fiscal_year,
            "report_type": report_type,
            **metrics,
            "source_mode": "live",
        }

    def ingest_live(self, years: list[int] | None = None) -> int:
        target_years = years or [2022, 2023, 2024, 2025]
        collected: list[dict[str, Any]] = []
        for corp_name in DEFAULT_COMPANIES:
            for yr in target_years:
                record = self.fetch_live_year(corp_name, yr)
                if record:
                    collected.append(record)
        return self.store.upsert_dart_financials(collected) if collected else 0
