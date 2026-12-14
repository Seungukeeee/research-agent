from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from research_agent.db.store import ResearchStore


DEFAULT_FRED_SERIES: dict[str, tuple[str, str]] = {
    "FEDFUNDS": ("Federal Funds Effective Rate", "%"),
    "T10Y2Y": ("10-Year Treasury Minus 2-Year Treasury Spread", "%p"),
    "BAMLH0A0HYM2": ("ICE BofA US High Yield Index Option-Adjusted Spread", "%p"),
    "DEXKOUS": ("South Korean Won to U.S. Dollar Spot Exchange Rate", "KRW/USD"),
    "CPIAUCSL": ("Consumer Price Index for All Urban Consumers", "Index"),
}

FRED_OBS_URL = "https://api.stlouisfed.org/fred/series/observations"


class FredPipeline:
    """FRED macroeconomic stress-indicator collector with live API + offline fixture fallback."""

    def __init__(self, store: ResearchStore, api_key: str = "", fixtures_dir: Path | None = None):
        self.store = store
        self.api_key = api_key.strip()
        self.fixtures_dir = fixtures_dir

    def ingest_fixtures(self) -> int:
        if not self.fixtures_dir:
            raise ValueError("fixtures_dir is required for offline ingestion.")
        path = self.fixtures_dir / "sample_fred_macro.json"
        rows = json.loads(path.read_text(encoding="utf-8"))
        return self.store.upsert_fred_macro(rows)

    def fetch_live_series(
        self,
        series_id: str,
        start_date: str = "2022-01-01",
        end_date: str = "2025-12-31",
    ) -> list[dict[str, Any]]:
        if not self.api_key:
            raise RuntimeError("FRED_API_KEY is not configured. Use ingest_fixtures() or set FRED_API_KEY in .env.")
        sid = series_id.upper()
        name, unit = DEFAULT_FRED_SERIES.get(sid, (sid, "unit"))
        params = {
            "series_id": sid,
            "api_key": self.api_key,
            "file_type": "json",
            "observation_start": start_date,
            "observation_end": end_date,
            "frequency": "m",
            "aggregation_method": "eop",
        }
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(FRED_OBS_URL, params=params)
            resp.raise_for_status()
            payload = resp.json()

        rows: list[dict[str, Any]] = []
        for obs in payload.get("observations", []):
            raw_val = obs.get("value")
            if not raw_val or raw_val == ".":
                continue
            rows.append(
                {
                    "series_id": sid,
                    "series_name": name,
                    "obs_date": obs["date"],
                    "value": round(float(raw_val), 4),
                    "unit": unit,
                    "source_mode": "live",
                }
            )
        return rows

    def ingest_live(self, start_date: str = "2022-01-01", end_date: str = "2025-12-31") -> int:
        all_rows: list[dict[str, Any]] = []
        for sid in DEFAULT_FRED_SERIES:
            all_rows.extend(self.fetch_live_series(sid, start_date=start_date, end_date=end_date))
        return self.store.upsert_fred_macro(all_rows) if all_rows else 0
