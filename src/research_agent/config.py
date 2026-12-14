from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: str = "mock"  # "mock" | "ollama" | "gemini"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:latest"
    ollama_embed_model: str = ""

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"

    dart_api_key: str = ""
    fred_api_key: str = ""

    db_path: str = "data/research_agent.db"
    max_tool_output_chars: int = 2400

    @property
    def resolved_db_path(self) -> Path:
        p = Path(self.db_path)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def fixtures_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "fixtures"

    @property
    def samples_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "samples"


def get_settings() -> Settings:
    return Settings()
