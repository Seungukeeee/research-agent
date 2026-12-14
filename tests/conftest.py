from __future__ import annotations

from pathlib import Path
import pytest

from research_agent.config import Settings
from research_agent.db.store import ResearchStore
from research_agent.pipelines.bootstrap import bootstrap_all


@pytest.fixture(scope="session")
def test_settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    tmp_dir = tmp_path_factory.mktemp("research_agent_test")
    db_file = tmp_dir / "test_agent.db"
    settings = Settings(db_path=str(db_file), llm_provider="mock", max_tool_output_chars=1800)
    bootstrap_all(settings, live=False)
    return settings


@pytest.fixture(scope="session")
def store(test_settings: Settings) -> ResearchStore:
    return ResearchStore(test_settings.resolved_db_path)
