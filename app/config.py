"""Application settings and the RAG configuration that gets evaluated."""
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent

# Ragas and MLflow send usage events by default; keep evaluation private.
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    database_url: str = "postgresql+psycopg://evalops:evalops@localhost:5432/evalops"
    mlflow_tracking_uri: str = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    mlflow_experiment: str = "evalops-rag"
    gemini_api_key: str = ""
    judge_model: str = "gemini-3.5-flash-lite"
    judge_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    judge_concurrency: int = 4
    gemini_rpm: int = 0  # requests per minute during evaluations; 0 = no limit
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_cache_dir: str = str(ROOT / ".models")
    docs_dir: Path = ROOT / "data" / "docs"
    eval_set_path: Path = ROOT / "data" / "eval_set.json"
    gate_path: Path = ROOT / "quality_gate.json"
    configs_dir: Path = ROOT / "configs"
    prices_path: Path = ROOT / "prices.json"


settings = Settings()


class RagConfig(BaseModel):
    """One version of the RAG app. Changing any field makes a new version to compare."""

    name: str = Field(min_length=1, max_length=80)
    chunk_words: int = Field(90, ge=20, le=1000)
    overlap_words: int = Field(20, ge=0)
    top_k: int = Field(4, ge=1, le=20)
    min_score: float = Field(0.35, ge=0, le=1, description="Refuse when the best chunk scores lower")
    provider: Literal["offline", "gemini"] = "offline"
    model: str = "gemini-3.5-flash-lite"
    prompt_version: Literal["v1", "v2"] = "v2"

    @model_validator(mode="after")
    def _overlap_fits(self):
        if self.overlap_words >= self.chunk_words:
            raise ValueError("overlap_words must be smaller than chunk_words")
        return self


def load_config(name: str) -> RagConfig:
    """Load configs/<name>.json. Only names of existing files are accepted."""
    files = {p.stem: p for p in settings.configs_dir.glob("*.json")}
    if name not in files:
        raise KeyError(f"unknown config '{name}'; available: {sorted(files)}")
    return RagConfig.model_validate_json(files[name].read_text(encoding="utf-8"))
