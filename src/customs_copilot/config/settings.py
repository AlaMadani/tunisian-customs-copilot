from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Active provider selection (enables 1-line A/B benchmarking)
    active_provider: Literal["nvidia_nim", "gemini"] = "nvidia_nim"

    # NVIDIA NIM (OpenAI-compatible endpoint)
    nvidia_api_key: SecretStr = Field(default=SecretStr(""))
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_parse_url: str = (
        "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-parse/parse"
    )
    nvidia_rerank_url: str = (
        "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking"
    )
    nim_llm_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    nim_reasoning_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    nim_embed_model: str = "nvidia/nemotron-3.5-embed-1b"
    nim_rerank_model: str = "nvidia/nemotron-3.5-rerank-8b"
    nim_fallback_llm_model: str = "nvidia/nemotron-3.5-lightning-30b-a3b"
    nim_parse_fallback_to_vision: bool = True
    nim_timeout_seconds: float = 90.0
    nim_max_concurrency: int = Field(default=1, ge=1, le=8)

    # Optional Gemini backend for side-by-side evals
    gemini_api_key: SecretStr | None = None
    gemini_llm_model: str = "gemini-2.5-flash"

    # Deterministic pipeline guardrails
    max_reextraction_retries: int = Field(default=2, ge=0, le=5)
    weight_tolerance_pct: float = Field(default=0.02, ge=0.0, le=0.1)
    amount_tolerance_abs: float = Field(default=0.05, ge=0.0)

    tariff_data_path: Path = Path("data/tariff/tunisian_ngp_sample.json")
    tariff_cache_dir: Path = Path(".cache/tariff")

    # FastAPI & Demo Protection
    api_rate_limit_requests: int = Field(default=10, ge=1, le=1000)
    api_rate_limit_window_seconds: int = Field(default=3600, ge=10)
    max_upload_files: int = Field(default=6, ge=1, le=20)
    max_upload_file_mb: int = Field(default=10, ge=1, le=50)
    max_stored_dossiers: int = Field(default=100, ge=10, le=1000)
    sample_dossier_dir: Path = Path("data/samples")
    sample_cache_path: Path = Path("data/samples/cached_demo_result.json")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
