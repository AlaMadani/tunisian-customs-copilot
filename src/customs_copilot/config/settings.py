from functools import lru_cache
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
    nvidia_api_key: SecretStr
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nim_parse_model: str = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
    nim_llm_model: str = "mistralai/mistral-large-4-1t-a52b"
    nim_embed_model: str = "nvidia/nemotron-3.5-embed-1b"
    nim_rerank_model: str = "nvidia/nemotron-3.5-lightning-30b-a3bb"

    # Optional Gemini backend for side-by-side evals
    gemini_api_key: SecretStr | None = None
    gemini_llm_model: str = "gemini-2.5-flash"

    # Deterministic pipeline guardrails
    max_reextraction_retries: int = Field(default=2, ge=0, le=5)
    weight_tolerance_pct: float = Field(default=0.02, ge=0.0, le=0.1)
    amount_tolerance_abs: float = Field(default=0.05, ge=0.0)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
