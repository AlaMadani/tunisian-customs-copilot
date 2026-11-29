# src/customs_copilot/providers/factory.py
from customs_copilot.config.settings import Settings, get_settings
from customs_copilot.providers.base import ModelProvider
from customs_copilot.providers.nvidia_nim import NvidiaNimProvider


def get_model_provider(settings: Settings | None = None) -> ModelProvider:
    cfg = settings or get_settings()
    if cfg.active_provider == "nvidia_nim":
        return NvidiaNimProvider(settings=cfg)
    raise ValueError(f"Unsupported active_provider: {cfg.active_provider}")
