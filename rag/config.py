import os
from dataclasses import dataclass, field


def _env(name: str, default: str = "") -> str:
    return os.getenv(name) or default


@dataclass
class Settings:
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL"))
    base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL", "https://api.openai.com/v1"))
    api_key: str = field(default_factory=lambda: _env("LLM_API_KEY"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL"))
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL"))
    embed_dim: int = field(default_factory=lambda: int(_env("EMBED_DIM", "512")))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "4")))
    min_score: float = field(default_factory=lambda: float(_env("MIN_SCORE", "0.30")))
    price_in: float = field(default_factory=lambda: float(_env("PRICE_IN_PER_M", "0")))
    price_out: float = field(default_factory=lambda: float(_env("PRICE_OUT_PER_M", "0")))
