from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"

REQUIRED_SECRETS = (
    "postgres_user",
    "postgres_password",
    "postgres_db",
    "qdrant_api_key",
    "llm_api_key",
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    postgres_user: str = ""
    postgres_password: str = ""
    postgres_db: str = ""
    qdrant_api_key: str = ""
    llm_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("LLM_API_KEY", "OPENCODE_GO_API_KEY"),
    )

    postgres_host: str = "localhost"
    postgres_port: int = 5432

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "interview_questions"

    embedding_model: str = "intfloat/multilingual-e5-large"
    embedding_dim: int = 1024
    reranker_model: str = "BAAI/bge-reranker-v2-m3"

    llm_model: str = "deepseek-v4-flash"
    llm_base_url: str = "https://opencode.ai/zen/go/v1"

    seed: int = 42
    dense_top_k: int = 20
    sparse_top_k: int = 20
    fused_top_k: int = 20
    rrf_k: int = 60
    rerank_top_n: int = 5

    @model_validator(mode="after")
    def _require_secrets(self) -> Settings:
        missing = [name for name in REQUIRED_SECRETS if not getattr(self, name)]
        if missing:
            raise ValueError(
                f"Missing required settings (set them in {ENV_FILE}): "
                f"{', '.join(missing)}"
            )
        return self

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql+psycopg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
