"""Environment-backed application settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_FILE = Path(__file__).resolve().parents[3] / ".env"


class Settings(BaseSettings):
    """Small configuration surface for the API foundation."""

    model_config = SettingsConfigDict(
        env_prefix="ATLAS_",
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: str = "development"
    log_level: str = Field(default="INFO", min_length=1)
    api_prefix: str = Field(default="/api/v1", pattern=r"^/[A-Za-z0-9/_-]*$")
    chunk_size_chars: int = Field(default=1200, gt=0, le=10000)
    chunk_overlap_chars: int = Field(default=120, ge=0, le=9999)
    embedding_model_id: str = "intfloat/multilingual-e5-small"
    embedding_model_revision: str = Field(
        default="614241f622f53c4eeff9890bdc4f31cfecc418b3",
        pattern=r"^[a-f0-9]{40}$",
    )
    embedding_device: Literal["auto", "cpu", "cuda"] = "auto"
    embedding_batch_size: int = Field(default=8, ge=1, le=32)
    embedding_max_sequence_length: int = Field(default=512, ge=8, le=512)
    embedding_local_files_only: bool = False
    retrieval_top_k: int = Field(default=10, ge=1, le=100)
    bm25_k1: float = Field(default=1.5, gt=0, le=10)
    bm25_b: float = Field(default=0.75, ge=0, le=1)
    bm25_max_query_terms: int = Field(default=32, ge=1, le=128)
    bm25_max_postings: int = Field(default=100_000, ge=1, le=1_000_000)
    database_url: SecretStr | None = None
    source_owner_database_url: SecretStr | None = None
    source_reader_database_url: SecretStr | None = None
    source_owner_password: SecretStr | None = None
    source_reader_password: SecretStr | None = None

    @model_validator(mode="after")
    def validate_chunking_limits(self) -> "Settings":
        if self.chunk_overlap_chars >= self.chunk_size_chars:
            raise ValueError("chunk_overlap_chars must be smaller than chunk_size_chars")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return cached settings loaded from environment and optional `.env`."""

    return Settings()
