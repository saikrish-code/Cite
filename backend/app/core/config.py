"""Core configuration and system settings for CiteRAG."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
SQLITE_PREFIXES = ("sqlite+aiosqlite:///", "sqlite:///")
INSECURE_JWT_KEYS = {
    "default-insecure-dev-key-change-in-production-1234567890",
    "supersecret-change-this-in-production-use-openssl-rand-hex-32",
}


class Settings(BaseSettings):
    """Application settings and environment variable validation."""

    model_config = SettingsConfigDict(
        # Absolute paths, so settings load the same way from any working directory.
        # Values in backend/.env take precedence over the repository root .env.
        env_file=(BACKEND_DIR.parent / ".env", BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        # KEY="" in an env file means "not set", not "use an empty string".
        env_ignore_empty=True,
        case_sensitive=True,
        extra="ignore",
    )

    # General Application
    PROJECT_NAME: str = "CiteRAG - Research Paper Assistant"
    VERSION: str = "0.1.0"
    ENVIRONMENT: str = "development"
    DEBUG: bool = True
    API_V1_STR: str = "/api/v1"

    # Server Binding
    BACKEND_HOST: str = "0.0.0.0"
    BACKEND_PORT: int = 8000

    # CORS
    CORS_ORIGINS: str = "http://localhost:3000,http://127.0.0.1:3000"

    @property
    def cors_origins_list(self) -> list[str]:
        """Convert comma-separated CORS_ORIGINS string into a list of origins.

        Returns:
            list[str]: Cleaned list of allowed origin URLs.
        """
        return [
            origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()
        ]

    # File Upload Limits
    MAX_UPLOAD_SIZE_MB: int = 50
    ALLOWED_UPLOAD_EXTENSIONS: str = ".pdf,.docx,.txt"

    @property
    def allowed_extensions_set(self) -> set[str]:
        """Convert comma-separated ALLOWED_UPLOAD_EXTENSIONS into a set of lowercase extensions.

        Returns:
            set[str]: Set of allowed file extensions (e.g. {'.pdf', '.docx', '.txt'}).
        """
        return {
            ext.strip().lower()
            for ext in self.ALLOWED_UPLOAD_EXTENSIONS.split(",")
            if ext.strip()
        }

    @property
    def max_upload_bytes(self) -> int:
        """Convert MAX_UPLOAD_SIZE_MB to bytes.

        Returns:
            int: Maximum upload size in bytes.
        """
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    # Security
    JWT_SECRET_KEY: str = Field(
        default="default-insecure-dev-key-change-in-production-1234567890",
        description="Secret key used for signing JWT tokens",
    )
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60

    # Relational database: SQLite by default so local setup needs no server
    DATABASE_URL: str = "sqlite+aiosqlite:///./citerag.db"

    # Where paper text is indexed: "chroma" (local disk) or "postgres" (pgvector)
    VECTOR_STORE: Literal["chroma", "postgres"] = "chroma"

    # Index during the upload request. Needed on hosts that pause a server once it
    # has replied, because background work would never finish there.
    INGEST_INLINE: bool = False

    # ChromaDB
    CHROMA_PERSIST_DIRECTORY: str = "./chroma_data"
    CHROMA_COLLECTION_NAME: str = "citerag_chunks"
    CHROMA_SERVER_HOST: str = "localhost"
    CHROMA_SERVER_PORT: int = 8001

    # Models
    EMBEDDING_MODEL_NAME: str = "BAAI/bge-small-en-v1.5"
    RERANKER_MODEL_NAME: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Hybrid Retrieval & Reranker Settings
    RETRIEVAL_MODE: str = "hybrid_rerank"  # "vector_only", "hybrid", or "hybrid_rerank"
    RETRIEVAL_VECTOR_TOP_K: int = 20
    RETRIEVAL_BM25_TOP_K: int = 20
    RRF_K: int = 60
    RERANKER_TOP_K: int = 4
    BM25_K1: float = 1.5
    BM25_B: float = 0.75

    # LLM Settings & API Keys
    LLM_PROVIDER: str = (
        "mock"  # "openai", "anthropic" / "claude", "gemini", "ollama", or "mock"
    )
    OPENAI_API_KEY: str | None = None
    OPENAI_MODEL: str = "gpt-4o-mini"
    OPENAI_BASE_URL: str | None = None

    ANTHROPIC_API_KEY: str | None = None
    ANTHROPIC_MODEL: str = "claude-sonnet-5-6"
    ANTHROPIC_BASE_URL: str | None = None

    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3.2"

    GEMINI_API_KEY: str | None = None
    GEMINI_MODEL: str = "gemini-helium"
    GEMINI_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta/openai/"

    LLM_TEMPERATURE: float = 0.0
    # Reasoning models spend part of this budget before writing the answer
    LLM_MAX_TOKENS: int = 4096

    @field_validator("DATABASE_URL")
    @classmethod
    def _anchor_sqlite_path(cls, url: str) -> str:
        """Resolve relative SQLite paths against the backend directory."""
        for prefix in SQLITE_PREFIXES:
            if url.startswith(prefix):
                path = url[len(prefix) :]
                if path and not path.startswith(":memory:"):
                    path = (BACKEND_DIR / path).resolve().as_posix()
                return f"sqlite+aiosqlite:///{path}"
        return url

    @field_validator("CHROMA_PERSIST_DIRECTORY")
    @classmethod
    def _anchor_chroma_path(cls, path: str) -> str:
        """Resolve a relative Chroma directory against the backend directory."""
        return path if path == ":memory:" else str((BACKEND_DIR / path).resolve())

    @model_validator(mode="after")
    def _require_secure_jwt_key(self) -> "Settings":
        """Refuse to run in production with a publicly known signing key."""
        if (
            self.ENVIRONMENT.lower() == "production"
            and self.JWT_SECRET_KEY in INSECURE_JWT_KEYS
        ):
            raise ValueError(
                "JWT_SECRET_KEY must be set to a private random value in production. "
                "Generate one with: openssl rand -hex 32"
            )
        return self

    @model_validator(mode="after")
    def _require_postgres_for_pgvector(self) -> "Settings":
        """Reject a Postgres vector store without a Postgres database."""
        if self.VECTOR_STORE == "postgres" and not self.DATABASE_URL.startswith(
            "postgres"
        ):
            raise ValueError("VECTOR_STORE=postgres needs a Postgres DATABASE_URL.")
        return self

    @property
    def llm_ready(self) -> bool:
        """Report whether the selected LLM provider has the key it needs."""
        required_keys = {
            "openai": self.OPENAI_API_KEY,
            "anthropic": self.ANTHROPIC_API_KEY,
            "claude": self.ANTHROPIC_API_KEY,
            "gemini": self.GEMINI_API_KEY,
        }
        provider = self.LLM_PROVIDER.strip().lower()
        return provider in {"ollama", "mock"} or bool(required_keys.get(provider))


@lru_cache
def get_settings() -> Settings:
    """Retrieve cached application settings instance.

    Returns:
        Settings: Singleton application settings instance.
    """
    return Settings()


settings = get_settings()
