import sys

# Prevent broken torchcodec from attempting to load non-existent ffmpeg dlls on Windows/Python 3.14
if "torchcodec" not in sys.modules:
    sys.modules["torchcodec"] = None

import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import update

from app.api.v1.endpoints.health import check_health
from app.api.v1.router import api_router
from app.core.config import settings
from app.core.database import AsyncSessionLocal, init_db
from app.models.document import Document
from app.schemas.health import HealthResponse
from app.services.embeddings import SentenceTransformerEmbeddingService
from app.services.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)


async def _fail_interrupted_documents() -> None:
    """Mark documents whose ingestion was cut off by a restart as failed."""
    # With inline indexing, another instance may be working on a recent upload
    grace = timedelta(minutes=10) if settings.INGEST_INLINE else timedelta(0)
    async with AsyncSessionLocal() as session:
        await session.execute(
            update(Document)
            .where(
                Document.status == "processing",
                Document.created_at <= datetime.now(UTC) - grace,
            )
            .values(
                status="failed",
                error_message="Indexing was interrupted. Delete this file and upload it again.",
            )
        )
        await session.commit()


def _preload_models() -> None:
    """Load the embedding and reranker models so the first question is fast."""
    try:
        SentenceTransformerEmbeddingService().preload()
        CrossEncoderReranker().preload()
    except Exception as exc:
        logger.warning("Model preload failed, will retry on first use: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manage application startup and shutdown lifecycles.

    Args:
        app: FastAPI instance.

    Yields:
        None: Continues execution while the application is active.
    """
    # Startup actions: verify and initialize database tables
    await init_db()
    await _fail_interrupted_documents()
    if not settings.llm_ready:
        logger.error(
            "LLM_PROVIDER is '%s' but its API key is missing. Chat will fail until "
            "the key is set in backend/.env.",
            settings.LLM_PROVIDER,
        )
    preload_task = asyncio.create_task(asyncio.to_thread(_preload_models))
    yield
    preload_task.cancel()
    # Shutdown actions (e.g. closing connection pools, flushing telemetry)


def create_application() -> FastAPI:
    """Instantiate and configure the FastAPI application.

    Returns:
        FastAPI: Configured FastAPI application instance.
    """
    application = FastAPI(
        title=settings.PROJECT_NAME,
        version=settings.VERSION,
        openapi_url=f"{settings.API_V1_STR}/openapi.json",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # Set up CORS middleware
    if settings.cors_origins_list:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins_list,
            # Next.js moves to another port when 3000 is taken
            allow_origin_regex=(
                None
                if settings.ENVIRONMENT.lower() == "production"
                else r"http://(localhost|127\.0\.0\.1):\d+"
            ),
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    # Mount root health check endpoint directly at /health
    application.add_api_route(
        "/health",
        check_health,
        methods=["GET"],
        response_model=HealthResponse,
        tags=["Health"],
        summary="Root Health Check",
    )

    # Mount API v1 router
    application.include_router(api_router, prefix=settings.API_V1_STR)

    return application


app = create_application()
