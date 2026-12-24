"""Pytest fixtures and configuration."""

import os
import tempfile
from collections.abc import AsyncGenerator

# The integration tests drop all tables. Point the app at throwaway storage before
# it is imported, so a test run can never erase the development database.
_TEST_DIR = tempfile.mkdtemp(prefix="citerag-tests-")
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{_TEST_DIR}/test.db"
os.environ["CHROMA_PERSIST_DIRECTORY"] = os.path.join(_TEST_DIR, "chroma")
os.environ["CHROMA_SERVER_HOST"] = "localhost"
os.environ["LLM_PROVIDER"] = "mock"
os.environ["ENVIRONMENT"] = "development"

import pytest  # noqa: E402
from httpx import ASGITransport, AsyncClient  # noqa: E402

from app.main import app  # noqa: E402


@pytest.fixture
async def async_client() -> AsyncGenerator[AsyncClient, None]:
    """Provide an asynchronous HTTP client for testing endpoints.

    Yields:
        AsyncClient: Configured async HTTP client bound to the FastAPI app.
    """
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client
