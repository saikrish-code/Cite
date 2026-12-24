"""Regression tests for bugs that broke local runs, sign-in, and chat."""

from __future__ import annotations

import io
import json

import docx
import pytest
from httpx import AsyncClient
from pydantic import ValidationError

from app.api.v1.endpoints import documents as documents_module
from app.core import database
from app.core.config import BACKEND_DIR, Settings, settings
from app.core.database import AsyncSessionLocal, Base, engine
from app.main import _fail_interrupted_documents
from app.models.document import Document
from app.services.llm import (
    ClaudeLLMClient,
    GeminiLLMClient,
    MockLLMClient,
    describe_llm_error,
    get_llm_client,
)
from app.services.parsers import DOCXParser, TXTParser
from app.services.rag import CITATION_PATTERN, _is_unknown_answer
from app.services.vector_store import ChromaVectorStore

CREDENTIALS = {"email": "reg@university.edu", "password": "Password123!"}


@pytest.fixture(autouse=True)
async def _clean_database():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)


async def _sign_up(client: AsyncClient) -> tuple[dict[str, str], str]:
    data = (await client.post("/api/v1/auth/signup", json=CREDENTIALS)).json()
    return {"Authorization": f"Bearer {data['access_token']}"}, data["user"]["id"]


def test_suite_never_uses_the_development_database() -> None:
    assert "citerag-tests-" in settings.DATABASE_URL
    assert "citerag-tests-" in settings.CHROMA_PERSIST_DIRECTORY


def test_blank_env_values_count_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    loaded = Settings(_env_file=None)
    assert loaded.OPENAI_BASE_URL is None
    assert loaded.llm_ready is False


def test_relative_storage_paths_do_not_depend_on_cwd() -> None:
    loaded = Settings(
        _env_file=None,
        DATABASE_URL="sqlite+aiosqlite:///./citerag.db",
        CHROMA_PERSIST_DIRECTORY="./chroma_data",
    )
    assert loaded.DATABASE_URL.endswith((BACKEND_DIR / "citerag.db").as_posix())
    assert loaded.CHROMA_PERSIST_DIRECTORY == str(BACKEND_DIR / "chroma_data")


def test_production_requires_private_jwt_key() -> None:
    with pytest.raises(ValidationError, match="JWT_SECRET_KEY"):
        Settings(_env_file=None, ENVIRONMENT="production")


def test_hosted_postgres_url_is_converted_for_asyncpg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        database.settings,
        "DATABASE_URL",
        "postgres://u:p%40ss@host/db?sslmode=require&channel_binding=require",
    )
    url = database.get_database_url()
    assert url == "postgresql+asyncpg://u:p%40ss@host/db?ssl=require"


@pytest.mark.parametrize("origin", ["http://localhost:3001", "http://127.0.0.1:3000"])
async def test_cors_allows_any_local_port(
    async_client: AsyncClient, origin: str
) -> None:
    res = await async_client.get("/health", headers={"Origin": origin})
    assert res.headers["access-control-allow-origin"] == origin


async def test_cors_rejects_other_sites(async_client: AsyncClient) -> None:
    res = await async_client.get("/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in res.headers


async def test_missing_and_bad_tokens_return_401(async_client: AsyncClient) -> None:
    assert (await async_client.get("/api/v1/auth/me")).status_code == 401
    res = await async_client.get(
        "/api/v1/auth/me", headers={"Authorization": "Bearer nope"}
    )
    assert res.status_code == 401


async def test_password_too_long_for_bcrypt_is_rejected_cleanly(
    async_client: AsyncClient,
) -> None:
    res = await async_client.post(
        "/api/v1/auth/signup", json={"email": "a@university.edu", "password": "x" * 100}
    )
    assert res.status_code == 422


async def test_interrupted_documents_do_not_stay_processing(
    async_client: AsyncClient,
) -> None:
    headers, user_id = await _sign_up(async_client)
    async with AsyncSessionLocal() as session:
        session.add(Document(id="d1", user_id=user_id, filename="a.pdf"))
        await session.commit()

    await _fail_interrupted_documents()

    res = await async_client.get("/api/v1/documents", headers=headers)
    doc = res.json()["documents"][0]
    assert doc["status"] == "failed"
    assert "interrupted" in doc["error_message"]


async def test_document_deleted_while_indexing_leaves_no_chunks(
    async_client: AsyncClient,
) -> None:
    _, user_id = await _sign_up(async_client)
    await documents_module._background_ingest(
        b"Text of a deleted paper.", "gone.txt", "gone-doc", user_id
    )
    assert ChromaVectorStore().get_chunks({"document_id": "gone-doc"}) == []


async def test_upload_then_chat_and_greeting(async_client: AsyncClient) -> None:
    headers, _ = await _sign_up(async_client)
    text = b"The Zephyr model reached 91 percent accuracy on the Orion benchmark."
    res = await async_client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={"file": ("zephyr.txt", io.BytesIO(text), "text/plain")},
    )
    assert res.status_code == 202

    res = await async_client.post(
        "/api/v1/chat", headers=headers, json={"query": "Zephyr accuracy on Orion?"}
    )
    citations = next(
        json.loads(line[6:])
        for line in res.text.splitlines()
        if line.startswith("data: ") and '"citations"' in line
    )["citations"]
    assert "91 percent" in res.text.replace('"}\n\nevent: token\ndata: {"token": "', "")
    assert citations[0]["filename"] == "zephyr.txt"
    assert 0.0 < citations[0]["score"] <= 1.0

    res = await async_client.post(
        "/api/v1/chat", headers=headers, json={"query": "Hello!"}
    )
    assert '"citations": []' in res.text
    assert "event: done" in res.text


async def test_invalid_chat_options_return_422(async_client: AsyncClient) -> None:
    headers, _ = await _sign_up(async_client)
    res = await async_client.post(
        "/api/v1/chat", headers=headers, json={"query": "q", "retrieval_mode": "bogus"}
    )
    assert res.status_code == 422
    res = await async_client.get("/api/v1/chat/history?limit=-1", headers=headers)
    assert res.status_code == 422


def test_provider_errors_never_expose_key_details() -> None:
    class AuthError(Exception):
        status_code = 401

    message = describe_llm_error(AuthError("Incorrect API key provided: sk-abc123"))
    assert "sk-abc123" not in message
    assert "API key" in message


def test_gemini_does_not_borrow_the_openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "openai-key")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", None)
    client = get_llm_client("gemini")
    assert isinstance(client, GeminiLLMClient)
    with pytest.raises(ValueError, match="GEMINI_API_KEY is not set"):
        client.generate("hi")


def test_claude_skips_thinking_blocks_and_omits_temperature() -> None:
    from types import SimpleNamespace as NS

    sent: dict = {}

    def create(**kwargs):
        sent.update(kwargs)
        return NS(content=[NS(type="thinking"), NS(type="text", text="Answer")])

    client = ClaudeLLMClient(api_key="k")
    client._sync_client = NS(messages=NS(create=create))
    assert client.generate("q") == "Answer"
    assert "temperature" not in sent


def test_mock_client_does_not_invent_findings() -> None:
    answer = MockLLMClient().generate(
        "Question:\nq\n\nContext Passages:\n[1] (Source: a.pdf, Page: 1)\nReal text."
        "\n\nInstructions:\nx"
    )
    assert "Real text. [1]" in answer


def test_citation_and_refusal_variants() -> None:
    found = [m.group(1) or m.group(2) for m in CITATION_PATTERN.finditer("a [1, 2] 【3†L1】")]
    assert found == ["1, 2", "3"]
    assert _is_unknown_answer("I don\u2019t know based on the provided context.")


def test_txt_parser_reads_windows_encodings() -> None:
    assert TXTParser().parse("héllo".encode("utf-16"), "a.txt").pages[0].text == "héllo"
    assert TXTParser().parse(b"\xef\xbb\xbfhi", "a.txt").pages[0].text == "hi"


def test_docx_parser_keeps_table_text() -> None:
    document = docx.Document()
    document.add_paragraph("Results")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Accuracy"
    table.cell(0, 1).text = "91%"
    buffer = io.BytesIO()
    document.save(buffer)
    parsed = DOCXParser().parse(buffer.getvalue(), "t.docx")
    assert "Accuracy | 91%" in parsed.pages[0].text


@pytest.mark.parametrize("filename", ["broken.pdf", "broken.docx"])
def test_damaged_file_has_readable_error(filename: str) -> None:
    """A damaged upload should explain itself instead of leaking a library error."""
    from app.services.parsers import get_parser

    with pytest.raises(ValueError, match="could not be opened"):
        get_parser(filename).parse(b"not a real document", filename)


async def test_inline_ingestion_returns_final_status(
    async_client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hosts that pause after replying need the file indexed before the reply."""
    monkeypatch.setattr(settings, "INGEST_INLINE", True)
    headers, _ = await _sign_up(async_client)
    for name, body, expected in (
        ("ok.txt", b"Readable text about Orion.", "ready"),
        ("bad.pdf", b"not a pdf", "failed"),
    ):
        res = await async_client.post(
            "/api/v1/documents/upload",
            headers=headers,
            files={"file": (name, io.BytesIO(body), "application/octet-stream")},
        )
        assert res.json()["status"] == expected


async def test_recent_upload_survives_another_instance_starting(
    async_client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "INGEST_INLINE", True)
    headers, user_id = await _sign_up(async_client)
    async with AsyncSessionLocal() as session:
        session.add(Document(id="d1", user_id=user_id, filename="a.pdf"))
        await session.commit()

    await _fail_interrupted_documents()

    res = await async_client.get("/api/v1/documents", headers=headers)
    assert res.json()["documents"][0]["status"] == "processing"


def test_postgres_store_needs_postgres_and_rejects_unknown_filters() -> None:
    from app.services.pg_vector_store import _where

    with pytest.raises(ValidationError, match="needs a Postgres"):
        Settings(_env_file=None, VECTOR_STORE="postgres")
    assert _where({"user_id": "u", "document_id": None}) == (
        "WHERE user_id = :user_id",
        {"user_id": "u"},
    )
    with pytest.raises(ValueError, match="Unsupported"):
        _where({"$or": []})
