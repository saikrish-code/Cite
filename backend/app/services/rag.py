"""Retrieval-Augmented Generation (RAG) question answering service.

Orchestrates:
1. Vector retrieval of top-k context passages from BaseVectorStore
2. Prompt construction enforcing strict context grounding and [1], [2] citations
3. Answer generation via BaseLLMClient (OpenAI, Claude, Ollama, or Mock)
4. Inline citation parsing and structured provenance resolution into Citation schemas
5. "I don't know" handling when context is missing or insufficient
6. Streaming token-by-token generation with post-stream citation resolution
"""

from __future__ import annotations

import logging
import re
from collections.abc import AsyncIterator
from typing import Any

from app.schemas.chat import ChatHistoryEntry, Citation, RAGResponse, RetrievalMetrics
from app.schemas.document import VectorSearchResult
from app.services.hybrid_retriever import HybridRetriever
from app.services.intent import IntentCategory, IntentClassifier
from app.services.llm import BaseLLMClient, describe_llm_error, get_llm_client
from app.services.vector_store import BaseVectorStore, get_vector_store

logger = logging.getLogger(__name__)

STRICT_RAG_SYSTEM_PROMPT = """You are a rigorous, factual academic research assistant.
Your task is to answer the user's question relying EXCLUSIVELY on the provided numbered context passages.

Strict rules:
1. Answer ONLY using facts directly stated in the context passages below. Do NOT use external knowledge, extrapolate, or speculate.
2. For every factual claim made in your response, cite the supporting context passage using its bracketed number, e.g., [1] or [1][2].
3. If the provided context does not contain sufficient information to answer the question, state: "I don't know based on the provided context." Do not invent or guess an answer.
4. Keep the answer direct, objective, and well-structured."""

UNKNOWN_PHRASES = (
    "i don't know",
    "i do not know",
    "insufficient context",
    "not mentioned in the context",
    "not provided in the context",
    "cannot answer based on the provided context",
)

EMPTY_ANSWER_ERROR = (
    "The model returned an empty answer. Try again, or raise LLM_MAX_TOKENS."
)

# Matches [1], [1, 2] and the full-width form some models write: 【1†source】
CITATION_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]|【(\d+)[^】]*】")


def _is_unknown_answer(answer: str) -> bool:
    """Detect a refusal, treating curly apostrophes like straight ones."""
    normalized = answer.lower().replace("\u2019", "'")
    return any(phrase in normalized for phrase in UNKNOWN_PHRASES)


class RAGService:
    """End-to-end RAG answer service with citation enforcement and source grounding.

    Args:
        vector_store: Vector store used for semantic similarity search. Defaults to the configured store.
        llm_client: LLM client used for grounded answer synthesis. Defaults to get_llm_client().
        system_prompt: Custom system prompt instructions. Defaults to STRICT_RAG_SYSTEM_PROMPT.
        retriever: Multi-stage hybrid retriever. Defaults to HybridRetriever(vector_store=vector_store).
    """

    def __init__(
        self,
        vector_store: BaseVectorStore | None = None,
        llm_client: BaseLLMClient | None = None,
        system_prompt: str = STRICT_RAG_SYSTEM_PROMPT,
        retriever: HybridRetriever | None = None,
    ) -> None:
        self.vector_store = vector_store or get_vector_store()
        self.llm_client = llm_client or get_llm_client()
        self.system_prompt = system_prompt
        self.retriever = retriever or HybridRetriever(vector_store=self.vector_store)
        self.intent_classifier = IntentClassifier(llm_client=self.llm_client)

    def _build_context_and_prompt(
        self, query: str, search_results: list[VectorSearchResult]
    ) -> tuple[str, dict[int, VectorSearchResult]]:
        """Construct prompt context blocks and map 1-indexed source IDs to results.

        Args:
            query: User search query.
            search_results: Retrieved chunks from vector search.

        Returns:
            tuple[str, dict[int, VectorSearchResult]]:
                - Formatted user prompt containing question and numbered context blocks.
                - Mapping of source_id (1, 2, ...) to original VectorSearchResult.
        """
        source_map: dict[int, VectorSearchResult] = {}
        context_blocks: list[str] = []

        for idx, result in enumerate(search_results, start=1):
            source_map[idx] = result
            filename = result.metadata.filename
            page = result.metadata.page
            clean_text = result.text.strip()
            block = f"[{idx}] (Source: {filename}, Page: {page})\n{clean_text}"
            context_blocks.append(block)

        joined_context = "\n\n".join(context_blocks)
        user_prompt = (
            f"Question:\n{query}\n\n"
            f"Context Passages:\n{joined_context}\n\n"
            "Instructions:\n"
            "Answer the question above using ONLY the facts from the Context Passages. "
            "Cite each claim using its passage number (e.g. [1], [2]). "
            "If the context does not contain enough information to answer, state: "
            '"I don\'t know based on the provided context."'
        )
        return user_prompt, source_map

    def _parse_citations(
        self,
        raw_answer: str,
        source_map: dict[int, VectorSearchResult],
        snippet_length: int = 250,
    ) -> list[Citation]:
        """Extract inline citations like [1], [2] from text and map to source metadata.

        Args:
            raw_answer: Model output text.
            source_map: Mapping of passage IDs to VectorSearchResults.
            snippet_length: Maximum characters for the citation snippet excerpt.

        Returns:
            list[Citation]: Resolved structured citations.
        """
        cited_indices = [
            int(number)
            for match in CITATION_PATTERN.finditer(raw_answer)
            for number in (match.group(1) or match.group(2)).split(",")
        ]
        # Preserve first occurrence order
        unique_indices: list[int] = list(dict.fromkeys(cited_indices))

        citations: list[Citation] = []
        for src_id in unique_indices:
            if src_id in source_map:
                res = source_map[src_id]
                snippet = res.text.strip()
                if len(snippet) > snippet_length:
                    snippet = snippet[:snippet_length] + "..."

                citations.append(
                    Citation(
                        source_id=src_id,
                        filename=res.metadata.filename,
                        page=res.metadata.page,
                        snippet=snippet,
                        score=res.score,
                    )
                )

        return citations

    def _resolve_filters(
        self,
        filters: dict[str, Any] | None,
        document_id: str | None,
        user_id: str | None,
    ) -> dict[str, Any] | None:
        """Merge explicit document_id and user_id into filters mapping."""
        resolved: dict[str, Any] = dict(filters or {})
        if document_id:
            resolved["document_id"] = document_id
        if user_id:
            resolved["user_id"] = user_id
        return resolved or None

    def answer(
        self,
        query: str,
        k: int = 4,
        filters: dict[str, Any] | None = None,
        document_id: str | None = None,
        user_id: str | None = None,
        retrieval_mode: str | None = None,
        history: list[ChatHistoryEntry] | None = None,
    ) -> RAGResponse:
        """Synchronously retrieve context, prompt LLM, and return structured grounded response.

        Args:
            query: Question to answer.
            k: Number of context passages to retrieve.
            filters: Optional metadata filters.
            document_id: Optional document scope filter.
            user_id: Optional user multi-tenancy filter.
            retrieval_mode: Optional retrieval mode override ("vector_only", "hybrid", "hybrid_rerank").

        Returns:
            RAGResponse: Structured answer with resolved citations and stage latency metrics.
        """
        cleaned_query = query.strip()
        if not cleaned_query:
            return RAGResponse(
                query=query,
                answer="I don't know based on the provided context.",
                citations=[],
                context_found=False,
            )

        intent = self.intent_classifier.classify(cleaned_query, history)
        if intent == IntentCategory.CONVERSATIONAL:
            sys_prompt = "You are a helpful assistant. Keep your answer concise and conversational."
            user_prompt = f"User: {cleaned_query}"
            raw_answer = self.llm_client.generate(prompt=user_prompt, system_prompt=sys_prompt).strip()
            return RAGResponse(
                query=cleaned_query,
                answer=raw_answer,
                citations=[],
                context_found=True,
            )
        elif intent == IntentCategory.AMBIGUOUS:
            return RAGResponse(
                query=cleaned_query,
                answer="I can help with that. Do you want me to explain it using the information from the indexed research papers?",
                citations=[],
                context_found=True,
            )

        merged_filters = self._resolve_filters(filters, document_id, user_id)
        search_results, metrics = self.retriever.retrieve(
            query=cleaned_query,
            k=k,
            filters=merged_filters,
            mode=retrieval_mode,
        )

        metrics_schema = RetrievalMetrics(**metrics.to_dict())

        if not search_results:
            return RAGResponse(
                query=cleaned_query,
                answer="I don't know based on the provided context.",
                citations=[],
                context_found=False,
                retrieval_metrics=metrics_schema,
            )

        user_prompt, source_map = self._build_context_and_prompt(
            cleaned_query, search_results
        )

        raw_answer = self.llm_client.generate(
            prompt=user_prompt,
            system_prompt=self.system_prompt,
        ).strip()

        is_unknown = _is_unknown_answer(raw_answer)
        if is_unknown:
            return RAGResponse(
                query=cleaned_query,
                answer=raw_answer,
                citations=[],
                context_found=False,
                retrieval_metrics=metrics_schema,
            )

        citations = self._parse_citations(raw_answer, source_map)

        return RAGResponse(
            query=cleaned_query,
            answer=raw_answer,
            citations=citations,
            context_found=True,
            retrieval_metrics=metrics_schema,
        )

    async def aanswer(
        self,
        query: str,
        k: int = 4,
        filters: dict[str, Any] | None = None,
        document_id: str | None = None,
        user_id: str | None = None,
        retrieval_mode: str | None = None,
        history: list[ChatHistoryEntry] | None = None,
    ) -> RAGResponse:
        """Asynchronously retrieve context, prompt LLM, and return structured grounded response.

        Args:
            query: Question to answer.
            k: Number of context passages to retrieve.
            filters: Optional metadata filters.
            document_id: Optional document scope filter.
            user_id: Optional user multi-tenancy filter.
            retrieval_mode: Optional retrieval mode override ("vector_only", "hybrid", "hybrid_rerank").

        Returns:
            RAGResponse: Structured answer with resolved citations and stage latency metrics.
        """
        cleaned_query = query.strip()
        if not cleaned_query:
            return RAGResponse(
                query=query,
                answer="I don't know based on the provided context.",
                citations=[],
                context_found=False,
            )

        intent = await self.intent_classifier.aclassify(cleaned_query, history)
        if intent == IntentCategory.CONVERSATIONAL:
            sys_prompt = "You are a helpful assistant. Keep your answer concise and conversational."
            user_prompt = f"User: {cleaned_query}"
            raw_answer = (await self.llm_client.agenerate(prompt=user_prompt, system_prompt=sys_prompt)).strip()
            return RAGResponse(
                query=cleaned_query,
                answer=raw_answer,
                citations=[],
                context_found=True,
            )
        elif intent == IntentCategory.AMBIGUOUS:
            return RAGResponse(
                query=cleaned_query,
                answer="I can help with that. Do you want me to explain it using the information from the indexed research papers?",
                citations=[],
                context_found=True,
            )

        merged_filters = self._resolve_filters(filters, document_id, user_id)
        search_results, metrics = await self.retriever.aretrieve(
            query=cleaned_query,
            k=k,
            filters=merged_filters,
            mode=retrieval_mode,
        )

        metrics_schema = RetrievalMetrics(**metrics.to_dict())

        if not search_results:
            return RAGResponse(
                query=cleaned_query,
                answer="I don't know based on the provided context.",
                citations=[],
                context_found=False,
                retrieval_metrics=metrics_schema,
            )

        user_prompt, source_map = self._build_context_and_prompt(
            cleaned_query, search_results
        )

        raw_answer = (
            await self.llm_client.agenerate(
                prompt=user_prompt,
                system_prompt=self.system_prompt,
            )
        ).strip()

        is_unknown = _is_unknown_answer(raw_answer)
        if is_unknown:
            return RAGResponse(
                query=cleaned_query,
                answer=raw_answer,
                citations=[],
                context_found=False,
                retrieval_metrics=metrics_schema,
            )

        citations = self._parse_citations(raw_answer, source_map)

        return RAGResponse(
            query=cleaned_query,
            answer=raw_answer,
            citations=citations,
            context_found=True,
            retrieval_metrics=metrics_schema,
        )

    async def astream_answer(
        self,
        query: str,
        k: int = 4,
        filters: dict[str, Any] | None = None,
        document_id: str | None = None,
        user_id: str | None = None,
        retrieval_mode: str | None = None,
        history: list[ChatHistoryEntry] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream RAG answer token-by-token, then yield citations as final events.

        Yields dictionaries with an ``event`` key indicating the event type:
        - ``{"event": "token", "data": {"token": "..."}}`` — individual token
        - ``{"event": "citations", "data": {"citations": [...], "context_found": bool, "retrieval_metrics": {...}}}``
        - ``{"event": "done", "data": {"query": "...", "answer": "..."}}``
        - ``{"event": "error", "data": {"detail": "..."}}`` — on exception

        Args:
            query: Question to answer.
            k: Number of context passages to retrieve.
            filters: Optional metadata filters.
            document_id: Optional document scope filter.
            user_id: Optional user multi-tenancy filter.
            retrieval_mode: Optional retrieval mode override ("vector_only", "hybrid", "hybrid_rerank").

        Yields:
            dict[str, Any]: SSE-compatible event dictionaries.
        """
        cleaned_query = query.strip()
        if not cleaned_query:
            yield {
                "event": "token",
                "data": {"token": "I don't know based on the provided context."},
            }
            yield {
                "event": "citations",
                "data": {"citations": [], "context_found": False},
            }
            yield {
                "event": "done",
                "data": {
                    "query": query,
                    "answer": "I don't know based on the provided context.",
                },
            }
            return

        intent = await self.intent_classifier.aclassify(cleaned_query, history)
        if intent == IntentCategory.CONVERSATIONAL:
            sys_prompt = "You are a helpful assistant. Keep your answer concise and conversational."
            user_prompt = f"User: {cleaned_query}"
            accumulated_answer = ""
            try:
                async for token in self.llm_client.astream_generate(prompt=user_prompt, system_prompt=sys_prompt):
                    accumulated_answer += token
                    yield {"event": "token", "data": {"token": token}}
            except Exception as exc:
                logger.exception("Error during LLM conversational streaming for query: %s", cleaned_query)
                yield {"event": "error", "data": {"detail": describe_llm_error(exc)}}
                return

            yield {"event": "citations", "data": {"citations": [], "context_found": True}}
            yield {"event": "done", "data": {"query": cleaned_query, "answer": accumulated_answer}}
            return

        elif intent == IntentCategory.AMBIGUOUS:
            answer = "I can help with that. Do you want me to explain it using the information from the indexed research papers?"
            yield {"event": "token", "data": {"token": answer}}
            yield {"event": "citations", "data": {"citations": [], "context_found": True}}
            yield {"event": "done", "data": {"query": cleaned_query, "answer": answer}}
            return

        # Retrieve context via multi-stage hybrid retriever
        merged_filters = self._resolve_filters(filters, document_id, user_id)
        search_results, metrics = await self.retriever.aretrieve(
            query=cleaned_query,
            k=k,
            filters=merged_filters,
            mode=retrieval_mode,
        )

        if not search_results:
            no_context_answer = "I don't know based on the provided context."
            yield {"event": "token", "data": {"token": no_context_answer}}
            yield {
                "event": "citations",
                "data": {
                    "citations": [],
                    "context_found": False,
                    "retrieval_metrics": metrics.to_dict(),
                },
            }
            yield {
                "event": "done",
                "data": {"query": cleaned_query, "answer": no_context_answer},
            }
            return

        # Build prompt and stream LLM
        user_prompt, source_map = self._build_context_and_prompt(
            cleaned_query, search_results
        )

        accumulated_answer = ""
        try:
            async for token in self.llm_client.astream_generate(
                prompt=user_prompt,
                system_prompt=self.system_prompt,
            ):
                accumulated_answer += token
                yield {"event": "token", "data": {"token": token}}
        except Exception as exc:
            logger.exception("Error during LLM streaming for query: %s", cleaned_query)
            yield {"event": "error", "data": {"detail": describe_llm_error(exc)}}
            return

        # Post-stream: parse citations from full answer
        accumulated_answer = accumulated_answer.strip()
        if not accumulated_answer:
            yield {"event": "error", "data": {"detail": EMPTY_ANSWER_ERROR}}
            return

        is_unknown = _is_unknown_answer(accumulated_answer)

        if is_unknown:
            citations: list[Citation] = []
            context_found = False
        else:
            citations = self._parse_citations(accumulated_answer, source_map)
            context_found = True

        # Yield citations event with stage latency metrics
        yield {
            "event": "citations",
            "data": {
                "citations": [c.model_dump() for c in citations],
                "context_found": context_found,
                "retrieval_metrics": metrics.to_dict(),
            },
        }

        # Yield done event
        yield {
            "event": "done",
            "data": {"query": cleaned_query, "answer": accumulated_answer},
        }

