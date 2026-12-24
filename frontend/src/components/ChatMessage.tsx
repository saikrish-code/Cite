"use client";

import React, { memo, useState, useEffect } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Check, CircleAlert, Copy } from "lucide-react";
import { Citation, RetrievalMetrics } from "@/lib/api";

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  retrievalMetrics?: RetrievalMetrics | null;
  contextFound?: boolean;
  isStreaming?: boolean;
  error?: string;
  createdAt: string;
}

interface ChatMessageProps {
  message: Message;
  onSelectCitation: (citation: Citation) => void;
}

function useSmoothStreaming(content: string, isStreaming: boolean, speedMs: number = 35) {
  const [displayedContent, setDisplayedContent] = useState(content);

  useEffect(() => {
    if (!isStreaming || displayedContent === content) return;

    // Start over if the text was replaced rather than extended
    const shown = content.startsWith(displayedContent) ? displayedContent : "";
    const diff = content.length - shown.length;
    let nextIndex = shown.length;
    
    if (diff > 150) {
      // If we are way behind, jump ahead by a larger chunk to catch up
      nextIndex += Math.floor(diff / 3);
    } else {
      // Find the next space or word boundary
      const remaining = content.substring(shown.length);
      const nextSpaceMatch = remaining.match(/[\s\n]/);
      if (nextSpaceMatch && nextSpaceMatch.index !== undefined) {
        // add up to and including the next space
        nextIndex += nextSpaceMatch.index + 1;
      } else {
        // If no space found, just add a few chars (or the rest if it's the last word)
        nextIndex += remaining.length > 5 ? 3 : remaining.length;
      }
    }
    
    const timeout = setTimeout(() => {
      setDisplayedContent(content.substring(0, nextIndex));
    }, speedMs);

    return () => clearTimeout(timeout);
  }, [content, displayedContent, isStreaming, speedMs]);

  return isStreaming ? displayedContent : content;
}

function ChatMessage({
  message,
  onSelectCitation,
}: ChatMessageProps) {
  const [copied, setCopied] = useState(false);
  const isAssistant = message.role === "assistant";
  
  const displayedContent = useSmoothStreaming(message.content, !!message.isStreaming);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(message.content);
    } catch {
      return; // Clipboard access was denied
    }
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const getCitation = (id: number): Citation | undefined =>
    message.citations?.find((c) => c.source_id === id);

  // Custom text renderer to transform [1], [2] into highlighted citations
  const renderTextWithCitations = (text: string) => {
    const parts: React.ReactNode[] = [];
    // Matches [1], [1, 2] and the full-width form some models write: 【1†source】
    const regex = /\[(\d+(?:\s*,\s*\d+)*)\]|【(\d+)[^】]*】/g;
    let lastIndex = 0;

    for (const match of text.matchAll(regex)) {
      parts.push(text.substring(lastIndex, match.index));
      lastIndex = match.index + match[0].length;

      for (const id of (match[1] ?? match[2]).split(",")) {
        const sourceId = parseInt(id, 10);
        const citation = getCitation(sourceId);
        const key = `${match.index}-${sourceId}`;

        // Sources arrive when the answer ends; until then there is nothing to open
        if (!citation) {
          parts.push(
            <span key={key} className="mx-0.5 font-mono text-xs text-muted">
              {sourceId}
            </span>
          );
          continue;
        }

        parts.push(
          <button
            key={key}
            type="button"
            onClick={() => onSelectCitation(citation)}
            title={`${citation.filename}, page ${citation.page}`}
            aria-label={`Open citation ${sourceId}`}
            className="mx-0.5 inline-block min-w-5 rounded-sm bg-mark px-1 text-center align-baseline font-mono text-xs font-medium leading-5 transition-colors hover:bg-ink hover:text-page"
          >
            {sourceId}
          </button>
        );
      }
    }

    parts.push(text.substring(lastIndex));
    return parts;
  };

  const withCitations = (children: React.ReactNode) =>
    React.Children.map(children, (child) =>
      typeof child === "string" ? renderTextWithCitations(child) : child
    );

  if (!isAssistant) {
    return (
      <div className="mx-auto w-full max-w-3xl px-4 pt-10 md:px-6">
        <p className="mb-2 text-xs tabular-nums text-muted">You, {message.createdAt}</p>
        <p className="whitespace-pre-wrap break-words font-serif text-2xl leading-8">
          {message.content}
        </p>
      </div>
    );
  }

  return (
    <div className="mx-auto w-full max-w-3xl space-y-6 px-4 pb-10 pt-4 md:px-6">
      {message.error && (
        <p
          role="alert"
          className="flex items-start gap-2 rounded-lg bg-bad-soft p-3 text-sm text-bad"
        >
          <CircleAlert className="mt-0.5" />
          <span className="min-w-0 break-words">{message.error}</span>
        </p>
      )}

      {message.contextFound === false && !message.isStreaming && (
        <p className="border-l-2 border-line-strong pl-4 text-sm text-soft">
          Your papers don&apos;t contain enough information to answer this
        </p>
      )}

      <div className="answer">
        <ReactMarkdown
          remarkPlugins={[remarkGfm]}
          components={{
            // Citation markers can appear in any of these elements
            p: ({ children }) => <p>{withCitations(children)}</p>,
            li: ({ children }) => <li>{withCitations(children)}</li>,
            td: ({ children }) => <td>{withCitations(children)}</td>,
            strong: ({ children }) => <strong>{withCitations(children)}</strong>,
            em: ({ children }) => <em>{withCitations(children)}</em>,
            table: ({ children }) => (
              <div className="table-scroll">
                <table>{children}</table>
              </div>
            ),
          }}
        >
          {displayedContent}
        </ReactMarkdown>
        {message.isStreaming && !displayedContent && (
          <p role="status" className="text-muted">
            Reading your papers
          </p>
        )}
      </div>

      {message.citations && message.citations.length > 0 && (
        <section aria-label="Sources">
          <h3 className="mb-2 text-[13px] text-muted">Sources</h3>
          <ul className="border-t border-line">
            {message.citations.map((c) => (
              <li key={c.source_id} className="border-b border-line">
                <button
                  onClick={() => onSelectCitation(c)}
                  className="flex h-10 w-full items-center gap-3 text-left text-sm transition-colors hover:bg-raised"
                >
                  <span className="min-w-5 rounded-sm bg-mark px-1 text-center font-mono text-xs leading-5">
                    {c.source_id}
                  </span>
                  <span className="min-w-0 flex-1 truncate">{c.filename}</span>
                  <span className="shrink-0 pr-2 tabular-nums text-muted">Page {c.page}</span>
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}

      {!message.isStreaming && message.content && (
        <div className="flex items-start justify-between gap-4 text-xs leading-5 text-muted">
          {message.retrievalMetrics ? (
            <RetrievalTimes metrics={message.retrievalMetrics} />
          ) : (
            <span />
          )}
          <button
            onClick={handleCopy}
            className="-my-1.5 flex h-8 shrink-0 items-center gap-2 rounded-lg px-2 transition-colors hover:bg-raised hover:text-ink"
          >
            {copied ? <Check /> : <Copy />}
            {copied ? "Copied" : "Copy"}
          </button>
        </div>
      )}
    </div>
  );
}

// Re-rendering rebuilds the markdown, which would drop focus from an open citation
export default memo(ChatMessage);

const MODE_LABELS: Record<string, string> = {
  hybrid_rerank: "Hybrid + rerank",
  hybrid: "Hybrid",
  vector_only: "Vector only",
};

/** How long each search stage took. */
function RetrievalTimes({ metrics: m }: { metrics: RetrievalMetrics }) {
  const mode = m.mode || m.retrieval_mode || "hybrid_rerank";
  const format = (ms: number) => (ms < 1 ? "<1 ms" : `${Math.round(ms)} ms`);
  const stages: [string, number | null | undefined][] = [
    ["vector", m.vector_ms ?? m.vector_latency_ms],
    ["BM25", m.bm25_ms ?? m.bm25_latency_ms],
    ["merge", m.rrf_ms ?? m.rrf_latency_ms],
    ["rerank", m.rerank_ms ?? m.rerank_latency_ms],
  ];
  return (
    <p className="tabular-nums">
      {MODE_LABELS[mode] ?? mode}, searched in {format(m.total_ms ?? m.total_retrieval_ms ?? 0)}
      <span className="hidden sm:inline">
        {" ("}
        {stages
          .filter((s): s is [string, number] => s[1] != null)
          .map(([name, ms]) => `${name} ${format(ms)}`)
          .join(", ")}
        {")"}
      </span>
    </p>
  );
}
