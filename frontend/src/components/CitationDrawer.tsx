"use client";

import React, { useEffect, useRef } from "react";
import { X } from "lucide-react";
import { Citation } from "@/lib/api";

interface CitationDrawerProps {
  citation: Citation | null;
  onClose: () => void;
}

export default function CitationDrawer({
  citation,
  onClose,
}: CitationDrawerProps) {
  const closeRef = useRef<HTMLButtonElement>(null);

  // Escape closes the panel; focus returns to the citation that opened it
  useEffect(() => {
    if (!citation) return;
    const opener = document.activeElement as HTMLElement | null;
    closeRef.current?.focus();
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      opener?.focus();
    };
  }, [citation, onClose]);

  if (!citation) return null;

  const { source_id: sourceId, filename, page, score, snippet } = citation;
  const scorePercent = Math.min(100, Math.max(0, Math.round(score * 100)));

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <div
        onClick={onClose}
        className="absolute inset-0 animate-fade bg-ink/20"
        aria-hidden="true"
      />

      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="citation-title"
        className="relative flex h-full w-full max-w-lg animate-slide flex-col border-l border-line bg-raised"
      >
        <div className="flex h-14 shrink-0 items-center justify-between gap-4 pl-6 pr-4">
          <h2 id="citation-title" className="flex items-center gap-2 text-sm font-medium">
            <span className="rounded-sm bg-mark px-1 font-mono text-xs leading-5">
              {sourceId}
            </span>
            Cited passage
          </h2>
          <button
            ref={closeRef}
            onClick={onClose}
            className="flex size-9 items-center justify-center rounded-lg text-muted transition-colors hover:bg-line hover:text-ink"
            aria-label="Close"
          >
            <X />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto px-4 pb-6 sm:px-6">
          {/* The page the passage came from */}
          <article className="flex min-h-96 flex-col rounded-sm bg-card px-6 pb-6 pt-8 shadow-[0_1px_2px_rgba(0,0,0,0.05),0_8px_24px_rgba(0,0,0,0.06)] sm:px-10 sm:pt-10">
            <p className="mb-6 break-words border-b border-line pb-4 text-xs text-muted">
              {filename}
            </p>
            <p className="flex-1 whitespace-pre-wrap break-words font-serif text-[17px] leading-7">
              <span className="highlight">{snippet.trim()}</span>
            </p>
            <p className="mt-8 text-center font-serif text-sm tabular-nums text-muted">
              {page}
            </p>
          </article>

          <dl className="mt-6 grid grid-cols-2 gap-4 text-sm">
            <div>
              <dt className="text-xs text-muted">Page</dt>
              <dd className="mt-1 tabular-nums">{page}</dd>
            </div>
            <div>
              <dt className="text-xs text-muted">Match with your question</dt>
              <dd className="mt-1 tabular-nums">
                {scorePercent < 1 ? "<1" : scorePercent}%
              </dd>
            </div>
          </dl>
          <p className="mt-6 text-[13px] leading-5 text-muted">
            An excerpt of the passage the model was given for citation {sourceId}. Check that
            it supports the answer.
          </p>
        </div>
      </div>
    </div>
  );
}
