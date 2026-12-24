"use client";

import React, { useState, useRef, useEffect } from "react";
import { ArrowUp, Square } from "lucide-react";

interface ChatInputProps {
  onSendMessage: (query: string) => void;
  isStreaming: boolean;
  onStopStreaming: () => void;
  disabled?: boolean;
  activeDocName?: string | null;
}

export default function ChatInput({
  onSendMessage,
  isStreaming,
  onStopStreaming,
  disabled = false,
  activeDocName = null,
}: ChatInputProps) {
  const [input, setInput] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Auto-resize textarea as user types
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
      textareaRef.current.style.height = `${Math.min(
        textareaRef.current.scrollHeight,
        200
      )}px`;
    }
  }, [input]);

  const handleSubmit = (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (isStreaming) return; // Keep the draft; the stop button ends the answer
    const trimmed = input.trim();
    if (!trimmed || disabled) return;

    onSendMessage(trimmed);
    setInput("");
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    // Enter also confirms text in input methods such as Japanese or Hindi
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      handleSubmit();
    }
  };

  return (
    <div className="mx-auto w-full max-w-3xl px-4 pb-4 pt-2 md:px-6">
      <form
        onSubmit={handleSubmit}
        className="rounded-2xl border border-line-strong bg-card p-2 shadow-[0_1px_2px_rgba(0,0,0,0.05)] transition-colors focus-within:border-ink"
      >
        {activeDocName && (
          <p className="truncate px-2 pt-1 text-xs text-muted">
            Searching only <span className="text-ink">{activeDocName}</span>
          </p>
        )}

        <div className="flex items-end gap-2">
          <textarea
            ref={textareaRef}
            rows={1}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={disabled}
            aria-label="Your question"
            placeholder={activeDocName ? "Ask about this paper" : "Ask about your papers"}
            className="max-h-48 min-h-10 w-full resize-none bg-transparent px-2 py-2 text-base leading-6 placeholder:text-muted focus:outline-none sm:text-[15px]"
          />

          {isStreaming ? (
            <button
              type="button"
              onClick={onStopStreaming}
              className="flex size-10 shrink-0 items-center justify-center rounded-lg border border-line-strong transition-colors hover:bg-raised"
              aria-label="Stop answering"
              title="Stop answering"
            >
              <Square className="fill-current" />
            </button>
          ) : (
            <button
              type="submit"
              disabled={!input.trim() || disabled}
              className="flex size-10 shrink-0 items-center justify-center rounded-lg bg-ink text-page transition-colors hover:bg-soft disabled:cursor-not-allowed disabled:bg-raised disabled:text-muted"
              aria-label="Ask"
              title="Ask"
            >
              <ArrowUp />
            </button>
          )}
        </div>
      </form>
      <p className="mt-2 hidden px-2 text-xs text-muted sm:block">
        <kbd className="font-sans text-soft">Enter</kbd> to ask,{" "}
        <kbd className="font-sans text-soft">Shift + Enter</kbd> for a new line
      </p>
    </div>
  );
}
