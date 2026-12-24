"use client";

import React, { useState, useEffect, useRef, useCallback } from "react";
import { ArrowRight, Menu, Trash2 } from "lucide-react";
import DocumentSidebar from "@/components/DocumentSidebar";
import ChatMessage, { Message } from "@/components/ChatMessage";
import ChatInput from "@/components/ChatInput";
import CitationDrawer from "@/components/CitationDrawer";
import AuthView from "@/components/AuthView";
import UserMenu from "@/components/UserMenu";
import { useAuth } from "@/context/AuthContext";
import {
  API_BASE_URL,
  ApiError,
  DocumentItem,
  Citation,
  HealthStatus,
  getHealth,
  listDocuments,
  streamChat,
} from "@/lib/api";

const STARTER_PROMPTS = [
  "What are the main contributions and findings?",
  "Which methods and experiments were used?",
  "What limitations do the authors mention?",
  "What are the key numerical results?",
];

const RETRIEVAL_MODES = [
  {
    value: "hybrid_rerank",
    label: "Hybrid + rerank",
    hint: "Keyword and meaning search, then the best matches are ranked again",
  },
  { value: "hybrid", label: "Hybrid", hint: "Keyword and meaning search combined" },
  { value: "vector_only", label: "Vector only", hint: "Search by meaning only" },
] as const;

type RetrievalMode = (typeof RETRIEVAL_MODES)[number]["value"];

let messageCounter = 0;
function createMessageId(prefix: string): string {
  messageCounter += 1;
  return `${prefix}-${Date.now()}-${messageCounter}`;
}

function getCurrentTimestamp(): string {
  return new Date().toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
  });
}

const OFFLINE_RETRY_MS = 5000;

export default function Home() {
  const { user, isAuthenticated, isLoading, connectionError, retryConnection, logout } =
    useAuth();

  if (isLoading) {
    return (
      <div className="flex h-dvh items-center justify-center">
        <div className="flex flex-col items-center gap-3" role="status">
          <p className="text-sm text-muted">Checking your session</p>
        </div>
      </div>
    );
  }

  if (isAuthenticated) {
    // The key gives each account a fresh workspace with no leftover state
    return <Workspace key={user?.id} />;
  }

  if (connectionError) {
    return (
      <div className="flex h-dvh items-center justify-center p-4">
        <div className="max-w-md space-y-4" role="alert">
          <h1 className="font-serif text-[32px] leading-9">Waiting for the server</h1>
          <p className="text-[15px] leading-6 text-soft break-words">
            {connectionError} You are still signed in, and this page reconnects on its own.
          </p>
          <div className="flex gap-3">
            <button
              onClick={retryConnection}
              className="h-11 rounded-lg bg-ink px-4 text-sm font-medium text-page transition-colors hover:bg-soft"
            >
              Retry now
            </button>
            <button
              onClick={logout}
              className="h-11 rounded-lg px-4 text-sm text-soft transition-colors hover:bg-raised"
            >
              Sign out
            </button>
          </div>
        </div>
      </div>
    );
  }

  return <AuthView />;
}

function Workspace() {
  const { token, expireSession } = useAuth();
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>("hybrid_rerank");
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [backendConnected, setBackendConnected] = useState<boolean | null>(null);
  const [isLoadingDocs, setIsLoadingDocs] = useState(true);
  const [health, setHealth] = useState<HealthStatus | null>(null);

  const abortControllerRef = useRef<AbortController | null>(null);
  const chatBottomRef = useRef<HTMLDivElement>(null);

  // Stop a running answer when the user signs out
  useEffect(() => () => abortControllerRef.current?.abort(), []);

  // Auto-scroll chat to bottom
  const scrollToBottom = useCallback(() => {
    chatBottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, []);

  // Fetch the document list, which also shows whether the backend is up
  const refreshDocuments = useCallback(async () => {
    try {
      setDocuments(await listDocuments(token));
      setBackendConnected(true);
    } catch (err) {
      const status = err instanceof ApiError ? err.status : 0;
      if (status === 401) {
        expireSession();
        return;
      }
      setBackendConnected(false);
    } finally {
      setIsLoadingDocs(false);
    }
  }, [token, expireSession]);

  // Load on start, then keep retrying while the backend is offline
  useEffect(() => {
    if (backendConnected === true) return;
    const timer = setTimeout(
      refreshDocuments,
      backendConnected === null ? 0 : OFFLINE_RETRY_MS
    );
    const interval = setInterval(refreshDocuments, OFFLINE_RETRY_MS);
    return () => {
      clearTimeout(timer);
      clearInterval(interval);
    };
  }, [backendConnected, refreshDocuments]);

  // Read the LLM setup whenever the backend comes up
  useEffect(() => {
    if (!backendConnected) return;
    getHealth().then(setHealth, () => setHealth(null));
  }, [backendConnected]);

  // Scroll on message updates
  useEffect(() => {
    scrollToBottom();
  }, [messages, scrollToBottom]);

  // Selected document helper
  const selectedDoc = documents.find((d) => d.document_id === selectedDocId);

  // Handle sending a question
  const handleSendMessage = async (queryText: string) => {
    if (isStreaming || backendConnected === false) return;

    const userMessageId = createMessageId("user");
    const assistantMessageId = createMessageId("assistant");
    const timestamp = getCurrentTimestamp();

    const userMessage: Message = {
      id: userMessageId,
      role: "user",
      content: queryText,
      createdAt: timestamp,
    };

    const assistantPlaceholder: Message = {
      id: assistantMessageId,
      role: "assistant",
      content: "",
      citations: [],
      contextFound: true,
      isStreaming: true,
      createdAt: timestamp,
    };

    setMessages((prev) => [...prev, userMessage, assistantPlaceholder]);
    setIsStreaming(true);

    const controller = new AbortController();
    abortControllerRef.current = controller;

    let accumulated = "";

    await streamChat(
      {
        query: queryText,
        document_id: selectedDocId,
        k: 4,
        retrieval_mode: retrievalMode,
      },
      {
        onToken: (tok) => {
          accumulated += tok;
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantMessageId
                ? { ...m, content: accumulated }
                : m
            )
          );
        },
        onCitations: (citations, contextFound, retrievalMetrics) => {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantMessageId
                ? { ...m, citations, contextFound, retrievalMetrics }
                : m
            )
          );
        },
        onDone: (_query, fullAnswer) => {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantMessageId
                ? { ...m, content: fullAnswer || accumulated, isStreaming: false }
                : m
            )
          );
          setIsStreaming(false);
          abortControllerRef.current = null;
        },
        onError: (errorMessage, status) => {
          if (status === 401) {
            expireSession();
            return;
          }
          if (status === 0) setBackendConnected(false);
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantMessageId
                ? {
                    ...m,
                    isStreaming: false,
                    error: errorMessage,
                    content: m.content,
                  }
                : m
            )
          );
          setIsStreaming(false);
          abortControllerRef.current = null;
        },
      },
      token,
      controller.signal
    );
  };

  const handleStopStreaming = () => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
    setIsStreaming(false);
    setMessages((prev) =>
      prev.map((m) => (m.isStreaming ? { ...m, isStreaming: false } : m))
    );
  };

  const closeCitation = useCallback(() => setActiveCitation(null), []);

  const handleClearChat = () => {
    handleStopStreaming();
    setMessages([]);
  };

  return (
    <div className="flex h-dvh w-full overflow-hidden">
      {mobileSidebarOpen && (
        <div className="fixed inset-0 z-40 flex md:hidden">
          <div
            className="absolute inset-0 animate-fade bg-ink/20"
            onClick={() => setMobileSidebarOpen(false)}
          />
          <div className="relative h-full w-72 max-w-[85vw]">
            <DocumentSidebar
              documents={documents}
              maxUploadMb={health?.max_upload_mb ?? 50}
              selectedDocId={selectedDocId}
              onSelectDoc={(id) => {
                setSelectedDocId(id);
                setMobileSidebarOpen(false);
              }}
              onDocumentsChange={refreshDocuments}
              onCloseMobile={() => setMobileSidebarOpen(false)}
            />
          </div>
        </div>
      )}

      <div className="hidden h-full w-72 shrink-0 md:block">
        <DocumentSidebar
          documents={documents}
          maxUploadMb={health?.max_upload_mb ?? 50}
          selectedDocId={selectedDocId}
          onSelectDoc={setSelectedDocId}
          onDocumentsChange={refreshDocuments}
        />
      </div>

      <div className="flex h-full min-w-0 flex-1 flex-col">
        <header className="flex h-14 shrink-0 items-center justify-between gap-4 px-4 md:px-6">
          <div className="flex min-w-0 items-center gap-2">
            <button
              onClick={() => setMobileSidebarOpen(true)}
              className="-ml-2 flex size-9 shrink-0 items-center justify-center rounded-lg text-soft transition-colors hover:bg-raised md:hidden"
              aria-label="Open papers"
            >
              <Menu />
            </button>
            <label className="flex min-w-0 items-center gap-2 text-[13px] text-muted">
              <span className="hidden sm:inline">Search method</span>
              <select
                value={retrievalMode}
                onChange={(e) => setRetrievalMode(e.target.value as RetrievalMode)}
                aria-label="Search method"
                title={RETRIEVAL_MODES.find((m) => m.value === retrievalMode)?.hint}
                className="h-9 min-w-0 rounded-lg border border-line bg-card px-2 text-ink transition-colors hover:bg-raised"
              >
                {RETRIEVAL_MODES.map((mode) => (
                  <option key={mode.value} value={mode.value}>
                    {mode.label}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <div className="flex shrink-0 items-center gap-2">
            {backendConnected !== true && (
              <span role="status" className="text-[13px] text-muted">
                {backendConnected === false ? "Offline" : "Connecting"}
              </span>
            )}
            {messages.length > 0 && (
              <button
                onClick={handleClearChat}
                aria-label="Clear chat"
                className="flex h-9 items-center gap-2 rounded-lg px-2 text-[13px] text-soft transition-colors hover:bg-raised hover:text-ink"
              >
                <Trash2 />
                <span className="hidden sm:inline">Clear chat</span>
              </button>
            )}
            <UserMenu />
          </div>
        </header>

        {backendConnected === false && (
          <div
            role="alert"
            className="flex items-center justify-between gap-4 bg-bad-soft px-4 py-2 text-[13px] leading-5 text-bad md:px-6"
          >
            <span className="min-w-0 break-words">
              Can&apos;t reach the server at {API_BASE_URL}. Retrying automatically.
            </span>
            <button
              onClick={refreshDocuments}
              className="shrink-0 font-medium underline underline-offset-4"
            >
              Retry now
            </button>
          </div>
        )}

        {backendConnected && health?.llm_ready === false && (
          <p className="bg-bad-soft px-4 py-2 text-[13px] leading-5 text-bad md:px-6">
            The API key for {health.llm_provider} is missing, so questions will fail. Set
            it in <code>backend/.env</code> and restart the backend.
          </p>
        )}
        {backendConnected && health?.llm_provider === "mock" && (
          <p className="bg-raised px-4 py-2 text-[13px] leading-5 text-soft md:px-6">
            Demo mode: no LLM is connected, so you get matching passages instead of
            written answers. Set <code>LLM_PROVIDER</code> and its API key in{" "}
            <code>backend/.env</code>, then restart the backend.
          </p>
        )}

        <div className="flex-1 overflow-y-auto">
          {messages.length === 0 ? (
            <div className="mx-auto flex min-h-full w-full max-w-3xl animate-rise flex-col justify-end px-4 pb-8 pt-8 md:px-6">
              <h1 className="max-w-xl font-serif text-[32px] leading-9 tracking-[-0.01em] sm:text-[40px] sm:leading-[44px]">
                Ask your papers, then read the passage behind the answer
              </h1>
              <p className="mt-4 max-w-lg text-[15px] leading-6 text-soft">
                {documents.length === 0 && !isLoadingDocs
                  ? "Add a PDF, DOCX or TXT file to start. Answers mark their sources with a "
                  : "Answers mark their sources with a "}
                <span className="highlight">highlighted number</span>. Select one to see the
                passage and its page.
              </p>

              <h2 className="mb-2 mt-12 text-[13px] text-muted">Questions to start with</h2>
              <ul className="border-t border-line">
                {STARTER_PROMPTS.map((prompt) => (
                  <li key={prompt} className="border-b border-line">
                    <button
                      onClick={() => handleSendMessage(prompt)}
                      disabled={backendConnected === false}
                      className="group flex min-h-12 w-full items-center justify-between gap-4 py-2 text-left text-[15px] leading-6 transition-colors hover:bg-raised disabled:cursor-not-allowed disabled:text-muted"
                    >
                      {prompt}
                      <ArrowRight className="mr-2 text-muted transition-colors group-hover:text-ink" />
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          ) : (
            <div>
              {messages.map((msg) => (
                <ChatMessage
                  key={msg.id}
                  message={msg}
                  onSelectCitation={setActiveCitation}
                />
              ))}
              <div ref={chatBottomRef} className="h-4" />
            </div>
          )}
        </div>

        <ChatInput
          onSendMessage={handleSendMessage}
          isStreaming={isStreaming}
          onStopStreaming={handleStopStreaming}
          disabled={backendConnected === false}
          activeDocName={selectedDoc?.filename}
        />
      </div>

      <CitationDrawer citation={activeCitation} onClose={closeCitation} />
    </div>
  );
}
