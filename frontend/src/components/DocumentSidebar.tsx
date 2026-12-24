"use client";

import React, { useState, useRef, useEffect } from "react";
import { FileText, Files, Plus, RefreshCw, Trash2, X } from "lucide-react";
import { ApiError, DocumentItem, uploadDocument, deleteDocument } from "@/lib/api";
import { useAuth } from "@/context/AuthContext";
import Logo from "@/components/Logo";

const SELECTED_ROW = "bg-card text-ink shadow-[0_1px_2px_rgba(0,0,0,0.05)]";

interface UploadingFile {
  id: string;
  name: string;
  size: number;
  progress: number;
  status: "uploading" | "processing" | "ready" | "error";
  errorMessage?: string;
}

interface DocumentSidebarProps {
  documents: DocumentItem[];
  maxUploadMb: number;
  selectedDocId: string | null;
  onSelectDoc: (id: string | null) => void;
  onDocumentsChange: () => Promise<void> | void;
  onCloseMobile?: () => void;
}

export default function DocumentSidebar({
  documents,
  maxUploadMb,
  selectedDocId,
  onSelectDoc,
  onDocumentsChange,
  onCloseMobile,
}: DocumentSidebarProps) {
  const { token, expireSession } = useAuth();
  const [isDragging, setIsDragging] = useState(false);
  const [uploadQueue, setUploadQueue] = useState<UploadingFile[]>([]);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Poll for document status changes if any are "processing"
  useEffect(() => {
    const hasProcessing = documents.some((d) => d.status === "processing");
    if (!hasProcessing) return;

    const interval = setInterval(() => {
      onDocumentsChange();
    }, 2500);

    return () => clearInterval(interval);
  }, [documents, onDocumentsChange]);

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFiles(Array.from(e.dataTransfer.files));
    }
  };

  const handleFileInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      handleFiles(Array.from(e.target.files));
      e.target.value = "";
    }
  };

  const handleFiles = async (files: File[]) => {
    setErrorBanner(null);
    for (const file of files) {
      const ext = file.name.split(".").pop()?.toLowerCase();
      if (!["pdf", "docx", "txt"].includes(ext || "")) {
        setErrorBanner(`"${file.name}" is not supported. Please upload PDF, DOCX, or TXT.`);
        continue;
      }

      if (file.size > maxUploadMb * 1024 * 1024) {
        setErrorBanner(`"${file.name}" is larger than ${maxUploadMb} MB.`);
        continue;
      }

      const tempId = crypto.randomUUID?.() ?? `${Date.now()}-${Math.random()}`;
      const newUpload: UploadingFile = {
        id: tempId,
        name: file.name,
        size: file.size,
        progress: 0,
        status: "uploading",
      };

      setUploadQueue((prev) => [newUpload, ...prev]);

      try {
        await uploadDocument(file, token, (progress) => {
          setUploadQueue((prev) =>
            prev.map((item) =>
              item.id === tempId ? { ...item, progress } : item
            )
          );
        });

        // Set to processing in uploadQueue
        setUploadQueue((prev) =>
          prev.map((item) =>
            item.id === tempId
              ? { ...item, progress: 100, status: "processing" }
              : item
          )
        );

        // Refresh documents list
        onDocumentsChange();

        // Clear finished upload after brief delay
        setTimeout(() => {
          setUploadQueue((prev) => prev.filter((item) => item.id !== tempId));
        }, 3000);
      } catch (err: unknown) {
        if (err instanceof ApiError && err.status === 401) {
          expireSession();
          return;
        }
        const message = err instanceof Error ? err.message : "Upload failed";
        setUploadQueue((prev) =>
          prev.map((item) =>
            item.id === tempId
              ? { ...item, status: "error", errorMessage: message }
              : item
          )
        );
      }
    }
  };

  const handleDelete = async (
    e: React.MouseEvent,
    docId: string,
    filename: string
  ) => {
    e.stopPropagation();
    if (!window.confirm(`Delete "${filename}"? This cannot be undone.`)) return;
    try {
      await deleteDocument(docId, token);
      if (selectedDocId === docId) {
        onSelectDoc(null);
      }
      onDocumentsChange();
    } catch (err: unknown) {
      if (err instanceof ApiError && err.status === 401) {
        expireSession();
        return;
      }
      setErrorBanner(err instanceof Error ? err.message : "Failed to delete document");
    }
  };

  const handleManualRefresh = async () => {
    setIsRefreshing(true);
    await onDocumentsChange();
    setTimeout(() => setIsRefreshing(false), 500);
  };

  const formatFileSize = (bytes: number) => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  return (
    <aside
      aria-label="Papers"
      className="flex h-full w-full flex-col border-r border-line bg-raised"
    >
      <div className="flex h-14 shrink-0 items-center justify-between pl-4 pr-2">
        <Logo />
        {onCloseMobile && (
          <button
            onClick={onCloseMobile}
            aria-label="Close papers"
            className="flex size-9 items-center justify-center rounded-lg text-muted transition-colors hover:bg-line hover:text-ink"
          >
            <X />
          </button>
        )}
      </div>

      <div className="px-4 pb-4 pt-2">
        <input
          ref={fileInputRef}
          type="file"
          multiple
          accept=".pdf,.docx,.txt"
          onChange={handleFileInputChange}
          className="hidden"
        />
        <button
          type="button"
          onClick={() => fileInputRef.current?.click()}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          className={`flex w-full items-center gap-3 rounded-lg border border-dashed p-3 text-left transition-colors ${
            isDragging
              ? "border-ink bg-card"
              : "border-line-strong hover:border-ink hover:bg-card"
          }`}
        >
          <Plus />
          <span>
            <span className="block text-sm font-medium">
              {isDragging ? "Drop to add" : "Add papers"}
            </span>
            <span className="block text-xs text-muted">
              PDF, DOCX or TXT, up to {maxUploadMb} MB
            </span>
          </span>
        </button>

        {errorBanner && (
          <div
            role="alert"
            className="mt-2 flex items-start justify-between gap-2 rounded-lg bg-bad-soft p-3 text-[13px] leading-5 text-bad"
          >
            <span className="min-w-0 break-words">{errorBanner}</span>
            <button
              onClick={() => setErrorBanner(null)}
              aria-label="Dismiss"
              className="mt-0.5"
            >
              <X />
            </button>
          </div>
        )}

        {uploadQueue.length > 0 && (
          <ul className="mt-4 space-y-3" aria-label="Uploads">
            {uploadQueue.map((item) => (
              <li key={item.id} className="text-[13px] leading-5">
                <div className="flex items-center justify-between gap-2">
                  <span
                    className="min-w-0 truncate"
                    title={`${item.name}, ${formatFileSize(item.size)}`}
                  >
                    {item.name}
                  </span>
                  <span className="shrink-0 text-xs tabular-nums text-muted">
                    {item.status === "uploading" && `${item.progress}%`}
                    {item.status === "processing" && "Indexing"}
                    {item.status === "ready" && "Done"}
                    {item.status === "error" && (
                      <button
                        onClick={() =>
                          setUploadQueue((prev) => prev.filter((q) => q.id !== item.id))
                        }
                        className="underline underline-offset-4 hover:text-ink"
                      >
                        Dismiss
                      </button>
                    )}
                  </span>
                </div>
                {item.status === "error" ? (
                  <p className="mt-1 break-words text-xs text-bad">{item.errorMessage}</p>
                ) : (
                  <div className="mt-1 h-0.5 overflow-hidden bg-line">
                    <div
                      className="h-full origin-left bg-ink transition-transform"
                      style={{ transform: `scaleX(${item.progress / 100})` }}
                    />
                  </div>
                )}
              </li>
            ))}
          </ul>
        )}
      </div>

      <div className="flex h-8 shrink-0 items-center justify-between pl-4 pr-2">
        <h2 className="text-[13px] text-muted">
          Papers <span className="tabular-nums">{documents.length || ""}</span>
        </h2>
        <button
          onClick={handleManualRefresh}
          title="Refresh the list"
          aria-label="Refresh the list"
          className="flex size-8 items-center justify-center rounded-lg text-muted transition-colors hover:bg-line hover:text-ink"
        >
          <RefreshCw className={isRefreshing ? "animate-spin" : ""} />
        </button>
      </div>

      <div className="flex-1 space-y-0.5 overflow-y-auto px-2 pb-4 pt-1">
        <button
          onClick={() => onSelectDoc(null)}
          aria-pressed={selectedDocId === null}
          className={`flex h-9 w-full items-center gap-2 rounded-lg px-2 text-left text-sm transition-colors ${
            selectedDocId === null ? SELECTED_ROW : "text-soft hover:bg-line"
          }`}
        >
          <Files className="text-muted" />
          All papers
        </button>

        {documents.length === 0 ? (
          <p className="px-2 pt-4 text-[13px] leading-5 text-muted">
            Papers you add appear here
          </p>
        ) : (
          documents.map((doc) => {
            const isReady = doc.status === "ready";
            const isSelected = selectedDocId === doc.document_id;
            return (
              <div
                key={doc.document_id}
                className={`group relative rounded-lg transition-colors ${
                  isSelected ? SELECTED_ROW : isReady ? "text-soft hover:bg-line" : "text-muted"
                }`}
              >
                <button
                  type="button"
                  disabled={!isReady}
                  aria-pressed={isSelected}
                  onClick={() => onSelectDoc(doc.document_id)}
                  title={
                    isReady
                      ? `${doc.filename}, ${doc.chunk_count} ${
                          doc.chunk_count === 1 ? "passage" : "passages"
                        }`
                      : doc.filename
                  }
                  className="flex min-h-9 w-full items-start gap-2 rounded-lg py-2 pl-2 pr-10 text-left text-sm disabled:cursor-default"
                >
                  <FileText className="mt-0.5 text-muted" />
                  <span className="min-w-0 flex-1">
                    <span className="block truncate">{doc.filename}</span>
                    {doc.status === "processing" && (
                      <span className="block text-xs text-muted">Indexing</span>
                    )}
                    {doc.status === "failed" && (
                      <span className="block break-words text-xs text-bad">
                        {doc.error_message || "Could not be indexed"}
                      </span>
                    )}
                    {isReady && (
                      <span className="block text-xs tabular-nums text-muted">
                        {doc.chunk_count} {doc.chunk_count === 1 ? "passage" : "passages"}
                      </span>
                    )}
                  </span>
                </button>
                <button
                  onClick={(e) => handleDelete(e, doc.document_id, doc.filename)}
                  title="Delete paper"
                  aria-label={`Delete ${doc.filename}`}
                  className="absolute right-1 top-1 flex size-7 items-center justify-center rounded-md text-muted transition-[color,opacity] hover:text-bad focus-visible:opacity-100 group-hover:opacity-100 md:opacity-0"
                >
                  <Trash2 />
                </button>
              </div>
            );
          })
        )}
      </div>
    </aside>
  );
}
