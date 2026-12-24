/**
 * API client module for interacting with the CiteRAG FastAPI backend.
 * Handles authentication, document upload with progress tracking, document management,
 * and Server-Sent Events (SSE) streaming for grounded RAG chat.
 */

export interface User {
  id: string;
  email: string;
  full_name?: string | null;
  is_active: boolean;
  created_at: string;
}

export interface AuthResponse {
  access_token: string;
  token_type: string;
  user: User;
}

export interface Citation {
  source_id: number;
  filename: string;
  page: number;
  snippet: string;
  score: number;
}

export interface DocumentItem {
  document_id: string;
  filename: string;
  status: "processing" | "ready" | "failed";
  chunk_count: number;
  error_message?: string | null;
  user_id: string;
  created_at: string;
}

export interface DocumentUploadResponse {
  document_id: string;
  filename: string;
  status: "processing" | "ready" | "failed";
  chunk_count?: number;
  message?: string;
}

export interface RetrievalMetrics {
  mode?: string;
  retrieval_mode?: string;
  vector_ms?: number;
  bm25_ms?: number;
  rrf_ms?: number;
  rerank_ms?: number;
  total_ms?: number;
  vector_latency_ms?: number;
  bm25_latency_ms?: number | null;
  rrf_latency_ms?: number | null;
  rerank_latency_ms?: number | null;
  total_retrieval_ms?: number;
  vector_candidates?: number | null;
  bm25_candidates?: number | null;
  fused_candidates?: number | null;
  final_returned?: number | null;
}

export interface ChatRequest {
  query: string;
  k?: number;
  document_id?: string | null;
  user_id?: string | null;
  retrieval_mode?: "vector_only" | "hybrid" | "hybrid_rerank";
}

export interface ChatHistoryEntry {
  id: string;
  query: string;
  answer: string;
  citations: Citation[];
  context_found: boolean;
  created_at: string;
}

export interface ChatStreamCallbacks {
  onToken: (token: string) => void;
  onCitations: (
    citations: Citation[],
    contextFound: boolean,
    retrievalMetrics?: RetrievalMetrics | null
  ) => void;
  onDone: (query: string, fullAnswer: string) => void;
  onError: (error: string, status?: number) => void;
}

const API_PREFIX = "/api/v1";

/** Accept the backend URL with or without a trailing slash or the API prefix. */
function resolveApiBaseUrl(configured: string | undefined): string {
  const url = (configured || "http://localhost:8000").trim().replace(/\/+$/, "");
  return url.endsWith(API_PREFIX) ? url : `${url}${API_PREFIX}`;
}

export const API_BASE_URL = resolveApiBaseUrl(process.env.NEXT_PUBLIC_API_URL);

/** A failed API call. `status` is 0 when the backend could not be reached. */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number
  ) {
    super(message);
    this.name = "ApiError";
  }
}

const UNREACHABLE_MESSAGE = `Cannot reach the backend at ${API_BASE_URL}. Make sure it is running.`;

/** FastAPI sends `detail` as a string, or as a list for validation errors. */
function readErrorDetail(body: string, fallback: string): string {
  try {
    const { detail } = JSON.parse(body);
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      const messages = detail
        .map((item) => String(item?.msg ?? "").replace(/^Value error, /, ""))
        .filter(Boolean);
      if (messages.length > 0) return messages.join(" ");
    }
  } catch {
    // Not JSON, for example a proxy error page
  }
  return fallback;
}

/** Call the backend, turning every failure into an ApiError. */
async function request(
  path: string,
  init: RequestInit = {},
  token?: string | null
): Promise<Response> {
  const headers = new Headers(init.headers);
  if (!headers.has("Accept")) headers.set("Accept", "application/json");
  if (init.body) headers.set("Content-Type", "application/json");
  if (token) headers.set("Authorization", `Bearer ${token}`);

  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, { ...init, headers });
  } catch (err) {
    if (init.signal?.aborted) throw err;
    throw new ApiError(UNREACHABLE_MESSAGE, 0);
  }
  if (!response.ok) {
    const body = await response.text().catch(() => "");
    throw new ApiError(
      readErrorDetail(body, `Request failed with status ${response.status}.`),
      response.status
    );
  }
  return response;
}

export interface HealthStatus {
  status: string;
  llm_provider?: string;
  llm_ready?: boolean;
  max_upload_mb?: number;
}

/** Fetch backend health, including whether an LLM is configured. */
export async function getHealth(): Promise<HealthStatus> {
  return (await request("/health")).json();
}

/**
 * Register a new user account with email and password.
 */
export async function registerUser(
  email: string,
  password: string,
  fullName?: string
): Promise<AuthResponse> {
  const response = await request("/auth/signup", {
    method: "POST",
    body: JSON.stringify({ email, password, full_name: fullName }),
  });
  return response.json();
}

/**
 * Authenticate with email and password to receive a JWT access token.
 */
export async function loginUser(
  email: string,
  password: string
): Promise<AuthResponse> {
  const response = await request("/auth/login", {
    method: "POST",
    body: JSON.stringify({ email, password }),
  });
  return response.json();
}

/**
 * Fetch profile for current authenticated user.
 */
export async function getCurrentUser(token: string): Promise<User> {
  return (await request("/auth/me", {}, token)).json();
}

/**
 * Upload a document with real-time upload progress tracking and JWT authorization.
 */
export function uploadDocument(
  file: File,
  token?: string | null,
  onProgress?: (percentage: number) => void
): Promise<DocumentUploadResponse> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const url = `${API_BASE_URL}/documents/upload`;

    xhr.open("POST", url, true);

    if (token) {
      xhr.setRequestHeader("Authorization", `Bearer ${token}`);
    }

    if (xhr.upload && onProgress) {
      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable) {
          const percent = Math.round((event.loaded / event.total) * 100);
          onProgress(percent);
        }
      };
    }

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          const response: DocumentUploadResponse = JSON.parse(xhr.responseText);
          resolve(response);
        } catch {
          reject(new Error("Failed to parse upload response JSON."));
        }
      } else {
        const fallback = `Upload failed with status ${xhr.status}.`;
        reject(new ApiError(readErrorDetail(xhr.responseText, fallback), xhr.status));
      }
    };

    xhr.onerror = () => {
      reject(new ApiError(UNREACHABLE_MESSAGE, 0));
    };

    const formData = new FormData();
    formData.append("file", file);
    xhr.send(formData);
  });
}

/**
 * Fetch the list of tracked documents belonging to the authenticated user.
 */
export async function listDocuments(token?: string | null): Promise<DocumentItem[]> {
  const data = await (await request("/documents", {}, token)).json();
  return data.documents || [];
}

/**
 * Delete a document and its indexed vector chunks.
 */
export async function deleteDocument(
  documentId: string,
  token?: string | null
): Promise<void> {
  await request(
    `/documents/${encodeURIComponent(documentId)}`,
    { method: "DELETE" },
    token
  );
}

/**
 * Fetch chat conversation history for the authenticated user.
 */
export async function getChatHistory(
  token?: string | null,
  limit: number = 20,
  offset: number = 0
): Promise<ChatHistoryEntry[]> {
  const path = `/chat/history?limit=${limit}&offset=${offset}`;
  return (await request(path, {}, token)).json();
}

/**
 * Stream a chat response using Server-Sent Events (SSE) with user isolation.
 */
export async function streamChat(
  chatRequest: ChatRequest,
  callbacks: ChatStreamCallbacks,
  token?: string | null,
  signal?: AbortSignal
): Promise<void> {
  let response: Response;
  try {
    response = await request(
      "/chat",
      {
        method: "POST",
        headers: { Accept: "text/event-stream" },
        body: JSON.stringify(chatRequest),
        signal,
      },
      token
    );
  } catch (err: unknown) {
    if (signal?.aborted) return;
    const failure = err as ApiError;
    callbacks.onError(failure.message, failure.status);
    return;
  }

  if (!response.body) {
    callbacks.onError("No response stream received from backend.");
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let currentEvent = "";
  let finished = false;

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed) {
          currentEvent = "";
          continue;
        }

        if (trimmed.startsWith("event:")) {
          currentEvent = trimmed.slice(6).trim();
        } else if (trimmed.startsWith("data:")) {
          const dataStr = trimmed.slice(5).trim();
          try {
            const data = JSON.parse(dataStr);

            if (currentEvent === "token") {
              if (data.token) {
                callbacks.onToken(data.token);
              }
            } else if (currentEvent === "citations") {
              callbacks.onCitations(
                data.citations || [],
                data.context_found ?? true,
                data.retrieval_metrics || null
              );
            } else if (currentEvent === "done") {
              finished = true;
              callbacks.onDone(data.query || chatRequest.query, data.answer || "");
            } else if (currentEvent === "error") {
              finished = true;
              callbacks.onError(data.detail || "Server error occurred during streaming.");
            }
          } catch {
            // Non-JSON or partial data line
          }
        }
      }
    }
    if (!finished && !signal?.aborted) {
      callbacks.onError("The connection closed before the answer was complete.");
    }
  } catch {
    if (signal?.aborted || finished) {
      return;
    }
    callbacks.onError("The connection was lost before the answer was complete.");
  }
}
