/** 后端 REST API 的 TypeScript 封装。 */

export interface HealthInfo {
  status: string;
  app: string;
  llm: string;
  embedding: string;
  tts: string;
  rtc: boolean;
  documents: number;
}

export interface DocumentInfo {
  id: number;
  filename: string;
  title: string;
  content_type: string;
  size_bytes: number;
  status: 'processing' | 'ready' | 'failed' | string;
  error: string | null;
  chunk_count: number;
  embedder_name: string;
  created_at: string;
  updated_at: string;
}

export interface ChunkInfo {
  id: number;
  chunk_index: number;
  content: string;
  char_count: number;
}

export interface DocumentDetail extends DocumentInfo {
  chunks: ChunkInfo[];
}

export interface SourceOut {
  index: number;
  chunk_id: number;
  document_id: number;
  document_title: string;
  chunk_index: number;
  score: number;
  content: string;
}

export interface AskResponse {
  log_id: number;
  answer: string;
  sources: SourceOut[];
  latency_ms: number;
  model: string;
}

export interface QALog {
  id: number;
  session_id: string | null;
  question: string;
  answer: string;
  model: string;
  sources: SourceOut[];
  retrieved_count: number;
  latency_ms: number;
  error: string | null;
  created_at: string;
}

export interface QALogList {
  items: QALog[];
  total: number;
  page: number;
  page_size: number;
}

export interface SearchHit {
  chunk_id: number;
  document_id: number;
  document_title: string;
  chunk_index: number;
  score: number;
  content: string;
}

export interface SearchResponse {
  query: string;
  hits: SearchHit[];
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, init);
  if (!resp.ok) {
    let message = `请求失败（${resp.status}）`;
    try {
      const data = (await resp.json()) as { detail?: unknown };
      if (typeof data.detail === 'string') message = data.detail;
      else if (data.detail) message = JSON.stringify(data.detail);
    } catch {
      /* 响应体不是 JSON 时保留默认信息 */
    }
    throw new Error(message);
  }
  if (resp.status === 204) return undefined as T;
  return (await resp.json()) as T;
}

function postJson(body: unknown): RequestInit {
  return {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  };
}

export const api = {
  health: () => request<HealthInfo>('/api/health'),

  listDocuments: () => request<DocumentInfo[]>('/api/kb/documents'),
  getDocument: (id: number) => request<DocumentDetail>(`/api/kb/documents/${id}`),
  uploadDocument: (file: File) => {
    const form = new FormData();
    form.append('file', file);
    return request<DocumentDetail>('/api/kb/documents', { method: 'POST', body: form });
  },
  deleteDocument: (id: number) => request<void>(`/api/kb/documents/${id}`, { method: 'DELETE' }),
  reindexDocument: (id: number) =>
    request<DocumentDetail>(`/api/kb/documents/${id}/reindex`, { method: 'POST' }),
  search: (query: string, topK?: number) =>
    request<SearchResponse>('/api/kb/search', postJson({ query, top_k: topK ?? null })),

  ask: (question: string, sessionId?: string, topK?: number) =>
    request<AskResponse>(
      '/api/chat/ask',
      postJson({ question, session_id: sessionId ?? null, top_k: topK ?? null }),
    ),

  listLogs: (page = 1, pageSize = 10, q = '') => {
    const params = new URLSearchParams({ page: String(page), page_size: String(pageSize) });
    if (q.trim()) params.set('q', q.trim());
    return request<QALogList>(`/api/logs?${params.toString()}`);
  },
  getLog: (id: number) => request<QALog>(`/api/logs/${id}`),
  deleteLog: (id: number) => request<void>(`/api/logs/${id}`, { method: 'DELETE' }),
};
