import type {
  AnalyticsResponse,
  ChatTimings,
  CompareResponse,
  ConversationDetail,
  ConversationSummary,
  HealthResponse,
  ProductResult,
  SearchResponse,
} from '../types/api'

export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/+$/, '')

export class ApiError extends Error {
  status: number
  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

async function extractError(res: Response): Promise<string> {
  try {
    const data = (await res.json()) as { detail?: unknown }
    if (typeof data.detail === 'string') return data.detail
    if (Array.isArray(data.detail) && data.detail[0]?.msg) {
      return String(data.detail[0].msg)
    }
  } catch {
    // Fallback to HTTP status text
  }
  return `Request failed (${res.status})`
}

async function apiFetch<T>(path: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers)
  if (!headers.has('Content-Type') && options.body) {
    headers.set('Content-Type', 'application/json')
  }

  const res = await fetch(`${API_BASE_URL}${path}`, { ...options, headers })

  if (!res.ok) {
    throw new ApiError(await extractError(res), res.status)
  }

  if (res.status === 204) {
    return undefined as T
  }
  return (await res.json()) as T
}

// ---------- Health & Analytics ----------

export function fetchHealth(): Promise<HealthResponse> {
  return apiFetch<HealthResponse>('/api/v1/health')
}

export function fetchAnalytics(report?: string): Promise<AnalyticsResponse> {
  const qs = report ? `?report=${encodeURIComponent(report)}` : ''
  return apiFetch<AnalyticsResponse>(`/api/v1/analytics${qs}`)
}

// ---------- Conversations ----------

export function listConversations(): Promise<ConversationSummary[]> {
  return apiFetch<ConversationSummary[]>('/api/v1/conversations')
}

export function createConversation(payload?: {
  title?: string
  method?: string
}): Promise<ConversationSummary> {
  return apiFetch<ConversationSummary>('/api/v1/conversations', {
    method: 'POST',
    body: JSON.stringify(payload ?? {}),
  })
}

export function getConversation(conversationId: string): Promise<ConversationDetail> {
  return apiFetch<ConversationDetail>(
    `/api/v1/conversations/${encodeURIComponent(conversationId)}`
  )
}

export function renameConversation(
  conversationId: string,
  title: string
): Promise<ConversationSummary> {
  return apiFetch<ConversationSummary>(
    `/api/v1/conversations/${encodeURIComponent(conversationId)}`,
    {
      method: 'PATCH',
      body: JSON.stringify({ title }),
    }
  )
}

export function deleteConversation(conversationId: string): Promise<void> {
  return apiFetch<void>(`/api/v1/conversations/${encodeURIComponent(conversationId)}`, {
    method: 'DELETE',
  })
}

// ---------- Search & Compare ----------

export function searchProducts(payload: {
  query: string
  method?: string
  top_k?: number
  category?: string
  max_price?: number
}): Promise<SearchResponse> {
  return apiFetch<SearchResponse>('/api/v1/search', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export function compareSearchMethods(payload: {
  query: string
  methods?: string[]
  top_k?: number
}): Promise<CompareResponse> {
  return apiFetch<CompareResponse>('/api/v1/search/compare', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

// ---------- Streaming Chat ----------

export interface StreamSourcesEvent {
  conversation_id: string | null
  method: string
  retrieval_ms: number
  llm_provider: string
  llm_model: string
  scope_reason?: string
  retrieved_products: ProductResult[]
}

export interface StreamDoneEvent {
  query: string
  answer: string
  grounded: boolean
  verification_status?: string
  verification_warnings?: string[]
  cited_indices?: number[]
  scope_reason?: string
  used_fallback: boolean
  fallback_reason: string | null
  method: string
  llm_provider: string
  llm_model: string
  conversation_id: string | null
  timings: ChatTimings
  retrieved_products: ProductResult[]
}

export interface StreamChatHandlers {
  onSources?: (payload: StreamSourcesEvent) => void
  onToken?: (token: string) => void
  onDone?: (payload: StreamDoneEvent) => void
  onError?: (detail: string) => void
}

export async function streamChatAdvisor(
  payload: {
    query: string
    history: Array<{ role: 'user' | 'assistant'; content: string }>
    conversation_id?: string | null
    method?: string
    top_k?: number
  },
  handlers: StreamChatHandlers,
  signal?: AbortSignal
): Promise<void> {
  const res = await fetch(`${API_BASE_URL}/api/v1/chat/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  })

  if (!res.ok) {
    throw new ApiError(await extractError(res), res.status)
  }
  if (!res.body) {
    throw new Error('Streaming response body unavailable.')
  }

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  const processBlock = (block: string) => {
    let eventName = 'message'
    const dataLines: string[] = []
    for (const line of block.split(/\r?\n/)) {
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim()
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trim())
      }
    }
    if (!dataLines.length) return
    const raw = dataLines.join('\n')
    try {
      const parsed = JSON.parse(raw)
      if (eventName === 'sources') handlers.onSources?.(parsed as StreamSourcesEvent)
      else if (eventName === 'token') handlers.onToken?.(String(parsed.token ?? ''))
      else if (eventName === 'done') handlers.onDone?.(parsed as StreamDoneEvent)
      else if (eventName === 'error') handlers.onError?.(String(parsed.detail ?? 'Stream error'))
    } catch {
      // Ignore partial malformed chunks
    }
  }

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const parts = buffer.split(/\r?\n\r?\n/)
    buffer = parts.pop() ?? ''
    for (const part of parts) {
      if (part.trim()) processBlock(part)
    }
  }
  if (buffer.trim()) {
    processBlock(buffer)
  }
}
