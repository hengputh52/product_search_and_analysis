import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import {
  deleteConversation,
  getConversation,
  listConversations,
  renameConversation,
  streamChatAdvisor,
} from '../lib/api'
import type { ChatMessage, ConversationSummary } from '../types/api'
import { ChatContext } from './chatContextDef'
import { useHealth } from './healthContextDef'

function makeLocalId(prefix: string): string {
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
}

export function ChatProvider({ children }: { children: ReactNode }) {
  const { health } = useHealth()

  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [conversations, setConversations] = useState<ConversationSummary[]>([])
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null)
  const [selectedMethod, setSelectedMethod] = useState<string>('hybrid')
  const [methodTouched, setMethodTouched] = useState(false)
  const [isStreaming, setIsStreaming] = useState(false)
  const [isLoadingConversations, setIsLoadingConversations] = useState(false)
  const [isLoadingThread, setIsLoadingThread] = useState(false)
  const [conversationsError, setConversationsError] = useState<string | null>(null)

  const abortRef = useRef<AbortController | null>(null)
  const messagesRef = useRef<ChatMessage[]>(messages)
  messagesRef.current = messages

  useEffect(() => {
    if (!methodTouched && health?.default_method) {
      setSelectedMethod(health.default_method)
    }
  }, [health?.default_method, methodTouched])

  const handleSetMethod = useCallback((method: string) => {
    setMethodTouched(true)
    setSelectedMethod(method)
  }, [])

  const refreshConversations = useCallback(async () => {
    setIsLoadingConversations(true)
    setConversationsError(null)
    try {
      const list = await listConversations()
      setConversations(list)
    } catch (err) {
      setConversationsError(
        err instanceof Error ? err.message : 'Unable to load conversation history.'
      )
    } finally {
      setIsLoadingConversations(false)
    }
  }, [])

  useEffect(() => {
    void refreshConversations()
  }, [refreshConversations])

  const stopStreaming = useCallback(() => {
    if (abortRef.current) {
      abortRef.current.abort()
      abortRef.current = null
    }
    setIsStreaming(false)
    setMessages((prev) =>
      prev.map((m) => (m.isStreaming ? { ...m, isStreaming: false } : m))
    )
  }, [])

  const startNewConversation = useCallback(() => {
    stopStreaming()
    setActiveConversationId(null)
    setMessages([])
  }, [stopStreaming])

  const selectConversation = useCallback(
    async (conversationId: string) => {
      stopStreaming()
      setActiveConversationId(conversationId)
      setIsLoadingThread(true)
      setConversationsError(null)
      try {
        const detail = await getConversation(conversationId)
        setMessages(
          detail.messages.map((m) => ({
            id: m.id,
            role: m.role,
            content: m.content,
            retrieved_products: m.retrieved_products ?? undefined,
            method: m.method ?? detail.method,
            grounded: m.grounded ?? undefined,
            verification_status: m.verification_status ?? undefined,
            verification_warnings: m.verification_warnings ?? undefined,
            scope_reason: m.scope_reason ?? undefined,
            used_fallback: m.used_fallback ?? false,
            latency_ms: m.latency_ms ?? undefined,
            created_at: m.created_at,
          }))
        )
        if (detail.method) {
          setSelectedMethod(detail.method)
        }
      } catch (err) {
        setConversationsError(
          err instanceof Error ? err.message : 'Unable to open conversation.'
        )
      } finally {
        setIsLoadingThread(false)
      }
    },
    [stopStreaming]
  )

  const renameConversationItem = useCallback(async (conversationId: string, title: string) => {
    const updated = await renameConversation(conversationId, title)
    setConversations((prev) => prev.map((c) => (c.id === conversationId ? updated : c)))
  }, [])

  const deleteConversationItem = useCallback(
    async (conversationId: string) => {
      await deleteConversation(conversationId)
      setConversations((prev) => prev.filter((c) => c.id !== conversationId))
      if (activeConversationId === conversationId) {
        setActiveConversationId(null)
        setMessages([])
      }
    },
    [activeConversationId]
  )

  const sendMessage = useCallback(
    async (rawQuery: string) => {
      const query = rawQuery.trim()
      if (!query || isStreaming) return

      const historyPayload = messagesRef.current
        .filter((m) => !m.error && m.content.trim())
        .slice(-6)
        .map((m) => ({ role: m.role, content: m.content }))

      const userMsgId = makeLocalId('user')
      const assistantMsgId = makeLocalId('assistant')
      const now = new Date().toISOString()

      setMessages((prev) => [
        ...prev,
        { id: userMsgId, role: 'user', content: query, created_at: now },
        {
          id: assistantMsgId,
          role: 'assistant',
          content: '',
          method: selectedMethod,
          isStreaming: true,
          created_at: now,
        },
      ])

      const controller = new AbortController()
      abortRef.current = controller
      setIsStreaming(true)

      let resolvedConvId = activeConversationId

      try {
        await streamChatAdvisor(
          {
            query,
            history: historyPayload,
            conversation_id: activeConversationId,
            method: selectedMethod,
            top_k: 5,
          },
          {
            onSources: (evt) => {
              if (evt.conversation_id) {
                resolvedConvId = evt.conversation_id
                setActiveConversationId(evt.conversation_id)
              }
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId
                    ? {
                        ...m,
                        method: evt.method,
                        llm_provider: evt.llm_provider,
                        llm_model: evt.llm_model,
                        retrieved_products: evt.retrieved_products,
                        timings: { retrieval_ms: evt.retrieval_ms },
                      }
                    : m
                )
              )
            },
            onToken: (token) => {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId ? { ...m, content: m.content + token } : m
                )
              )
            },
            onDone: (evt) => {
              if (evt.conversation_id) {
                resolvedConvId = evt.conversation_id
                setActiveConversationId(evt.conversation_id)
              }
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId
                    ? {
                        ...m,
                        content: evt.answer || m.content,
                        grounded: evt.grounded,
                        verification_status: evt.verification_status,
                        verification_warnings: evt.verification_warnings,
                        cited_indices: evt.cited_indices,
                        scope_reason: evt.scope_reason,
                        used_fallback: evt.used_fallback,
                        fallback_reason: evt.fallback_reason,
                        method: evt.method,
                        llm_provider: evt.llm_provider,
                        llm_model: evt.llm_model,
                        timings: evt.timings,
                        latency_ms: evt.timings?.total_ms,
                        retrieved_products: evt.retrieved_products,
                        isStreaming: false,
                      }
                    : m
                )
              )
            },
            onError: (detail) => {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId
                    ? { ...m, isStreaming: false, error: detail }
                    : m
                )
              )
            },
          },
          controller.signal
        )

        if (resolvedConvId) {
          void refreshConversations()
        }
      } catch (err) {
        if ((err as Error).name === 'AbortError') return
        const message =
          err instanceof Error ? err.message : 'Unable to reach the ShopBot IR backend.'
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantMsgId ? { ...m, isStreaming: false, error: message } : m
          )
        )
      } finally {
        if (abortRef.current === controller) {
          abortRef.current = null
        }
        setIsStreaming(false)
        setMessages((prev) =>
          prev.map((m) => (m.id === assistantMsgId ? { ...m, isStreaming: false } : m))
        )
      }
    },
    [activeConversationId, isStreaming, refreshConversations, selectedMethod]
  )

  return (
    <ChatContext.Provider
      value={{
        messages,
        conversations,
        activeConversationId,
        selectedMethod,
        setSelectedMethod: handleSetMethod,
        isStreaming,
        isLoadingConversations,
        isLoadingThread,
        conversationsError,
        sendMessage,
        stopStreaming,
        startNewConversation,
        refreshConversations,
        selectConversation,
        renameConversationItem,
        deleteConversationItem,
      }}
    >
      {children}
    </ChatContext.Provider>
  )
}
