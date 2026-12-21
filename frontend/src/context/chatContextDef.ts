import { createContext, useContext } from 'react'
import type { ChatMessage, ConversationSummary } from '../types/api'

export interface ChatContextValue {
  messages: ChatMessage[]
  conversations: ConversationSummary[]
  activeConversationId: string | null
  selectedMethod: string
  setSelectedMethod: (method: string) => void
  isStreaming: boolean
  isLoadingConversations: boolean
  isLoadingThread: boolean
  conversationsError: string | null
  sendMessage: (query: string) => Promise<void>
  stopStreaming: () => void
  startNewConversation: () => void
  refreshConversations: () => Promise<void>
  selectConversation: (conversationId: string) => Promise<void>
  renameConversationItem: (conversationId: string, title: string) => Promise<void>
  deleteConversationItem: (conversationId: string) => Promise<void>
}

export const ChatContext = createContext<ChatContextValue | null>(null)

export function useChat(): ChatContextValue {
  const ctx = useContext(ChatContext)
  if (!ctx) throw new Error('useChat must be used inside ChatProvider')
  return ctx
}
