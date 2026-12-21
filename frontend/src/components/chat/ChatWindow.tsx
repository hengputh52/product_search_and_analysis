import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import {
  ArrowUp,
  Loader2,
  PanelLeft,
  Plus,
  SlidersHorizontal,
  Sparkles,
  Square,
} from 'lucide-react'
import { useChat } from '../../context/chatContextDef'
import { useHealth } from '../../context/healthContextDef'
import { formatMethodLabel } from '../../lib/format'
import { BrandLogo } from '../ui/BrandLogo'
import { Button } from '../ui/Button'
import { MessageBubble } from './MessageBubble'

const STARTER_PROMPTS = [
  {
    title: 'Wireless headphones',
    prompt: 'Recommend the best wireless noise cancelling headphones with long battery life',
  },
  {
    title: 'Budget battery phone',
    prompt: 'Cheap smartphone with a big battery for all-day use',
  },
  {
    title: 'Portable speaker',
    prompt: 'Waterproof portable bluetooth speaker for outdoor trips',
  },
  {
    title: 'Power bank & charging',
    prompt: 'Which 20000mAh power bank supports USB-C fast charging?',
  },
]

const CHAT_RANKER_OPTIONS: Array<{ id: string; label: string }> = [
  { id: 'hybrid', label: 'Hybrid' },
  { id: 'bm25', label: 'BM25' },
  { id: 'dense', label: 'Dense' },
  { id: 'tfidf', label: 'TF-IDF' },
  { id: 'bm25_pagerank', label: 'PageRank' },
]

interface ChatWindowProps {
  sidebarOpen: boolean
  onToggleSidebar: () => void
}

export function ChatWindow({ sidebarOpen, onToggleSidebar }: ChatWindowProps) {
  const {
    messages,
    conversations,
    activeConversationId,
    selectedMethod,
    setSelectedMethod,
    isStreaming,
    isLoadingThread,
    sendMessage,
    stopStreaming,
    startNewConversation,
  } = useChat()
  const { health } = useHealth()

  const [input, setInput] = useState('')
  const bottomRef = useRef<HTMLDivElement | null>(null)
  const textareaRef = useRef<HTMLTextAreaElement | null>(null)

  const availableSet = health?.available_methods
    ? new Set(health.available_methods)
    : null

  const activeConversation = conversations.find((c) => c.id === activeConversationId)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages.length, isStreaming])

  const submitCurrent = () => {
    const trimmed = input.trim()
    if (!trimmed || isStreaming) return
    setInput('')
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto'
    }
    void sendMessage(trimmed)
  }

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault()
    submitCurrent()
  }

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      submitCurrent()
    }
  }

  return (
    <div className="flex h-full min-w-0 flex-1 flex-col bg-white">
      {/* Compact Workspace Sub-header */}
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-3 border-b border-[#E5E7EB] bg-white px-4 py-3 sm:px-6">
        <div className="flex min-w-0 items-center gap-2.5">
          <button
            type="button"
            onClick={onToggleSidebar}
            aria-label={sidebarOpen ? 'Hide conversation sidebar' : 'Show conversation sidebar'}
            className="inline-flex h-8 w-8 shrink-0 cursor-pointer items-center justify-center rounded-lg border border-[#E5E7EB] bg-white text-[#4B5563] transition-colors hover:border-[#9CA3AF] hover:text-[#111315]"
          >
            <PanelLeft className="h-4 w-4" strokeWidth={1.75} />
          </button>

          <div className="min-w-0">
            <h1 className="truncate font-display text-sm font-semibold text-[#111315]">
              {activeConversation?.title || 'Product Assistant'}
            </h1>
            <p className="truncate text-[11px] text-[#6B7280]">
              IR-grounded answers with ranked catalog products below each reply
            </p>
          </div>
        </div>

        {/* Retrieval Method Selector */}
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1 rounded-xl border border-[#E5E7EB] bg-[#FAFAFB] p-1">
            <span className="hidden items-center gap-1 px-2 text-[11px] font-medium text-[#6B7280] md:inline-flex">
              <SlidersHorizontal className="h-3 w-3" />
              Ranker
            </span>
            {CHAT_RANKER_OPTIONS.map((option) => {
              const isAvailable = !availableSet || availableSet.has(option.id)
              const active = selectedMethod === option.id
              return (
                <button
                  key={option.id}
                  type="button"
                  disabled={!isAvailable}
                  title={
                    isAvailable
                      ? `Rank products using ${option.label}`
                      : `${option.label} requires sentence-transformers + embeddings (start backend with .venv)`
                  }
                  onClick={() => setSelectedMethod(option.id)}
                  className={`rounded-lg px-2.5 py-1 font-mono text-[11px] font-medium transition-colors ${
                    active
                      ? 'bg-[#111315] text-white shadow-2xs'
                      : isAvailable
                        ? 'cursor-pointer text-[#4B5563] hover:bg-white hover:text-[#111315]'
                        : 'cursor-not-allowed text-[#9CA3AF] opacity-55'
                  }`}
                >
                  {option.label}
                </button>
              )
            })}
          </div>

          {health?.dense_loading && (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-[#E5E7EB] bg-[#FAFAFB] px-2.5 py-1 text-[11px] text-[#6B7280]">
              <Loader2 className="h-3 w-3 animate-spin" />
              Warming dense model
            </span>
          )}

          {messages.length > 0 && (
            <Button
              variant="secondary"
              size="sm"
              onClick={startNewConversation}
              className="hidden sm:inline-flex"
            >
              <Plus className="h-3.5 w-3.5" />
              New chat
            </Button>
          )}
        </div>
      </div>

      {/* Scrollable Message Thread */}
      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-6 sm:px-6 lg:px-10">
        {isLoadingThread ? (
          <div className="mx-auto max-w-3xl space-y-5 py-8">
            <div className="ml-auto h-12 w-2/3 rounded-2xl skeleton-shimmer" />
            <div className="h-28 w-full rounded-2xl skeleton-shimmer" />
            <div className="h-36 w-full rounded-2xl skeleton-shimmer" />
          </div>
        ) : messages.length === 0 ? (
          <div className="mx-auto flex min-h-full max-w-3xl flex-col items-center justify-center py-10 text-center">
            <BrandLogo size="lg" showWordmark={false} />
            <h2 className="mt-5 font-display text-2xl font-semibold tracking-tight text-[#111315] sm:text-3xl">
              What electronics can I help you find?
            </h2>
            <p className="mt-2 max-w-xl text-sm leading-relaxed text-[#6B7280]">
              Describe what you need in plain language. ShopBot searches{' '}
              <span className="font-mono font-medium text-[#111315]">
                {health?.total_products?.toLocaleString() ?? '4,207'}
              </span>{' '}
              indexed products using{' '}
              <span className="font-mono font-medium text-[#111315]">
                {formatMethodLabel(selectedMethod)}
              </span>{' '}
              and shows the ranked product recommendations right below every answer.
            </p>

            <div className="mt-8 grid w-full grid-cols-1 gap-3 text-left sm:grid-cols-2">
              {STARTER_PROMPTS.map((item) => (
                <button
                  key={item.title}
                  type="button"
                  onClick={() => void sendMessage(item.prompt)}
                  className="group cursor-pointer rounded-2xl border border-[#E5E7EB] bg-[#FAFAFB] p-4 transition-all duration-150 hover:border-[#9CA3AF] hover:bg-white hover:shadow-[0_8px_24px_rgba(17,19,21,0.05)]"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-[#111315]">{item.title}</span>
                    <Sparkles
                      className="h-3.5 w-3.5 text-[#9CA3AF] transition-colors group-hover:text-[#111315]"
                      strokeWidth={1.75}
                    />
                  </div>
                  <p className="mt-1.5 text-xs leading-relaxed text-[#6B7280] group-hover:text-[#374151]">
                    {item.prompt}
                  </p>
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="mx-auto max-w-3xl space-y-8 pb-6">
            {messages.map((msg) => (
              <MessageBubble key={msg.id} message={msg} />
            ))}
            <div ref={bottomRef} />
          </div>
        )}
      </div>

      {/* Bottom Sticky Composer */}
      <div className="shrink-0 border-t border-[#E5E7EB] bg-white px-4 py-3.5 sm:px-6 lg:px-10">
        <form onSubmit={handleSubmit} className="mx-auto max-w-3xl">
          <div className="flex items-end gap-2 rounded-2xl border border-[#E5E7EB] bg-[#F7F7F8] p-2 transition-colors focus-within:border-[#111315] focus-within:bg-white">
            <textarea
              ref={textareaRef}
              rows={1}
              value={input}
              onChange={(e) => {
                setInput(e.target.value)
                e.target.style.height = 'auto'
                e.target.style.height = `${Math.min(e.target.scrollHeight, 150)}px`
              }}
              onKeyDown={handleKeyDown}
              placeholder="Ask about headphones, laptops, phones, speakers, chargers..."
              disabled={isLoadingThread}
              className="max-h-36 min-h-[40px] flex-1 resize-none bg-transparent px-2.5 py-2 text-sm text-[#111315] placeholder:text-[#9CA3AF] focus:outline-none"
            />
            {isStreaming ? (
              <button
                type="button"
                onClick={stopStreaming}
                aria-label="Stop generating"
                className="inline-flex h-10 w-10 shrink-0 cursor-pointer items-center justify-center rounded-xl bg-[#111315] text-white transition-colors hover:bg-[#374151]"
              >
                <Square className="h-3.5 w-3.5 fill-current" />
              </button>
            ) : (
              <button
                type="submit"
                disabled={!input.trim() || isLoadingThread}
                aria-label="Send message"
                className="inline-flex h-10 w-10 shrink-0 cursor-pointer items-center justify-center rounded-xl bg-[#111315] text-white transition-colors hover:bg-[#26292E] disabled:cursor-not-allowed disabled:opacity-35"
              >
                <ArrowUp className="h-4 w-4" strokeWidth={2.2} />
              </button>
            )}
          </div>
          <p className="mt-2 text-center text-[11px] text-[#9CA3AF]">
            Answers are strictly grounded in indexed catalog metadata retrieved via{' '}
            <span className="font-mono text-[#6B7280]">{formatMethodLabel(selectedMethod)}</span>.
          </p>
        </form>
      </div>
    </div>
  )
}
