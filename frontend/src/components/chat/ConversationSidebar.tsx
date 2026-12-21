import { useEffect, useRef, useState } from 'react'
import {
  Check,
  CheckCircle2,
  Loader2,
  MessageSquare,
  Pencil,
  Plus,
  RefreshCw,
  Sparkles,
  Trash2,
  X,
} from 'lucide-react'
import { useChat } from '../../context/chatContextDef'
import { useHealth } from '../../context/healthContextDef'
import { formatMethodLabel, formatRelativeTime } from '../../lib/format'
import { Badge } from '../ui/Badge'
import { Button } from '../ui/Button'

const QUICK_TOPICS = [
  {
    group: 'Audio & Headphones',
    prompts: [
      'Best noise cancelling headphones for travel',
      'Wireless earbuds for running under $100',
    ],
  },
  {
    group: 'Laptops & Power',
    prompts: [
      'Gaming laptop with good performance',
      'Which 20000mAh power bank can fast charge a phone?',
      'Waterproof bluetooth speaker with deep bass',
    ],
  },
]

interface ConversationSidebarProps {
  onSelectComplete?: () => void
  className?: string
}

export function ConversationSidebar({
  onSelectComplete,
  className = '',
}: ConversationSidebarProps) {
  const {
    messages,
    conversations,
    activeConversationId,
    isLoadingConversations,
    conversationsError,
    sendMessage,
    startNewConversation,
    refreshConversations,
    selectConversation,
    renameConversationItem,
    deleteConversationItem,
  } = useChat()
  const { isOnline, health } = useHealth()

  const [editingId, setEditingId] = useState<string | null>(null)
  const [editingTitle, setEditingTitle] = useState('')
  const [savingRenameId, setSavingRenameId] = useState<string | null>(null)

  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null)
  const [deletingId, setDeletingId] = useState<string | null>(null)
  const [actionError, setActionError] = useState<string | null>(null)

  const editInputRef = useRef<HTMLInputElement | null>(null)

  useEffect(() => {
    if (editingId) {
      editInputRef.current?.focus()
      editInputRef.current?.select()
    }
  }, [editingId])

  const assistantCount = messages.filter((m) => m.role === 'assistant').length
  const groundedCount = messages.filter((m) => m.role === 'assistant' && m.grounded).length

  const handleStartEdit = (id: string, currentTitle: string) => {
    setConfirmDeleteId(null)
    setActionError(null)
    setEditingId(id)
    setEditingTitle(currentTitle)
  }

  const handleCancelEdit = () => {
    setEditingId(null)
    setEditingTitle('')
  }

  const handleSaveRename = async (id: string) => {
    const trimmed = editingTitle.trim()
    if (!trimmed) {
      handleCancelEdit()
      return
    }
    setSavingRenameId(id)
    setActionError(null)
    try {
      await renameConversationItem(id, trimmed)
      setEditingId(null)
      setEditingTitle('')
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Unable to rename conversation.')
    } finally {
      setSavingRenameId(null)
    }
  }

  const handleConfirmDelete = async (id: string) => {
    setDeletingId(id)
    setActionError(null)
    try {
      await deleteConversationItem(id)
      setConfirmDeleteId(null)
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Unable to delete conversation.')
    } finally {
      setDeletingId(null)
    }
  }

  return (
    <div className={`flex h-full flex-col justify-between bg-[#FAFAFB] p-4 ${className}`}>
      <div className="flex min-h-0 flex-1 flex-col gap-4 overflow-hidden">
        {/* + New Conversation */}
        <Button
          variant="primary"
          size="md"
          onClick={() => {
            startNewConversation()
            onSelectComplete?.()
          }}
          className="w-full shrink-0 justify-center"
        >
          <Plus className="h-4 w-4" strokeWidth={2} />
          New Conversation
        </Button>

        {/* Scrollable History + Quick Prompts */}
        <div className="min-h-0 flex-1 space-y-5 overflow-y-auto pr-0.5">
          <div className="space-y-2">
            <div className="flex items-center justify-between px-1.5">
                <div className="flex items-center gap-1.5">
                  <span className="text-[11px] font-semibold tracking-wide text-[#9CA3AF] uppercase">
                    Conversations
                  </span>
                  {conversations.length > 0 && (
                    <span className="rounded-full bg-[#ECEEF1] px-1.5 py-0.5 font-mono text-[10px] text-[#4B5563]">
                      {conversations.length}
                    </span>
                  )}
                </div>
                <button
                  type="button"
                  onClick={() => void refreshConversations()}
                  disabled={isLoadingConversations}
                  aria-label="Refresh conversations"
                  title="Refresh conversations"
                  className="inline-flex h-6 w-6 cursor-pointer items-center justify-center rounded-md text-[#9CA3AF] transition-colors hover:bg-white hover:text-[#111315] disabled:opacity-50"
                >
                  <RefreshCw
                    className={`h-3 w-3 ${isLoadingConversations ? 'animate-spin' : ''}`}
                    strokeWidth={1.75}
                  />
                </button>
              </div>

              {(conversationsError || actionError) && (
                <div className="rounded-xl border border-[#FED7AA] bg-[#FFF7ED] px-2.5 py-2 text-[11px] text-[#9A3412]">
                  {actionError || conversationsError}
                </div>
              )}

              {isLoadingConversations && conversations.length === 0 ? (
                <div className="space-y-2 px-1">
                  {[0, 1, 2].map((idx) => (
                    <div
                      key={idx}
                      className="skeleton-shimmer h-12 rounded-xl border border-[#E5E7EB]/60"
                    />
                  ))}
                </div>
              ) : conversations.length === 0 ? (
                <div className="rounded-2xl border border-dashed border-[#E5E7EB] bg-white/70 px-3 py-4 text-center">
                  <MessageSquare
                    className="mx-auto h-4 w-4 text-[#9CA3AF]"
                    strokeWidth={1.6}
                  />
                  <p className="mt-1.5 text-xs font-medium text-[#4B5563]">
                    No saved conversations yet
                  </p>
                  <p className="mt-0.5 text-[11px] text-[#9CA3AF]">
                    Ask a question to start your first saved thread.
                  </p>
                </div>
              ) : (
                <ul className="space-y-1">
                  {conversations.map((conv) => {
                    const isActive = conv.id === activeConversationId
                    const isEditing = editingId === conv.id
                    const isConfirmingDelete = confirmDeleteId === conv.id
                    const isBusy = savingRenameId === conv.id || deletingId === conv.id

                    return (
                      <li
                        key={conv.id}
                        className={`group rounded-xl border transition-all ${
                          isActive
                            ? 'border-[#D1D5DB] bg-white shadow-2xs'
                            : 'border-transparent hover:border-[#E5E7EB] hover:bg-white/80'
                        }`}
                      >
                        {isEditing ? (
                          <form
                            onSubmit={(e) => {
                              e.preventDefault()
                              void handleSaveRename(conv.id)
                            }}
                            className="flex items-center gap-1 p-1.5"
                          >
                            <input
                              ref={editInputRef}
                              type="text"
                              value={editingTitle}
                              onChange={(e) => setEditingTitle(e.target.value)}
                              onKeyDown={(e) => {
                                if (e.key === 'Escape') handleCancelEdit()
                              }}
                              maxLength={120}
                              disabled={isBusy}
                              aria-label="Rename conversation"
                              className="h-7 min-w-0 flex-1 rounded-lg border border-[#D1D5DB] bg-white px-2 text-xs text-[#111315] focus:border-[#111315] focus:outline-none"
                            />
                            <button
                              type="submit"
                              disabled={isBusy}
                              aria-label="Save title"
                              className="inline-flex h-7 w-7 shrink-0 cursor-pointer items-center justify-center rounded-lg bg-[#111315] text-white hover:bg-[#26292E] disabled:opacity-50"
                            >
                              {savingRenameId === conv.id ? (
                                <Loader2 className="h-3 w-3 animate-spin" />
                              ) : (
                                <Check className="h-3.5 w-3.5" strokeWidth={2} />
                              )}
                            </button>
                            <button
                              type="button"
                              onClick={handleCancelEdit}
                              disabled={isBusy}
                              aria-label="Cancel rename"
                              className="inline-flex h-7 w-7 shrink-0 cursor-pointer items-center justify-center rounded-lg border border-[#E5E7EB] text-[#6B7280] hover:bg-[#F3F4F6] hover:text-[#111315]"
                            >
                              <X className="h-3.5 w-3.5" strokeWidth={1.75} />
                            </button>
                          </form>
                        ) : isConfirmingDelete ? (
                          <div className="flex items-center justify-between gap-2 px-2.5 py-2">
                            <span className="truncate text-[11px] font-medium text-[#9A3412]">
                              Delete thread?
                            </span>
                            <div className="flex shrink-0 items-center gap-1">
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() => void handleConfirmDelete(conv.id)}
                                className="inline-flex h-6 cursor-pointer items-center rounded-md bg-[#DC2626] px-2 text-[11px] font-medium text-white hover:bg-[#B91C1C] disabled:opacity-50"
                              >
                                {deletingId === conv.id ? '...' : 'Delete'}
                              </button>
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() => setConfirmDeleteId(null)}
                                className="inline-flex h-6 cursor-pointer items-center rounded-md border border-[#E5E7EB] bg-white px-2 text-[11px] font-medium text-[#4B5563] hover:bg-[#F3F4F6]"
                              >
                                Cancel
                              </button>
                            </div>
                          </div>
                        ) : (
                          <div className="flex items-start gap-1 p-1.5">
                            <button
                              type="button"
                              onClick={() => {
                                void selectConversation(conv.id)
                                onSelectComplete?.()
                              }}
                              className="min-w-0 flex-1 cursor-pointer rounded-lg px-1.5 py-1 text-left"
                            >
                              <p
                                className={`truncate text-xs font-medium ${
                                  isActive
                                    ? 'text-[#111315]'
                                    : 'text-[#374151] group-hover:text-[#111315]'
                                }`}
                              >
                                {conv.title || 'Untitled conversation'}
                              </p>
                              <div className="mt-0.5 flex items-center gap-1.5 text-[10.5px] text-[#9CA3AF]">
                                <span className="font-mono">
                                  {formatMethodLabel(conv.method)}
                                </span>
                                {conv.message_count > 0 && (
                                  <>
                                    <span>·</span>
                                    <span className="font-mono">
                                      {conv.message_count} msg{conv.message_count === 1 ? '' : 's'}
                                    </span>
                                  </>
                                )}
                                {conv.updated_at && (
                                  <>
                                    <span>·</span>
                                    <span>{formatRelativeTime(conv.updated_at)}</span>
                                  </>
                                )}
                              </div>
                            </button>

                            <div
                              className={`flex shrink-0 items-center gap-0.5 pt-0.5 transition-opacity ${
                                isActive
                                  ? 'opacity-100'
                                  : 'opacity-0 group-hover:opacity-100 focus-within:opacity-100'
                              }`}
                            >
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation()
                                  handleStartEdit(conv.id, conv.title || 'Untitled conversation')
                                }}
                                aria-label="Rename conversation"
                                title="Rename"
                                className="inline-flex h-6 w-6 cursor-pointer items-center justify-center rounded-md text-[#6B7280] transition-colors hover:bg-[#F3F4F6] hover:text-[#111315]"
                              >
                                <Pencil className="h-3 w-3" strokeWidth={1.75} />
                              </button>
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation()
                                  setEditingId(null)
                                  setConfirmDeleteId(conv.id)
                                }}
                                aria-label="Delete conversation"
                                title="Delete"
                                className="inline-flex h-6 w-6 cursor-pointer items-center justify-center rounded-md text-[#6B7280] transition-colors hover:bg-[#FEE2E2] hover:text-[#B91C1C]"
                              >
                                <Trash2 className="h-3 w-3" strokeWidth={1.75} />
                              </button>
                            </div>
                          </div>
                        )}
                      </li>
                    )
                  })}
                </ul>
              )}
          </div>

          {/* Quick Prompt Library */}
          <div className="space-y-4 border-t border-[#E5E7EB]/80 pt-4">
            {QUICK_TOPICS.map((section) => (
              <div key={section.group} className="space-y-1.5">
                <p className="px-2 text-[11px] font-semibold tracking-wide text-[#9CA3AF] uppercase">
                  {section.group}
                </p>
                <div className="space-y-1">
                  {section.prompts.map((prompt) => (
                    <button
                      key={prompt}
                      type="button"
                      onClick={() => {
                        void sendMessage(prompt)
                        onSelectComplete?.()
                      }}
                      className="flex w-full cursor-pointer items-start gap-2 rounded-xl px-2.5 py-2 text-left text-xs font-medium text-[#4B5563] transition-colors hover:bg-white hover:text-[#111315] hover:shadow-2xs"
                    >
                      <Sparkles
                        className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#9CA3AF]"
                        strokeWidth={1.6}
                      />
                      <span className="line-clamp-2 leading-snug">{prompt}</span>
                    </button>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Bottom IR Engine Status Card */}
      <div className="mt-4 shrink-0 space-y-2 rounded-2xl border border-[#E5E7EB] bg-white p-3.5 text-xs">
        <div className="flex items-center justify-between">
          <span className="font-medium text-[#111315]">IR Retrieval Engine</span>
          <Badge variant={isOnline ? 'emerald' : 'warning'} dot>
            {isOnline ? 'Online' : 'Offline'}
          </Badge>
        </div>
        <div className="flex items-center justify-between text-[#6B7280]">
          <span>Indexed products</span>
          <span className="font-mono font-medium text-[#111315]">
            {health?.total_products?.toLocaleString() ?? '--'}
          </span>
        </div>
        <div className="flex items-center justify-between text-[#6B7280]">
          <span>Vocabulary terms</span>
          <span className="font-mono font-medium text-[#111315]">
            {health?.unique_terms?.toLocaleString() ?? '--'}
          </span>
        </div>
        {assistantCount > 0 && (
          <div className="flex items-center justify-between text-[#6B7280]">
            <span className="inline-flex items-center gap-1">
              <CheckCircle2 className="h-3.5 w-3.5 text-[#059669]" />
              Grounded turns
            </span>
            <span className="font-mono font-medium text-[#047857]">
              {groundedCount}/{assistantCount}
            </span>
          </div>
        )}
      </div>
    </div>
  )
}
