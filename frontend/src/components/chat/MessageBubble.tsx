import { useState } from 'react'
import { AlertCircle, AlertTriangle, Info, ShieldAlert, ShieldCheck, Sparkles } from 'lucide-react'
import { formatMethodLabel, formatMs } from '../../lib/format'
import type { ChatMessage } from '../../types/api'
import { CitedProductStrip } from './CitedProductStrip'
import { MarkdownAnswer } from './MarkdownAnswer'

interface MessageBubbleProps {
  message: ChatMessage
}

export function MessageBubble({ message }: MessageBubbleProps) {
  const [highlightedProduct, setHighlightedProduct] = useState<number | null>(null)

  if (message.role === 'user') {
    return (
      <div className="flex justify-end">
        <div className="max-w-2xl rounded-2xl rounded-tr-sm bg-[#111315] px-4 py-3 text-sm leading-relaxed text-white shadow-2xs">
          {message.content}
        </div>
      </div>
    )
  }

  const retrievalMs = message.timings?.retrieval_ms
  const totalMs = message.timings?.total_ms ?? message.latency_ms ?? undefined

  return (
    <div className="flex items-start gap-3">
      <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-[#E5E7EB] bg-[#FAFAFB] text-[#111315]">
        <Sparkles className="h-4 w-4" strokeWidth={1.75} />
      </div>

      <div className="min-w-0 flex-1">
        {message.error ? (
          <div className="flex items-start gap-2 rounded-2xl border border-[#FECACA] bg-[#FEF2F2] px-4 py-3 text-sm text-[#991B1B]">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{message.error}</span>
          </div>
        ) : (
          <div className="max-w-3xl">
            {message.content ? (
              <MarkdownAnswer
                content={message.content}
                onCitationClick={(idx) => {
                  setHighlightedProduct(idx)
                  window.setTimeout(() => setHighlightedProduct(null), 2200)
                }}
              />
            ) : (
              <div className="flex items-center gap-2 py-2 text-xs text-[#6B7280]">
                <span className="h-2 w-2 animate-pulse rounded-full bg-[#111315]" />
                <span>Retrieving matching devices and drafting recommendation...</span>
              </div>
            )}

            {message.isStreaming && message.content && (
              <span className="ml-1 inline-block h-4 w-1.5 animate-pulse rounded-xs bg-[#111315] align-middle" />
            )}

            {/* Grounding, Verification & IR Method Telemetry Footer */}
            {!message.isStreaming && (
              <div className="mt-3 space-y-2">
                <div className="flex flex-wrap items-center gap-2 text-[11px] text-[#6B7280]">
                  {message.method && message.verification_status !== 'refused' && (
                    <span className="rounded-full border border-[#E5E7EB] bg-[#FAFAFB] px-2.5 py-0.5 font-mono font-medium text-[#111315]">
                      {formatMethodLabel(message.method)}
                    </span>
                  )}
                  {message.llm_model &&
                    !message.used_fallback &&
                    message.verification_status !== 'refused' && (
                      <span className="rounded-full border border-[#E5E7EB] bg-[#FAFAFB] px-2.5 py-0.5 font-mono text-[#4B5563]">
                        {message.llm_model}
                      </span>
                    )}
                  {message.verification_status === 'verified' && !message.used_fallback && (
                    <span
                      title="All [n] citations and listed prices were verified against the retrieved catalog products"
                      className="inline-flex items-center gap-1 rounded-full border border-[#A7F3D0] bg-[#ECFDF5] px-2.5 py-0.5 font-medium text-[#047857]"
                    >
                      <ShieldCheck className="h-3 w-3" />
                      Verified
                    </span>
                  )}
                  {message.verification_status === 'warning' && (
                    <span
                      title="One or more generated claims could not be matched to retrieved catalog metadata"
                      className="inline-flex items-center gap-1 rounded-full border border-[#FDE68A] bg-[#FFFBEB] px-2.5 py-0.5 font-medium text-[#B45309]"
                    >
                      <AlertTriangle className="h-3 w-3" />
                      Check claims
                    </span>
                  )}
                  {message.verification_status === 'refused' &&
                    message.scope_reason !== 'greeting' && (
                      <span className="inline-flex items-center gap-1 rounded-full border border-[#E5E7EB] bg-[#F3F4F6] px-2.5 py-0.5 font-medium text-[#4B5563]">
                        <ShieldAlert className="h-3 w-3" />
                        Electronics catalog only
                      </span>
                    )}
                  {message.used_fallback && (
                    <span
                      title={
                        message.fallback_reason ||
                        'Fallback summary generated directly from IR catalog hits'
                      }
                      className="inline-flex items-center gap-1 rounded-full border border-[#FDE68A] bg-[#FFFBEB] px-2.5 py-0.5 font-medium text-[#B45309]"
                    >
                      <Info className="h-3 w-3" />
                      Direct IR summary
                    </span>
                  )}
                  {retrievalMs != null && retrievalMs > 0 && (
                    <span className="font-mono text-[#9CA3AF]">
                      IR {formatMs(retrievalMs)}
                    </span>
                  )}
                  {totalMs != null && totalMs > 0 && (
                    <span className="font-mono text-[#9CA3AF]">
                      · total {formatMs(totalMs)}
                    </span>
                  )}
                </div>

                {message.verification_status === 'warning' &&
                  message.verification_warnings &&
                  message.verification_warnings.length > 0 && (
                    <div className="rounded-xl border border-[#FDE68A] bg-[#FFFBEB] px-3 py-2 text-[11.5px] text-[#92400E]">
                      {message.verification_warnings.join(' ')}
                    </div>
                  )}
              </div>
            )}
          </div>
        )}

        {/* Recommended Products Directly Below Assistant Answer (shown after 1-to-1 alignment completes) */}
        {!message.isStreaming &&
          message.retrieved_products &&
          message.retrieved_products.length > 0 && (
            <CitedProductStrip
              products={message.retrieved_products}
              highlightedIndex={highlightedProduct}
            />
          )}
      </div>
    </div>
  )
}
