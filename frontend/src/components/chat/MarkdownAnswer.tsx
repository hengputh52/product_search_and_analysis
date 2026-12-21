import { parseInlineTokens, parseMarkdownBlocks } from '../../lib/markdown'

interface MarkdownAnswerProps {
  content: string
  onCitationClick?: (index: number) => void
}

function BoldWithCitations({
  text,
  onCitationClick,
}: {
  text: string
  onCitationClick?: (index: number) => void
}) {
  const parts = text.split(/(\[\d{1,2}\])/g)
  return (
    <>
      {parts.map((part, idx) => {
        const cite = part.match(/^\[(\d{1,2})\]$/)
        if (cite) {
          const num = Number(cite[1])
          return (
            <button
              key={idx}
              type="button"
              onClick={() => onCitationClick?.(num)}
              className="mx-0.5 inline-flex cursor-pointer items-center rounded-md bg-[#111315] px-1.5 py-0.5 align-baseline font-mono text-[10.5px] font-medium text-white transition-colors hover:bg-[#374151]"
            >
              #{num}
            </button>
          )
        }
        if (!part) return null
        return (
          <strong key={idx} className="font-semibold text-[#111315]">
            {part}
          </strong>
        )
      })}
    </>
  )
}

function InlineRun({
  text,
  onCitationClick,
}: {
  text: string
  onCitationClick?: (index: number) => void
}) {
  const tokens = parseInlineTokens(text)
  return (
    <>
      {tokens.map((token, idx) => {
        if (token.type === 'bold') {
          return (
            <BoldWithCitations
              key={idx}
              text={token.value}
              onCitationClick={onCitationClick}
            />
          )
        }
        if (token.type === 'italic') {
          return (
            <em key={idx} className="text-[#4B5563] italic">
              {token.value}
            </em>
          )
        }
        if (token.type === 'code') {
          return (
            <code
              key={idx}
              className="rounded-md bg-[#F3F4F6] px-1.5 py-0.5 font-mono text-[12px] text-[#111315]"
            >
              {token.value}
            </code>
          )
        }
        if (token.type === 'link') {
          return (
            <a
              key={idx}
              href={token.href}
              target="_blank"
              rel="noreferrer"
              className="font-medium text-[#111315] underline decoration-[#9CA3AF] underline-offset-3 hover:decoration-[#111315]"
            >
              {token.label}
            </a>
          )
        }
        if (token.type === 'citation') {
          return (
            <button
              key={idx}
              type="button"
              onClick={() => onCitationClick?.(token.index)}
              className="mx-0.5 inline-flex cursor-pointer items-center rounded-md bg-[#111315] px-1.5 py-0.5 align-baseline font-mono text-[10.5px] font-medium text-white transition-colors hover:bg-[#374151]"
            >
              #{token.index}
            </button>
          )
        }
        return <span key={idx}>{token.value}</span>
      })}
    </>
  )
}

export function MarkdownAnswer({ content, onCitationClick }: MarkdownAnswerProps) {
  const blocks = parseMarkdownBlocks(content)

  return (
    <div className="space-y-2.5 text-[14.5px] leading-relaxed text-[#1F2937]">
      {blocks.map((block, idx) => {
        if (block.type === 'heading') {
          return (
            <h3
              key={idx}
              className="pt-1 font-display text-[15px] font-semibold text-[#111315]"
            >
              <InlineRun text={block.text} onCitationClick={onCitationClick} />
            </h3>
          )
        }
        if (block.type === 'ul') {
          return (
            <ul key={idx} className="list-disc space-y-1.5 pl-5">
              {block.items.map((item, itemIdx) => (
                <li key={itemIdx}>
                  <InlineRun text={item} onCitationClick={onCitationClick} />
                </li>
              ))}
            </ul>
          )
        }
        if (block.type === 'ol') {
          return (
            <ol key={idx} className="list-decimal space-y-1.5 pl-5">
              {block.items.map((item, itemIdx) => (
                <li key={itemIdx}>
                  <InlineRun text={item} onCitationClick={onCitationClick} />
                </li>
              ))}
            </ol>
          )
        }
        return (
          <p key={idx}>
            <InlineRun text={block.text} onCitationClick={onCitationClick} />
          </p>
        )
      })}
    </div>
  )
}
