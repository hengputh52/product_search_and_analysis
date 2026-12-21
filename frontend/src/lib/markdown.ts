export type MarkdownBlock =
  | { type: 'heading'; level: number; text: string }
  | { type: 'paragraph'; text: string }
  | { type: 'ul'; items: string[] }
  | { type: 'ol'; items: string[] }

const UL_ITEM_RE = /^[-*•–—]\s+/
const OL_ITEM_RE = /^\d+[.)]\s+/
// Lines starting directly with a product citation like "[1] Sony..." or "**[1] Sony..."
const CITED_ITEM_RE = /^(?:\*\*|__)?\[\d{1,2}\](?:\*\*|__)?(?:\s+|[:\-–—])/

function isBlockStarter(line: string): boolean {
  return (
    /^(#{1,3})\s+/.test(line) ||
    UL_ITEM_RE.test(line) ||
    OL_ITEM_RE.test(line) ||
    CITED_ITEM_RE.test(line)
  )
}

export function parseMarkdownBlocks(raw: string): MarkdownBlock[] {
  const lines = (raw || '').replace(/\r\n/g, '\n').split('\n')
  const blocks: MarkdownBlock[] = []
  let i = 0

  while (i < lines.length) {
    const line = lines[i].trim()
    if (!line) {
      i += 1
      continue
    }

    const headingMatch = line.match(/^(#{1,3})\s+(.+)$/)
    if (headingMatch) {
      blocks.push({
        type: 'heading',
        level: headingMatch[1].length,
        text: headingMatch[2].trim(),
      })
      i += 1
      continue
    }

    if (UL_ITEM_RE.test(line)) {
      const items: string[] = []
      while (i < lines.length) {
        const cur = lines[i].trim()
        if (UL_ITEM_RE.test(cur)) {
          items.push(cur.replace(UL_ITEM_RE, ''))
          i += 1
        } else if (cur === '' && i + 1 < lines.length && UL_ITEM_RE.test(lines[i + 1].trim())) {
          i += 1
        } else {
          break
        }
      }
      blocks.push({ type: 'ul', items })
      continue
    }

    if (CITED_ITEM_RE.test(line)) {
      const items: string[] = []
      while (i < lines.length) {
        const cur = lines[i].trim()
        if (CITED_ITEM_RE.test(cur)) {
          items.push(cur)
          i += 1
        } else if (cur === '' && i + 1 < lines.length && CITED_ITEM_RE.test(lines[i + 1].trim())) {
          i += 1
        } else {
          break
        }
      }
      blocks.push({ type: 'ul', items })
      continue
    }

    if (OL_ITEM_RE.test(line)) {
      const items: string[] = []
      while (i < lines.length) {
        const cur = lines[i].trim()
        if (OL_ITEM_RE.test(cur)) {
          items.push(cur.replace(OL_ITEM_RE, ''))
          i += 1
        } else if (cur === '' && i + 1 < lines.length && OL_ITEM_RE.test(lines[i + 1].trim())) {
          i += 1
        } else {
          break
        }
      }
      blocks.push({ type: 'ol', items })
      continue
    }

    const paragraphLines: string[] = [line]
    i += 1
    while (i < lines.length && lines[i].trim() !== '' && !isBlockStarter(lines[i].trim())) {
      paragraphLines.push(lines[i].trim())
      i += 1
    }
    blocks.push({ type: 'paragraph', text: paragraphLines.join(' ') })
  }

  return blocks
}

export type InlineToken =
  | { type: 'text'; value: string }
  | { type: 'bold'; value: string }
  | { type: 'italic'; value: string }
  | { type: 'code'; value: string }
  | { type: 'citation'; index: number }
  | { type: 'link'; label: string; href: string }

const INLINE_RE =
  /(\*\*[^*]+\*\*|__[^_]+__|`[^`]+`|\[([^\]]+)\]\((https?:\/\/[^)]+)\)|\[(\d{1,2})\]|_[^_]+_|\*[^*]+\*)/g

export function parseInlineTokens(text: string): InlineToken[] {
  const tokens: InlineToken[] = []
  let lastIndex = 0
  let match: RegExpExecArray | null

  INLINE_RE.lastIndex = 0
  while ((match = INLINE_RE.exec(text)) !== null) {
    if (match.index > lastIndex) {
      tokens.push({ type: 'text', value: text.slice(lastIndex, match.index) })
    }
    const raw = match[0]
    if ((raw.startsWith('**') && raw.endsWith('**')) || (raw.startsWith('__') && raw.endsWith('__'))) {
      tokens.push({ type: 'bold', value: raw.slice(2, -2) })
    } else if (raw.startsWith('`') && raw.endsWith('`')) {
      tokens.push({ type: 'code', value: raw.slice(1, -1) })
    } else if (match[2] && match[3]) {
      tokens.push({ type: 'link', label: match[2], href: match[3] })
    } else if (match[4]) {
      tokens.push({ type: 'citation', index: Number(match[4]) })
    } else if ((raw.startsWith('_') && raw.endsWith('_')) || (raw.startsWith('*') && raw.endsWith('*'))) {
      tokens.push({ type: 'italic', value: raw.slice(1, -1) })
    } else {
      tokens.push({ type: 'text', value: raw })
    }
    lastIndex = INLINE_RE.lastIndex
  }

  if (lastIndex < text.length) {
    tokens.push({ type: 'text', value: text.slice(lastIndex) })
  }
  return tokens
}
