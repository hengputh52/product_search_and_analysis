export function formatPrice(price?: number | null): string {
  if (price == null || Number.isNaN(price)) return 'Price unavailable'
  return new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency: 'USD',
    maximumFractionDigits: price >= 100 ? 0 : 2,
  }).format(price)
}

export function formatScore(score?: number | null): string | null {
  if (score == null || Number.isNaN(score)) return null
  if (score <= 0) return null
  if (score <= 1.0) {
    return score.toFixed(3)
  }
  return score.toFixed(2)
}

export function formatCategoryLabel(category?: string | null): string {
  if (!category) return 'Electronics'
  return category
    .replace(/[_-]+/g, ' ')
    .replace(/\b\w/g, (char) => char.toUpperCase())
}

const METHOD_LABELS: Record<string, string> = {
  hybrid: 'Hybrid (RRF)',
  bm25: 'BM25',
  bm25_pagerank: 'BM25 + PageRank',
  bm25_hits: 'BM25 + HITS',
  tfidf: 'TF-IDF',
  dense: 'Dense',
  boolean: 'Boolean',
}

export function formatMethodLabel(method?: string | null): string {
  if (!method) return 'Hybrid'
  return METHOD_LABELS[method.toLowerCase()] ?? method.toUpperCase()
}

export function formatPercent(ratio?: number | null, digits = 1): string {
  if (ratio == null || Number.isNaN(ratio)) return '0%'
  return `${(ratio * 100).toFixed(digits)}%`
}

export function formatMs(ms?: number | null): string {
  if (ms == null || Number.isNaN(ms)) return '--'
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)}s`
  return `${ms.toFixed(ms < 10 ? 1 : 0)} ms`
}

export function formatPValue(p?: number | null): string {
  if (p == null || Number.isNaN(p)) return '--'
  if (p < 0.0001) return '<0.0001'
  return p.toFixed(4)
}

export function formatRelativeTime(isoString?: string | null): string {
  if (!isoString) return ''
  const date = new Date(isoString)
  if (Number.isNaN(date.getTime())) return ''
  const diffSec = Math.max(0, Math.floor((Date.now() - date.getTime()) / 1000))
  if (diffSec < 60) return 'just now'
  const diffMin = Math.floor(diffSec / 60)
  if (diffMin < 60) return `${diffMin}m ago`
  const diffHr = Math.floor(diffMin / 60)
  if (diffHr < 24) return `${diffHr}h ago`
  const diffDay = Math.floor(diffHr / 24)
  if (diffDay < 7) return `${diffDay}d ago`
  return date.toLocaleDateString('en-US', { month: 'short', day: 'numeric' })
}
