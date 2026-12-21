import { useState } from 'react'
import { ArrowUpRight, ChevronDown, ChevronUp, Star } from 'lucide-react'
import { formatCategoryLabel, formatPrice, formatScore } from '../../lib/format'
import type { ProductResult } from '../../types/api'
import { SafeProductImage } from '../ui/SafeProductImage'

interface CitedProductStripProps {
  products: ProductResult[]
  highlightedIndex?: number | null
}

export function CitedProductStrip({
  products,
  highlightedIndex = null,
}: CitedProductStripProps) {
  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>({})

  if (!products.length) return null

  const toggleSpecs = (id: string) => {
    setExpandedIds((prev) => ({ ...prev, [id]: !prev[id] }))
  }

  return (
    <div className="mt-5 max-w-3xl space-y-3">
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-xs font-medium text-[#6B7280]">
          <span className="text-[#111315]">Recommended products</span>
          <span className="rounded-full bg-[#F3F4F6] px-2 py-0.5 font-mono text-[11px] text-[#4B5563]">
            {products.length}
          </span>
        </div>
      </div>

      <div className="flex flex-col gap-3">
        {products.map((product, index) => {
          const rankNumber = index + 1
          const scoreLabel = formatScore(product.score)
          const isHighlighted = highlightedIndex === rankNumber
          const specEntries = product.specs ? Object.entries(product.specs).slice(0, 8) : []
          const featureItems = product.features?.slice(0, 5) ?? []
          const hasDetails = specEntries.length > 0 || featureItems.length > 0
          const isExpanded = Boolean(expandedIds[product.product_id])

          return (
            <article
              key={`${product.product_id}-${index}`}
              className={`group overflow-hidden rounded-2xl border bg-white transition-all duration-200 ${
                isHighlighted
                  ? 'border-[#111315] shadow-[0_12px_30px_rgba(17,19,21,0.10)]'
                  : 'border-[#E5E7EB] hover:border-[#9CA3AF] hover:shadow-[0_10px_28px_rgba(17,19,21,0.06)]'
              }`}
            >
              <div className="flex flex-col sm:flex-row">
                {/* Left Studio Image Frame */}
                <div className="relative h-44 w-full shrink-0 overflow-hidden bg-[#F5F5F7] sm:h-auto sm:w-40 md:w-48">
                  <SafeProductImage
                    src={product.image_url}
                    alt={product.title}
                    category={product.category}
                    className="h-full w-full bg-transparent"
                    paddingClassName="p-4"
                    imgClassName="group-hover:scale-[1.04]"
                  />
                  <span className="absolute top-2.5 left-2.5 rounded-full bg-[#111315]/90 px-2 py-0.5 font-mono text-[10.5px] font-medium text-white backdrop-blur-xs">
                    #{rankNumber}
                  </span>
                </div>

                {/* Right Content */}
                <div className="flex min-w-0 flex-1 flex-col justify-between p-4 sm:p-5">
                  <div>
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#6B7280]">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="font-medium text-[#374151] capitalize">
                          {product.brand || formatCategoryLabel(product.category)}
                        </span>
                        {product.category && product.brand && (
                          <span className="text-[#9CA3AF] capitalize">
                            · {product.category.replace(/[_-]+/g, ' ')}
                          </span>
                        )}
                        {product.source && (
                          <span className="rounded-md bg-[#F3F4F6] px-1.5 py-0.5 font-mono text-[10px] text-[#6B7280]">
                            {product.source}
                          </span>
                        )}
                      </div>

                      <div className="flex items-center gap-2">
                        {scoreLabel && (
                          <span className="rounded-full bg-[#F3F4F6] px-2 py-0.5 font-mono text-[11px] font-medium text-[#111315]">
                            score {scoreLabel}
                          </span>
                        )}
                        {product.rating != null && (
                          <span className="inline-flex items-center gap-0.5 font-medium text-[#111315]">
                            <Star
                              className="h-3.5 w-3.5 fill-[#111315] text-[#111315]"
                              strokeWidth={1.5}
                            />
                            {product.rating.toFixed(1)}
                          </span>
                        )}
                      </div>
                    </div>

                    <h4 className="mt-1.5 line-clamp-2 text-[15.5px] leading-snug font-medium text-[#111315]">
                      {product.title || product.product_id}
                    </h4>

                    {product.description && (
                      <p className="mt-1.5 line-clamp-2 text-xs leading-relaxed text-[#6B7280]">
                        {product.description}
                      </p>
                    )}
                  </div>

                  <div className="mt-3.5 flex flex-wrap items-center justify-between gap-3 border-t border-[#F3F4F6] pt-3">
                    <span className="font-mono text-lg font-semibold text-[#111315]">
                      {formatPrice(product.price)}
                    </span>

                    <div className="flex items-center gap-3">
                      {hasDetails && (
                        <button
                          type="button"
                          onClick={() => toggleSpecs(product.product_id)}
                          className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-[#E5E7EB] bg-[#FAFAFB] px-2.5 py-1 text-xs font-medium text-[#374151] transition-colors hover:border-[#9CA3AF] hover:text-[#111315]"
                        >
                          {isExpanded ? 'Hide specs' : 'Specs'}
                          {isExpanded ? (
                            <ChevronUp className="h-3.5 w-3.5" />
                          ) : (
                            <ChevronDown className="h-3.5 w-3.5" />
                          )}
                        </button>
                      )}

                      {product.source_url && (
                        <a
                          href={product.source_url}
                          target="_blank"
                          rel="noreferrer"
                          className="inline-flex items-center gap-1 text-xs font-medium text-[#4B5563] transition-colors hover:text-[#111315]"
                        >
                          Source
                          <ArrowUpRight className="h-3.5 w-3.5" strokeWidth={1.75} />
                        </a>
                      )}
                    </div>
                  </div>
                </div>
              </div>

              {isExpanded && hasDetails && (
                <div className="border-t border-[#E5E7EB] bg-[#FAFAFB] px-4 py-3.5 sm:px-5">
                  {specEntries.length > 0 && (
                    <dl className="grid grid-cols-1 gap-x-6 gap-y-2 text-xs sm:grid-cols-2">
                      {specEntries.map(([key, val]) => (
                        <div key={key} className="flex items-baseline justify-between gap-2 border-b border-[#ECEEF1] pb-1">
                          <dt className="shrink-0 font-medium text-[#6B7280]">{key}</dt>
                          <dd className="truncate font-mono text-[11.5px] text-[#111315]">
                            {typeof val === 'object' ? JSON.stringify(val) : String(val)}
                          </dd>
                        </div>
                      ))}
                    </dl>
                  )}
                  {featureItems.length > 0 && (
                    <div className={specEntries.length > 0 ? 'mt-3' : ''}>
                      <p className="text-[11px] font-semibold tracking-wide text-[#9CA3AF] uppercase">
                        Key Features
                      </p>
                      <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-[#4B5563]">
                        {featureItems.map((feat, fIdx) => (
                          <li key={fIdx}>{feat}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              )}
            </article>
          )
        })}
      </div>
    </div>
  )
}
