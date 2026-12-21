import { RefreshCw, WifiOff } from 'lucide-react'
import { useHealth } from '../../context/healthContextDef'

export function OfflineBanner() {
  const { isOnline, isChecking, refreshHealth } = useHealth()
  if (isOnline || isChecking) return null

  return (
    <div className="border-b border-[#FDE68A] bg-[#FFFBEB] px-4 py-2 text-xs text-[#92400E]">
      <div className="mx-auto flex max-w-7xl items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <WifiOff className="h-3.5 w-3.5 shrink-0" strokeWidth={1.8} />
          <span>
            Unable to reach the IR backend API. Start it with{' '}
            <code className="rounded bg-[#FEF3C7] px-1.5 py-0.5 font-mono text-[11px]">
              python -m product_search_analysis.api
            </code>
          </span>
        </div>
        <button
          type="button"
          onClick={() => void refreshHealth()}
          className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-[#FCD34D] bg-white px-2.5 py-1 text-[11px] font-medium text-[#92400E] hover:bg-[#FEF3C7]"
        >
          <RefreshCw className="h-3 w-3" />
          Retry
        </button>
      </div>
    </div>
  )
}
