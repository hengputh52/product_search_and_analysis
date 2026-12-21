import type { ReactNode } from 'react'

interface PanelProps {
  children: ReactNode
  className?: string
}

export function Panel({ children, className = '' }: PanelProps) {
  return (
    <section
      className={`rounded-2xl border border-[#E5E7EB] bg-white p-5 sm:p-6 ${className}`}
    >
      {children}
    </section>
  )
}
