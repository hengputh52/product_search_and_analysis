import type { ReactNode } from 'react'

type BadgeVariant = 'neutral' | 'dark' | 'emerald' | 'warning' | 'danger' | 'info'

interface BadgeProps {
  variant?: BadgeVariant
  dot?: boolean
  className?: string
  children: ReactNode
}

const styles: Record<BadgeVariant, string> = {
  neutral: 'bg-[#F3F4F6] text-[#374151] border-[#E5E7EB]',
  dark: 'bg-[#111315] text-white border-[#111315]',
  emerald: 'bg-[#ECFDF5] text-[#047857] border-[#A7F3D0]',
  warning: 'bg-[#FFFBEB] text-[#B45309] border-[#FDE68A]',
  danger: 'bg-[#FEF2F2] text-[#B91C1C] border-[#FECACA]',
  info: 'bg-[#EFF6FF] text-[#1D4ED8] border-[#BFDBFE]',
}

const dotStyles: Record<BadgeVariant, string> = {
  neutral: 'bg-[#6B7280]',
  dark: 'bg-white',
  emerald: 'bg-[#10B981]',
  warning: 'bg-[#F59E0B]',
  danger: 'bg-[#EF4444]',
  info: 'bg-[#3B82F6]',
}

export function Badge({
  variant = 'neutral',
  dot = false,
  className = '',
  children,
}: BadgeProps) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${styles[variant]} ${className}`}
    >
      {dot && <span className={`h-1.5 w-1.5 rounded-full ${dotStyles[variant]}`} />}
      {children}
    </span>
  )
}
