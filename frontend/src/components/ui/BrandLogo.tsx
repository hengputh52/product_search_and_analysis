interface BrandLogoProps {
  size?: 'sm' | 'md' | 'lg'
  showWordmark?: boolean
  className?: string
}

const iconSizes = {
  sm: 'h-6 w-6',
  md: 'h-8 w-8',
  lg: 'h-10 w-10',
}

const textSizes = {
  sm: 'text-sm',
  md: 'text-[16px]',
  lg: 'text-xl',
}

export function BrandLogo({
  size = 'md',
  showWordmark = true,
  className = '',
}: BrandLogoProps) {
  return (
    <span className={`inline-flex items-center gap-2.5 select-none ${className}`}>
      <svg
        viewBox="0 0 32 32"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        aria-hidden="true"
        className={`shrink-0 ${iconSizes[size]}`}
      >
        <rect width="32" height="32" rx="8" fill="#111315" />
        <rect
          x="8"
          y="8.5"
          width="16"
          height="11"
          rx="2"
          stroke="#FFFFFF"
          strokeWidth="2"
        />
        <path
          d="M13 14H19"
          stroke="#38BDF8"
          strokeWidth="2"
          strokeLinecap="round"
        />
        <path
          d="M5.5 23H26.5"
          stroke="#FFFFFF"
          strokeWidth="2.3"
          strokeLinecap="round"
        />
      </svg>

      {showWordmark && (
        <span
          className={`font-display font-semibold tracking-tight text-[#111315] ${textSizes[size]}`}
        >
          ilectronic
        </span>
      )}
    </span>
  )
}
