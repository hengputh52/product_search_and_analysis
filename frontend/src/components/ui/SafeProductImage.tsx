import { useState } from 'react'
import { CategoryIcon } from './CategoryIcon'

interface SafeProductImageProps {
  src?: string | null
  alt?: string | null
  category?: string | null
  className?: string
  paddingClassName?: string
  imgClassName?: string
}

export function SafeProductImage({
  src,
  alt,
  category,
  className = '',
  paddingClassName = 'p-4',
  imgClassName = '',
}: SafeProductImageProps) {
  const [failed, setFailed] = useState(false)
  const validSrc = src && /^https?:\/\//i.test(src) ? src : null

  if (!validSrc || failed) {
    return (
      <div
        className={`flex items-center justify-center bg-[#F5F5F7] ${paddingClassName} ${className}`}
      >
        <CategoryIcon category={category} className="h-9 w-9 text-[#9CA3AF]" strokeWidth={1.35} />
      </div>
    )
  }

  return (
    <div className={`flex items-center justify-center ${paddingClassName} ${className}`}>
      <img
        src={validSrc}
        alt={alt || 'Product image'}
        loading="lazy"
        onError={() => setFailed(true)}
        className={`h-full w-full object-contain transition-transform duration-300 ${imgClassName}`}
      />
    </div>
  )
}
