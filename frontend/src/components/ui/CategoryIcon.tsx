import {
  BatteryCharging,
  Camera,
  Cpu,
  Gamepad2,
  Headphones,
  Keyboard,
  Laptop,
  Monitor,
  Printer,
  Smartphone,
  Speaker,
  Tablet,
  Tv,
  Watch,
} from 'lucide-react'

interface CategoryIconProps {
  category?: string | null
  className?: string
  strokeWidth?: number
}

export function CategoryIcon({
  category,
  className = 'h-6 w-6 text-[#9CA3AF]',
  strokeWidth = 1.5,
}: CategoryIconProps) {
  const key = (category ?? '').toLowerCase()
  if (key.includes('laptop') || key.includes('computer') || key.includes('apple')) {
    return <Laptop className={className} strokeWidth={strokeWidth} />
  }
  if (key.includes('phone') && !key.includes('head') && !key.includes('ear')) {
    return <Smartphone className={className} strokeWidth={strokeWidth} />
  }
  if (key.includes('tablet') || key.includes('reader')) {
    return <Tablet className={className} strokeWidth={strokeWidth} />
  }
  if (key.includes('headphone') || key.includes('earbud') || key.includes('earphone')) {
    return <Headphones className={className} strokeWidth={strokeWidth} />
  }
  if (key.includes('speaker') || key.includes('audio')) {
    return <Speaker className={className} strokeWidth={strokeWidth} />
  }
  if (key.includes('watch') || key.includes('wearable')) {
    return <Watch className={className} strokeWidth={strokeWidth} />
  }
  if (key.includes('tv')) {
    return <Tv className={className} strokeWidth={strokeWidth} />
  }
  if (key.includes('monitor')) {
    return <Monitor className={className} strokeWidth={strokeWidth} />
  }
  if (key.includes('keyboard')) {
    return <Keyboard className={className} strokeWidth={strokeWidth} />
  }
  if (key.includes('camera')) {
    return <Camera className={className} strokeWidth={strokeWidth} />
  }
  if (key.includes('gaming') || key.includes('handheld')) {
    return <Gamepad2 className={className} strokeWidth={strokeWidth} />
  }
  if (key.includes('printer')) {
    return <Printer className={className} strokeWidth={strokeWidth} />
  }
  if (key.includes('power') || key.includes('charger') || key.includes('cable')) {
    return <BatteryCharging className={className} strokeWidth={strokeWidth} />
  }
  return <Cpu className={className} strokeWidth={strokeWidth} />
}
