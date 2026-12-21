import { Link, NavLink } from 'react-router-dom'
import { BarChart3, MessageSquare } from 'lucide-react'
import { useHealth } from '../../context/healthContextDef'
import { BrandLogo } from '../ui/BrandLogo'

export function Navbar() {
  const { isOnline } = useHealth()

  const navLinkClass = ({ isActive }: { isActive: boolean }) =>
    `inline-flex items-center gap-1.5 rounded-xl px-3 py-2 text-sm font-medium transition-colors ${
      isActive
        ? 'bg-[#F3F4F6] text-[#111315]'
        : 'text-[#6B7280] hover:bg-[#F9FAFB] hover:text-[#111315]'
    }`

  return (
    <header className="sticky top-0 z-40 h-16 border-b border-[#E5E7EB] bg-white/90 backdrop-blur-md">
      <div className="mx-auto flex h-full max-w-[1600px] items-center justify-between gap-4 px-4 sm:px-6">
        <div className="flex items-center gap-6">
          <Link to="/" className="shrink-0 focus-visible:outline-none">
            <BrandLogo size="md" />
          </Link>

          <nav aria-label="Primary" className="flex items-center gap-1">
            <NavLink to="/" end className={navLinkClass}>
              <MessageSquare className="h-4 w-4" strokeWidth={1.75} />
              <span>Assistant</span>
            </NavLink>
            <NavLink to="/analysis" className={navLinkClass}>
              <BarChart3 className="h-4 w-4" strokeWidth={1.75} />
              <span>Analysis</span>
            </NavLink>
          </nav>
        </div>

        <span
          title={isOnline ? 'IR backend online' : 'IR backend offline'}
          className="inline-flex items-center gap-1.5 rounded-full border border-[#E5E7EB] bg-[#FAFAFB] px-2.5 py-1 text-[11px] font-medium text-[#4B5563]"
        >
          <span
            className={`h-1.5 w-1.5 rounded-full ${
              isOnline ? 'bg-[#10B981]' : 'bg-[#F59E0B]'
            }`}
          />
          {isOnline ? 'IR Online' : 'Offline'}
        </span>
      </div>
    </header>
  )
}
