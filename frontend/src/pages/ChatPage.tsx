import { useState } from 'react'
import { X } from 'lucide-react'
import { ChatWindow } from '../components/chat/ChatWindow'
import { ConversationSidebar } from '../components/chat/ConversationSidebar'

export function ChatPage() {
  const [desktopSidebarOpen, setDesktopSidebarOpen] = useState(true)
  const [mobileDrawerOpen, setMobileDrawerOpen] = useState(false)

  const handleToggleSidebar = () => {
    if (window.innerWidth < 1024) {
      setMobileDrawerOpen((prev) => !prev)
    } else {
      setDesktopSidebarOpen((prev) => !prev)
    }
  }

  return (
    <main className="relative flex h-[calc(100vh-4rem)] w-full overflow-hidden bg-white">
      {/* Desktop Collapsible Conversation History Rail */}
      {desktopSidebarOpen && (
        <aside className="hidden h-full w-76 shrink-0 border-r border-[#E5E7EB] lg:block">
          <ConversationSidebar />
        </aside>
      )}

      {/* Mobile Slide-Over Conversation History Drawer */}
      {mobileDrawerOpen && (
        <div
          className="fixed inset-0 z-50 flex bg-[#111315]/35 backdrop-blur-xs lg:hidden"
          onClick={() => setMobileDrawerOpen(false)}
        >
          <aside
            className="relative flex h-full w-80 max-w-[85vw] flex-col border-r border-[#E5E7EB] bg-[#FAFAFB] shadow-xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-[#E5E7EB] px-4 py-3">
              <span className="font-display text-sm font-semibold text-[#111315]">
                Conversation History
              </span>
              <button
                type="button"
                onClick={() => setMobileDrawerOpen(false)}
                aria-label="Close history"
                className="inline-flex h-8 w-8 cursor-pointer items-center justify-center rounded-lg text-[#6B7280] hover:bg-white hover:text-[#111315]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="min-h-0 flex-1">
              <ConversationSidebar onSelectComplete={() => setMobileDrawerOpen(false)} />
            </div>
          </aside>
        </div>
      )}

      {/* Main Chatbot + Recommended Products Workspace */}
      <ChatWindow
        sidebarOpen={desktopSidebarOpen}
        onToggleSidebar={handleToggleSidebar}
      />
    </main>
  )
}
