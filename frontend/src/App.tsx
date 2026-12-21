import { Navigate, Route, Routes } from 'react-router-dom'
import { Navbar } from './components/layout/Navbar'
import { OfflineBanner } from './components/ui/OfflineBanner'
import { AnalysisPage } from './pages/AnalysisPage'
import { ChatPage } from './pages/ChatPage'

export default function App() {
  return (
    <div className="min-h-screen bg-white text-[#111315]">
      <OfflineBanner />
      <Navbar />

      <Routes>
        <Route path="/" element={<ChatPage />} />
        <Route path="/analysis" element={<AnalysisPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </div>
  )
}
