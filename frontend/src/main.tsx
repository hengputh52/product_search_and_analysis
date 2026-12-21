import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import App from './App.tsx'
import { ChatProvider } from './context/ChatContext.tsx'
import { HealthProvider } from './context/HealthContext.tsx'
import './index.css'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <BrowserRouter>
      <HealthProvider>
        <ChatProvider>
          <App />
        </ChatProvider>
      </HealthProvider>
    </BrowserRouter>
  </StrictMode>
)
