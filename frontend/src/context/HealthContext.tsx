import { useCallback, useEffect, useState, type ReactNode } from 'react'
import { fetchHealth } from '../lib/api'
import type { HealthResponse } from '../types/api'
import { HealthContext } from './healthContextDef'

export function HealthProvider({ children }: { children: ReactNode }) {
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [isOnline, setIsOnline] = useState(true)
  const [isChecking, setIsChecking] = useState(true)

  const refreshHealth = useCallback(async () => {
    try {
      const data = await fetchHealth()
      setHealth(data)
      setIsOnline(data.status === 'ok')
    } catch {
      setIsOnline(false)
    } finally {
      setIsChecking(false)
    }
  }, [])

  useEffect(() => {
    void refreshHealth()
  }, [refreshHealth])

  useEffect(() => {
    const intervalMs = health?.dense_loading ? 5000 : 30000
    const timer = window.setInterval(() => {
      void refreshHealth()
    }, intervalMs)
    return () => window.clearInterval(timer)
  }, [health?.dense_loading, refreshHealth])

  return (
    <HealthContext.Provider value={{ health, isOnline, isChecking, refreshHealth }}>
      {children}
    </HealthContext.Provider>
  )
}
