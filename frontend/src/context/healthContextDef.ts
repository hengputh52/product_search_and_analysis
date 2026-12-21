import { createContext, useContext } from 'react'
import type { HealthResponse } from '../types/api'

export interface HealthContextValue {
  health: HealthResponse | null
  isOnline: boolean
  isChecking: boolean
  refreshHealth: () => Promise<void>
}

export const HealthContext = createContext<HealthContextValue | null>(null)

export function useHealth(): HealthContextValue {
  const ctx = useContext(HealthContext)
  if (!ctx) throw new Error('useHealth must be used inside HealthProvider')
  return ctx
}
