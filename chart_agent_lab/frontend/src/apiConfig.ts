// Single runtime backend URL resolver for desktop (Electron), web, and iPhone (Capacitor).
// Priority: localStorage override -> VITE_API_URL -> window.location.origin.

const STORAGE_KEY = 'chart_lab_server_url'

export function normalizeBaseUrl(raw: string): string {
  const trimmed = (raw || '').trim()
  if (!trimmed) return ''
  return trimmed.replace(/\/+$/, '')
}

export function getSavedServerUrl(): string {
  try {
    return normalizeBaseUrl(localStorage.getItem(STORAGE_KEY) || '')
  } catch {
    return ''
  }
}

export function setSavedServerUrl(url: string): string {
  const cleaned = normalizeBaseUrl(url)
  try {
    if (cleaned) {
      localStorage.setItem(STORAGE_KEY, cleaned)
    } else {
      localStorage.removeItem(STORAGE_KEY)
    }
  } catch {
    // ignore storage errors in restricted contexts
  }
  return cleaned
}

export function getApiBase(): string {
  const saved = getSavedServerUrl()
  if (saved) return saved
  const envUrl = normalizeBaseUrl((import.meta.env.VITE_API_URL as string | undefined) || '')
  if (envUrl) return envUrl
  if (typeof window !== 'undefined' && window.location && window.location.origin.startsWith('http')) {
    return normalizeBaseUrl(window.location.origin)
  }
  return ''
}

export function apiUrl(path: string): string {
  const p = path.startsWith('/') ? path : `/${path}`
  const base = getApiBase()
  return base ? `${base}${p}` : p
}

export function wsUrl(path: string): string {
  const p = path.startsWith('/') ? path : `/${path}`
  const base = getApiBase() || (typeof window !== 'undefined' ? window.location.origin : 'http://127.0.0.1:8765')
  const proto = base.startsWith('https://') ? 'wss://' : 'ws://'
  const host = base.replace(/^https?:\/\//, '').replace(/\/+$/, '')
  return `${proto}${host}${p}`
}

export async function pingServerHealth(baseOverride?: string): Promise<{
  ok: boolean
  latencyMs: number
  version?: string
  error?: string
}> {
  const target = normalizeBaseUrl(baseOverride ?? getApiBase())
  const url = target ? `${target}/api/health` : '/api/health'
  const t0 = performance.now()
  try {
    const res = await fetch(url, { method: 'GET' })
    const latencyMs = Math.round(performance.now() - t0)
    if (!res.ok) {
      return { ok: false, latencyMs, error: `HTTP ${res.status}` }
    }
    const data = await res.json()
    return { ok: data?.status === 'ok', latencyMs, version: data?.version }
  } catch (err) {
    const latencyMs = Math.round(performance.now() - t0)
    return { ok: false, latencyMs, error: err instanceof Error ? err.message : 'Network error' }
  }
}
