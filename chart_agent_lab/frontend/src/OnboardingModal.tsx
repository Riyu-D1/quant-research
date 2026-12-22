import React, { useEffect, useState } from 'react'

const API_BASE = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '')

interface Props {
  open: boolean
  onDismiss: () => void
  onOpenSettings: () => void
}

export const OnboardingModal: React.FC<Props> = ({ open, onDismiss, onOpenSettings }) => {
  const [info, setInfo] = useState<any>(null)

  useEffect(() => {
    if (!open) return
    fetch(`${API_BASE}/api/onboarding/status`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => d && setInfo(d))
      .catch(() => {})
  }, [open])

  if (!open) return null

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        background: 'rgba(2, 6, 23, 0.78)',
        zIndex: 10000,
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 16,
      }}
    >
      <div
        style={{
          width: 520,
          maxWidth: '95vw',
          background: '#0f172a',
          border: '1px solid #334155',
          borderRadius: 10,
          padding: 20,
          color: '#e2e8f0',
          fontSize: 13,
          display: 'flex',
          flexDirection: 'column',
          gap: 12,
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <strong style={{ fontSize: 16 }}>Welcome to Chart Agent Lab v8.0 (Paper Only)</strong>
          <span style={{ background: '#14532d', color: '#86efac', padding: '2px 8px', borderRadius: 99, fontSize: 10, fontWeight: 700 }}>
            ZERO API KEYS NEEDED
          </span>
        </div>
        <p style={{ margin: 0, color: '#94a3b8', fontSize: 12 }}>
          Everything is pre-configured with free public market feeds and causal algorithmic swarms. No paid API keys or real broker credentials are required.
        </p>

        <div style={{ background: '#1e293b', borderRadius: 6, padding: 10, display: 'flex', flexDirection: 'column', gap: 6 }}>
          <strong style={{ fontSize: 12 }}>Detected Free Data Feeds</strong>
          {(info?.free_feeds || [
            { id: 'binance', label: 'Crypto (Binance Vision + Coinbase)' },
            { id: 'yahoo', label: 'US Stocks & ETFs (Yahoo Finance)' },
            { id: 'fx', label: 'FX & Metals (Yahoo Finance)' },
          ]).map((f: any) => (
            <div key={f.id} style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12 }}>
              <span>{f.label}</span>
              <span style={{ color: '#4ade80', fontWeight: 600 }}>Ready (Free)</span>
            </div>
          ))}
        </div>

        <div style={{ background: '#1e293b', borderRadius: 6, padding: 10, fontSize: 12 }}>
          <strong>Local AI / Optional BYOK:</strong>{' '}
          {info?.ollama?.available ? (
            <span style={{ color: '#4ade80' }}>Ollama detected ({(info.ollama.models || []).length} local models ready)</span>
          ) : (
            <span style={{ color: '#94a3b8' }}>Algo Swarm active out of the box. Add optional OpenAI / Anthropic / OpenRouter / Groq / Ollama in Settings anytime.</span>
          )}
        </div>

        <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8, marginTop: 4 }}>
          <button
            onClick={() => {
              onDismiss()
              onOpenSettings()
            }}
            style={{ background: '#1e293b', color: '#e2e8f0', border: '1px solid #475569', borderRadius: 6, padding: '7px 12px', cursor: 'pointer', fontSize: 12 }}
          >
            Configure Optional Keys
          </button>
          <button
            onClick={onDismiss}
            style={{ background: '#2563eb', color: '#fff', border: 'none', borderRadius: 6, padding: '7px 14px', cursor: 'pointer', fontSize: 12, fontWeight: 600 }}
          >
            Start Paper Trading
          </button>
        </div>
      </div>
    </div>
  )
}
