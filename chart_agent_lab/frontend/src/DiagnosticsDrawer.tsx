import React, { useCallback, useEffect, useState } from 'react'

const API_BASE = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '')

function authHeaders(): Record<string, string> {
  const tok = localStorage.getItem('chart_lab_api_token') || ''
  return tok ? { Authorization: `Bearer ${tok}` } : {}
}

interface Props {
  open: boolean
  onClose: () => void
}

export const DiagnosticsDrawer: React.FC<Props> = ({ open, onClose }) => {
  const [data, setData] = useState<any>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const load = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const res = await fetch(`${API_BASE}/api/diagnostics`, { headers: authHeaders() })
      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      setData(await res.json())
    } catch (e: any) {
      setError(e?.message || 'Failed to load diagnostics')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    if (open) load()
  }, [open, load])

  if (!open) return null

  const badge = (ok: boolean, label: string) => (
    <span
      style={{
        padding: '2px 7px',
        borderRadius: 99,
        fontSize: 10,
        fontWeight: 700,
        background: ok ? '#14532d' : '#78350f',
        color: ok ? '#86efac' : '#fde68a',
      }}
    >
      {label}
    </span>
  )

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        background: 'rgba(2, 6, 23, 0.72)',
        zIndex: 9999,
        display: 'flex',
        justifyContent: 'flex-end',
      }}
      onClick={onClose}
    >
      <div
        style={{
          width: 420,
          maxWidth: '94vw',
          height: '100%',
          background: '#0f172a',
          borderLeft: '1px solid #334155',
          padding: 16,
          overflowY: 'auto',
          color: '#e2e8f0',
          fontSize: 12,
          display: 'flex',
          flexDirection: 'column',
          gap: 12,
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <strong>System Diagnostics (v{data?.version || '8.0.0'})</strong>
          <div style={{ display: 'flex', gap: 6 }}>
            <button onClick={load} style={{ background: '#1e293b', color: '#e2e8f0', border: '1px solid #334155', borderRadius: 4, padding: '3px 8px', cursor: 'pointer', fontSize: 11 }}>
              {loading ? 'Refreshing…' : 'Refresh'}
            </button>
            <button onClick={onClose} style={{ background: '#334155', color: '#fff', border: 'none', borderRadius: 4, padding: '3px 8px', cursor: 'pointer', fontSize: 11 }}>
              Close
            </button>
          </div>
        </div>

        {error && <div style={{ background: '#7f1d1d', color: '#fecaca', padding: 8, borderRadius: 4 }}>{error}</div>}

        {data && (
          <>
            <div style={{ background: '#1e293b', padding: 10, borderRadius: 6 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
                <strong>Backend Health</strong>
                {badge(data.backend?.status === 'ok', data.backend?.status?.toUpperCase() || 'UNKNOWN')}
              </div>
              <div style={{ color: '#94a3b8', fontSize: 11 }}>
                Data Dir: <code>{data.backend?.data_dir}</code>
              </div>
              <div style={{ color: '#94a3b8', fontSize: 11 }}>
                Paper-Only Mode: <strong>{String(data.paper_only)}</strong> · Swarm Agents: <strong>{data.backend?.swarm_agents}</strong>
              </div>
            </div>

            <div style={{ background: '#1e293b', padding: 10, borderRadius: 6 }}>
              <strong style={{ display: 'block', marginBottom: 6 }}>SQLite Persistence</strong>
              {Object.entries(data.sqlite || {}).map(([name, info]: [string, any]) => (
                <div key={name} style={{ display: 'flex', justifyContent: 'space-between', padding: '2px 0', fontSize: 11 }}>
                  <span>{name}</span>
                  <span>
                    {badge(!!info.exists, info.exists ? `${(info.size_bytes / 1024).toFixed(1)} KB` : 'MISSING')}
                  </span>
                </div>
              ))}
            </div>

            <div style={{ background: '#1e293b', padding: 10, borderRadius: 6 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
                <strong>Background Price & Stop Poller</strong>
                {badge(!!data.price_poller?.running, data.price_poller?.running ? 'RUNNING' : 'IDLE')}
              </div>
              <div style={{ color: '#94a3b8', fontSize: 11 }}>
                Ticks: <strong>{data.price_poller?.ticks ?? 0}</strong> · Triggered Stops/Fills: <strong>{data.price_poller?.triggered_events_count ?? 0}</strong>
              </div>
              <div style={{ color: '#94a3b8', fontSize: 11 }}>
                Tracked: {(data.price_poller?.tracked_symbols || []).join(', ') || 'None'} · Unwatched: {(data.price_poller?.unwatched_symbols || []).join(', ') || 'None'}
              </div>
            </div>

            <div style={{ background: '#1e293b', padding: 10, borderRadius: 6 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
                <strong>Live WS Feed & Orderbook</strong>
                {badge((data.live_feed?.active_symbols || []).length > 0, (data.live_feed?.active_symbols || []).length > 0 ? 'CONNECTED' : 'STANDBY')}
              </div>
              <div style={{ color: '#94a3b8', fontSize: 11 }}>
                Latency: <strong>{data.live_feed?.latency_ms != null ? `${data.live_feed.latency_ms} ms` : 'N/A'}</strong> · Orderbook Depth: <strong>{data.live_feed?.orderbook_depth_ready ? 'Ready' : 'Standby'}</strong>
              </div>
            </div>

            <div style={{ background: '#1e293b', padding: 10, borderRadius: 6 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
                <strong>Local MCP Server</strong>
                {badge(data.mcp_server?.status === 'ready', `${data.mcp_server?.tools_count || 0} TOOLS`)}
              </div>
              <div style={{ color: '#94a3b8', fontSize: 11 }}>SSE Endpoint: <code>{data.mcp_server?.sse_endpoint}</code></div>
            </div>

            <div style={{ background: '#1e293b', padding: 10, borderRadius: 6 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
                <strong>Local Ollama Models</strong>
                {badge(!!data.ollama?.available, data.ollama?.available ? `${(data.ollama?.models || []).length} FOUND` : 'NOT RUNNING')}
              </div>
              <div style={{ color: '#94a3b8', fontSize: 11 }}>
                {(data.ollama?.models || []).length > 0 ? data.ollama.models.join(', ') : 'Optional — 100% free algo swarm runs without Ollama or API keys.'}
              </div>
            </div>

            <div style={{ background: '#1e293b', padding: 10, borderRadius: 6 }}>
              <strong style={{ display: 'block', marginBottom: 4 }}>Keyboard Shortcuts</strong>
              <div style={{ color: '#94a3b8', fontSize: 11, lineHeight: 1.7 }}>
                <code>Space</code> Replay Play/Pause · <code>→</code> Step +1 Bar<br />
                <code>1 / 2 / 4</code> Chart Grid Layout · <code>Cmd/Ctrl+K</code> Symbol Search<br />
                <code>Cmd/Ctrl+Shift+F</code> Flatten All (with confirmation)
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  )
}
