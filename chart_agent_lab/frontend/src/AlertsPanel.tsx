import { useCallback, useEffect, useState } from 'react'
import type { AlertEvent, AlertRule } from './types'

const API = import.meta.env.VITE_API_URL ?? ''

type Props = {
  symbol: string
  currentPrice: number
  apiToken: string
}

export function AlertsPanel({ symbol, currentPrice, apiToken }: Props) {
  const [rules, setRules] = useState<AlertRule[]>([])
  const [events, setEvents] = useState<AlertEvent[]>([])
  const [kind, setKind] = useState<'price_cross' | 'pattern' | 'consensus'>('price_cross')
  const [level, setLevel] = useState<string>(currentPrice > 0 ? String(Math.round(currentPrice * 100) / 100) : '100')
  const [direction, setDirection] = useState<'above' | 'below'>('above')
  const [patternName, setPatternName] = useState('bullish_cvd_divergence')
  const [minConviction, setMinConviction] = useState('0.70')
  const [side, setSide] = useState<'any' | 'long' | 'short'>('any')
  const [msg, setMsg] = useState<string | null>(null)

  const headers = useCallback((): Record<string, string> => {
    const h: Record<string, string> = { 'Content-Type': 'application/json' }
    if (apiToken) h.Authorization = `Bearer ${apiToken}`
    return h
  }, [apiToken])

  const load = useCallback(() => {
    fetch(`${API}/api/alerts`, { headers: headers() })
      .then(r => (r.ok ? r.json() : null))
      .then((d: { rules?: AlertRule[]; events?: AlertEvent[] } | null) => {
        if (!d) return
        setRules(d.rules || [])
        setEvents(d.events || [])
      })
      .catch(() => {})
  }, [headers])

  useEffect(() => {
    load()
  }, [load])

  useEffect(() => {
    if (currentPrice > 0) {
      setLevel(String(Math.round(currentPrice * 100) / 100))
    }
  }, [symbol, currentPrice])

  const addAlert = async () => {
    setMsg(null)
    const config =
      kind === 'price_cross'
        ? { level: Number(level), direction }
        : kind === 'pattern'
          ? { pattern_name: patternName }
          : { min_conviction: Number(minConviction), side }
    const r = await fetch(`${API}/api/alerts`, {
      method: 'POST',
      headers: headers(),
      body: JSON.stringify({ kind, symbol, config, cooldown_sec: 60 }),
    })
    const data = await r.json()
    if (!r.ok) {
      setMsg(data.detail || `HTTP ${r.status}`)
      return
    }
    setRules(data.rules || [])
    setMsg(`Alert added for ${symbol}`)
  }

  const removeAlert = async (id: string) => {
    const r = await fetch(`${API}/api/alerts/${encodeURIComponent(id)}`, {
      method: 'DELETE',
      headers: headers(),
    })
    if (r.ok) {
      const data = await r.json()
      setRules(data.rules || [])
    }
  }

  return (
    <div className="alerts-panel" data-testid="alerts-panel">
      <h4>Real-Time Price, Pattern &amp; Swarm Alerts ({symbol})</h4>
      <div className="alert-form">
        <select value={kind} onChange={e => setKind(e.target.value as 'price_cross' | 'pattern' | 'consensus')}>
          <option value="price_cross">Price Level Cross</option>
          <option value="pattern">Pattern / Orderflow Signal</option>
          <option value="consensus">Swarm Consensus Conviction</option>
        </select>

        {kind === 'price_cross' && (
          <div className="alert-inline">
            <select value={direction} onChange={e => setDirection(e.target.value as 'above' | 'below')}>
              <option value="above">Crosses Above</option>
              <option value="below">Crosses Below</option>
            </select>
            <input type="number" step="any" value={level} onChange={e => setLevel(e.target.value)} />
          </div>
        )}

        {kind === 'pattern' && (
          <input
            type="text"
            value={patternName}
            onChange={e => setPatternName(e.target.value)}
            placeholder="e.g. liquidity_sweep, bullish_cvd_divergence"
          />
        )}

        {kind === 'consensus' && (
          <div className="alert-inline">
            <select value={side} onChange={e => setSide(e.target.value as 'any' | 'long' | 'short')}>
              <option value="any">Any Side</option>
              <option value="long">Long Only</option>
              <option value="short">Short Only</option>
            </select>
            <input
              type="number"
              step="0.05"
              min="0.1"
              max="1"
              value={minConviction}
              onChange={e => setMinConviction(e.target.value)}
            />
          </div>
        )}

        <button type="button" className="btn-primary-v6" onClick={addAlert}>
          + Add Alert Rule
        </button>
        {msg && <div className="muted-tiny">{msg}</div>}
      </div>

      <h5>Active Rules ({rules.length})</h5>
      <div className="alert-list">
        {rules.map(r => (
          <div key={r.id} className="alert-rule-row">
            <span>
              <b>{r.symbol}</b> · {r.kind} ·{' '}
              <span className="muted-tiny">{JSON.stringify(r.config)}</span>
            </span>
            <button type="button" onClick={() => removeAlert(r.id)}>
              ✕
            </button>
          </div>
        ))}
        {rules.length === 0 && <div className="muted-tiny">No alert rules configured yet.</div>}
      </div>

      <h5>Recent Triggered Alerts ({events.length})</h5>
      <div className="alert-list">
        {events.slice(0, 10).map(ev => (
          <div key={ev.id} className="alert-event-row">
            <b>{ev.title}</b>
            <div className="muted-tiny">{ev.message}</div>
          </div>
        ))}
        {events.length === 0 && <div className="muted-tiny">No alerts triggered yet.</div>}
      </div>
    </div>
  )
}
