import { useEffect, useState } from 'react'
import type { Candle, EdgeAnalytics, Trade } from './types'

import { apiUrl } from './apiConfig'

type Props = {
  trades: Trade[]
  candles: Candle[]
  equityCurve: { time: number; equity: number }[]
  buyHoldCurve?: { time: number; equity: number }[]
  apiToken: string
}

export function EdgeAnalyticsPanel({ trades, candles, equityCurve, buyHoldCurve, apiToken }: Props) {
  const [data, setData] = useState<EdgeAnalytics | null>(null)

  useEffect(() => {
    const headers: Record<string, string> = { 'Content-Type': 'application/json' }
    if (apiToken) headers.Authorization = `Bearer ${apiToken}`
    fetch(apiUrl(`/api/analytics/edge`), {
      method: 'POST',
      headers,
      body: JSON.stringify({ trades, candles, equity_curve: equityCurve }),
    })
      .then(r => (r.ok ? r.json() : null))
      .then((res: EdgeAnalytics | null) => {
        if (res) setData(res)
      })
      .catch(() => {})
  }, [trades, candles, equityCurve, apiToken])

  if (!data) {
    return <div className="muted-tiny">Computing edge analytics...</div>
  }

  // Mini SVG polyline helpers for Equity vs Buy&Hold and Underwater Drawdown
  const eqPts = data.underwater
  const minEq = Math.min(...eqPts.map(p => p.equity), ...(buyHoldCurve || []).map(p => p.equity), 9500)
  const maxEq = Math.max(...eqPts.map(p => p.equity), ...(buyHoldCurve || []).map(p => p.equity), 10500)
  const eqSpan = Math.max(1, maxEq - minEq)
  const eqLine = eqPts
    .map((p, i) => {
      const x = (i / Math.max(1, eqPts.length - 1)) * 280
      const y = 58 - ((p.equity - minEq) / eqSpan) * 52
      return `${x.toFixed(1)},${y.toFixed(1)}`
    })
    .join(' ')

  const bhPts = buyHoldCurve || []
  const bhLine = bhPts
    .map((p, i) => {
      const x = (i / Math.max(1, bhPts.length - 1)) * 280
      const y = 58 - ((p.equity - minEq) / eqSpan) * 52
      return `${x.toFixed(1)},${y.toFixed(1)}`
    })
    .join(' ')

  const minDd = Math.min(...eqPts.map(p => p.drawdown_pct), -1)
  const ddArea =
    eqPts.length > 1
      ? `0,2 ` +
        eqPts
          .map((p, i) => {
            const x = (i / Math.max(1, eqPts.length - 1)) * 280
            const y = 2 + (Math.abs(p.drawdown_pct) / Math.max(1, Math.abs(minDd))) * 46
            return `${x.toFixed(1)},${y.toFixed(1)}`
          })
          .join(' ') +
        ` 280,2`
      : ''

  return (
    <div className="edge-analytics-panel" data-testid="edge-analytics-panel">
      <h4>Edge Analytics &amp; Underwater Drawdown</h4>
      <div className="edge-charts-box">
        <div className="muted-tiny">Equity vs Buy-and-Hold (dashed) · Max DD {data.max_drawdown_pct.toFixed(2)}%</div>
        <svg viewBox="0 0 280 62" className="edge-svg" preserveAspectRatio="none">
          {bhLine && <polyline fill="none" stroke="#94a3b8" strokeDasharray="3,3" strokeWidth="1.2" vectorEffect="non-scaling-stroke" points={bhLine} />}
          {eqLine && <polyline fill="none" stroke="#38bdf8" strokeWidth="1.8" vectorEffect="non-scaling-stroke" points={eqLine} />}
        </svg>
        <div className="muted-tiny">Underwater Drawdown (%)</div>
        <svg viewBox="0 0 280 52" className="edge-svg" preserveAspectRatio="none">
          {ddArea && <polygon fill="rgba(239,68,68,0.32)" stroke="#ef4444" strokeWidth="1.1" vectorEffect="non-scaling-stroke" points={ddArea} />}
        </svg>
      </div>

      <h5>Trading Session Heatmap (UTC)</h5>
      <div className="session-heatmap-grid">
        {data.session_heatmap.map(s => {
          const cls = s.trades === 0 ? 'hm-neutral' : s.net_pnl > 0 ? 'hm-pos' : 'hm-neg'
          return (
            <div key={s.label} className={`heatmap-cell ${cls}`}>
              <div className="hm-title">{s.label}</div>
              <div>
                <b>{(s.win_rate * 100).toFixed(0)}% W</b> · {s.trades}t
              </div>
              <div className="muted-tiny">
                Exp {s.expectancy >= 0 ? '+' : ''}
                {s.expectancy.toFixed(2)} · Net {s.net_pnl >= 0 ? '+' : ''}
                {s.net_pnl.toFixed(2)}
              </div>
            </div>
          )
        })}
      </div>

      <h5>Pattern PnL Attribution (After Fees)</h5>
      <div className="attr-list">
        {data.pattern_attribution.slice(0, 8).map(p => (
          <div key={p.label} className="attr-row">
            <span>
              <b>{p.label}</b> <span className="muted-tiny">({p.trades}t · {(p.win_rate * 100).toFixed(0)}%W)</span>
            </span>
            <span className={p.net_pnl >= 0 ? 'pos' : 'neg'}>
              {p.net_pnl >= 0 ? '+' : ''}
              {p.net_pnl.toFixed(2)}
            </span>
          </div>
        ))}
        {data.pattern_attribution.length === 0 && (
          <div className="muted-tiny">No closed trades yet for attribution.</div>
        )}
      </div>

      <h5>Session × Volatility Regime Breakdown (v7)</h5>
      <div className="attr-list">
        {(data.session_regime_breakdown || []).map(row => (
          <div key={row.bucket_key} className="attr-row">
            <span>
              <b>{row.session}</b> · {row.regime}{' '}
              <span className="muted-tiny">
                ({row.trades}t · {(row.win_rate * 100).toFixed(0)}%W · PF {row.profit_factor.toFixed(2)})
              </span>
            </span>
            <span className={row.total_pnl >= 0 ? 'pos' : 'neg'}>
              {row.total_pnl >= 0 ? '+' : ''}
              {row.total_pnl.toFixed(2)}
            </span>
          </div>
        ))}
        {(!data.session_regime_breakdown || data.session_regime_breakdown.length === 0) && (
          <div className="muted-tiny">No session × regime trades recorded yet.</div>
        )}
      </div>
    </div>
  )
}
