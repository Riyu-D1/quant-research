import { useEffect, useState } from 'react'
import type { SandboxBacktestResult, SandboxPlot, SandboxTemplate } from './types'

const API = import.meta.env.VITE_API_URL ?? ''

type Props = {
  symbol: string
  interval: string
  feeBps: number
  slippageBps: number
  apiToken: string
  onPlotsChange: (plots: SandboxPlot[]) => void
}

export function StrategySandboxPanel({
  symbol,
  interval,
  feeBps,
  slippageBps,
  apiToken,
  onPlotsChange,
}: Props) {
  const [templates, setTemplates] = useState<SandboxTemplate[]>([])
  const [name, setName] = useState('VWAP + RSI Mean-Reversion')
  const [code, setCode] = useState(
    "v = vwap()\nr = rsi(close, 14)\nplot('VWAP', v, 'overlay', '#f59e0b')\nplot('RSI(14)', r, 'subpane', '#38bdf8')\nlong_entry = (close < v) & (r < 32)\nshort_entry = (close > v) & (r > 68)\nstop_atr_mult = 1.4\ntp_atr_mult = 2.0\nsize_pct = 0.25\n"
  )
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [plotInfo, setPlotInfo] = useState<string | null>(null)
  const [btResult, setBtResult] = useState<SandboxBacktestResult | null>(null)

  useEffect(() => {
    fetch(`${API}/api/sandbox/templates`)
      .then(r => (r.ok ? r.json() : null))
      .then((d: { templates?: SandboxTemplate[] } | null) => {
        if (d?.templates?.length) setTemplates(d.templates)
      })
      .catch(() => {})
  }, [])

  const authHeaders = (): Record<string, string> => {
    const h: Record<string, string> = { 'Content-Type': 'application/json' }
    if (apiToken) h.Authorization = `Bearer ${apiToken}`
    return h
  }

  const runPlot = async () => {
    setBusy(true)
    setError(null)
    try {
      const r = await fetch(`${API}/api/sandbox/run`, {
        method: 'POST',
        headers: authHeaders(),
        body: JSON.stringify({ code, symbol, interval }),
      })
      const data = await r.json()
      if (!r.ok) {
        setError(data.detail || `HTTP ${r.status}`)
        return
      }
      onPlotsChange(data.plots || [])
      setPlotInfo(
        `Plotted ${(data.plots || []).length} series · ${data.long_signals} long / ${data.short_signals} short signals`
      )
    } catch (e) {
      setError(String(e))
    } finally {
      setBusy(false)
    }
  }

  const runBacktest = async () => {
    setBusy(true)
    setError(null)
    try {
      const r = await fetch(`${API}/api/sandbox/backtest`, {
        method: 'POST',
        headers: authHeaders(),
        body: JSON.stringify({
          code,
          name,
          symbol,
          interval,
          fee_bps: feeBps,
          slippage_bps: slippageBps,
          n_splits: 3,
        }),
      })
      const data = await r.json()
      if (!r.ok) {
        setError(data.detail || `HTTP ${r.status}`)
        return
      }
      setBtResult(data)
      if (Array.isArray(data.plots)) {
        onPlotsChange(data.plots)
      }
    } catch (e) {
      setError(String(e))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="sandbox-panel" data-testid="strategy-sandbox-panel">
      <h4>Safe Strategy &amp; Indicator Sandbox (AST-Validated · Causal)</h4>
      <div className="template-chips">
        {templates.map(t => (
          <button
            key={t.id}
            type="button"
            className={`template-chip ${name === t.name ? 'active' : ''}`}
            onClick={() => {
              setName(t.name)
              setCode(t.code)
              setError(null)
            }}
            title={t.description}
          >
            {t.name}
          </button>
        ))}
      </div>

      <textarea
        className="sandbox-editor"
        rows={9}
        value={code}
        onChange={e => setCode(e.target.value)}
        spellCheck={false}
        aria-label="Strategy DSL Code"
      />

      <div className="sandbox-actions">
        <button type="button" onClick={runPlot} disabled={busy}>
          Plot Indicators
        </button>
        <button type="button" className="btn-primary-v6" onClick={runBacktest} disabled={busy}>
          {busy ? 'Running...' : '1-Click Walk-Forward Backtest'}
        </button>
        <button
          type="button"
          onClick={() => {
            onPlotsChange([])
            setPlotInfo(null)
          }}
        >
          Clear Plots
        </button>
      </div>

      {plotInfo && <div className="sandbox-info">{plotInfo}</div>}
      {error && <div className="sandbox-error">Blocked / Error: {error}</div>}

      {btResult && (
        <div className="sandbox-result" data-testid="sandbox-backtest-result">
          <div className="sandbox-result-head">
            <b>{btResult.name}</b>
            <span className={`badge badge-${btResult.badge.toLowerCase()}`}>{btResult.badge}</span>
          </div>
          <div className="sandbox-metrics-grid">
            <div>
              <span className="muted-tiny">OOS Return (1x)</span>
              <b className={btResult.oos_net_return_1x >= 0 ? 'pos' : 'neg'}>
                {(btResult.oos_net_return_1x * 100).toFixed(2)}%
              </b>
            </div>
            <div>
              <span className="muted-tiny">OOS Return (2x)</span>
              <b className={btResult.oos_net_return_2x >= 0 ? 'pos' : 'neg'}>
                {(btResult.oos_net_return_2x * 100).toFixed(2)}%
              </b>
            </div>
            <div>
              <span className="muted-tiny">Buy &amp; Hold</span>
              <b className={btResult.buy_and_hold_return >= 0 ? 'pos' : 'neg'}>
                {(btResult.buy_and_hold_return * 100).toFixed(2)}%
              </b>
            </div>
            <div>
              <span className="muted-tiny">Sharpe 1x / 2x</span>
              <b>
                {btResult.net_sharpe_1x.toFixed(2)} / {btResult.net_sharpe_2x.toFixed(2)}
              </b>
            </div>
            <div>
              <span className="muted-tiny">Deflated Sharpe</span>
              <b>{btResult.deflated_sharpe.toFixed(2)}</b>
            </div>
            <div>
              <span className="muted-tiny">MDD / Trades</span>
              <b>
                {(btResult.max_drawdown * 100).toFixed(1)}% · {btResult.trades_count} (
                {(btResult.win_rate * 100).toFixed(0)}% W)
              </b>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
