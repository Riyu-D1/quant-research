import React, { useState } from 'react'

type BenchmarkRow = {
  id: string
  name: string
  oos_net_return: number
  net_sharpe_1x: number
  stress_sharpe_2x: number
  max_drawdown: number
  win_rate: number
  profit_factor: number | null
  trade_count: number
  deflated_sharpe: number
  badge: string
}

type Props = {
  apiBase: string
  symbol: string
  interval: string
  authHeaders: Record<string, string>
}

export function V9BenchmarkPanel({ apiBase, symbol, interval, authHeaders }: Props) {
  const [rows, setRows] = useState<BenchmarkRow[]>([])
  const [meta, setMeta] = useState<{ bars: number; source: string } | null>(null)
  const [running, setRunning] = useState(false)
  const [err, setErr] = useState<string | null>(null)

  const runBenchmark = async () => {
    setRunning(true)
    setErr(null)
    try {
      const res = await fetch(`${apiBase}/api/tournament/v9-benchmark`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...authHeaders },
        body: JSON.stringify({ symbol, interval, limit: 360, fee_bps: 4.0, slippage_bps: 3.0, n_folds: 3 }),
      })
      if (!res.ok) throw new Error(`Benchmark failed (${res.status})`)
      const data = await res.json()
      setRows(data.comparison || [])
      setMeta({ bars: data.total_bars || 0, source: data.source || 'market' })
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Benchmark error')
    } finally {
      setRunning(false)
    }
  }

  return (
    <section className="panel-section">
      <div className="view-header">
        <div>
          <h3 className="view-title">Honest Out-of-Sample Benchmark (v9 vs v8 vs Buy-and-Hold)</h3>
          <p className="view-subtitle">
            Purged walk-forward + 2x cost stress + Deflated Sharpe Ratio on sealed historical windows ({symbol} · {interval}).
          </p>
        </div>
        <button className="btn btn-primary" disabled={running} onClick={runBenchmark}>
          {running ? 'Running OOS Benchmark…' : 'Run v9 vs v8 Benchmark'}
        </button>
      </div>

      {err && <div className="error-banner">{err}</div>}

      {rows.length === 0 ? (
        <div className="empty-state">
          Run the benchmark to compare v9 Skills + Confluence + Sizing against v8 Baseline Swarm and Buy-and-Hold on the exact same purged OOS folds.
        </div>
      ) : (
        <div style={{ overflowX: 'auto' }}>
          {meta && (
            <div className="muted-text" style={{ marginBottom: '8px', fontSize: '12px' }}>
              Evaluated on {meta.bars} bars ({meta.source}) · 3 purged folds · 4 bps fee + 3 bps slippage (1x and 2x).
            </div>
          )}
          <table className="data-table">
            <thead>
              <tr>
                <th>Strategy</th>
                <th>OOS Net Return</th>
                <th>1x Sharpe</th>
                <th>2x-Cost Sharpe</th>
                <th>Max Drawdown</th>
                <th>Win Rate</th>
                <th>Profit Factor</th>
                <th>Trades</th>
                <th>DSR</th>
                <th>Verdict</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(r => (
                <tr key={r.id}>
                  <td>{r.name}</td>
                  <td className={`tabular ${r.oos_net_return >= 0 ? 'pos-text' : 'neg-text'}`}>
                    {(r.oos_net_return * 100).toFixed(2)}%
                  </td>
                  <td className="tabular">{r.net_sharpe_1x.toFixed(2)}</td>
                  <td className={`tabular ${r.stress_sharpe_2x >= 0 ? 'pos-text' : 'neg-text'}`}>
                    {r.stress_sharpe_2x.toFixed(2)}
                  </td>
                  <td className="tabular neg-text">{(r.max_drawdown * 100).toFixed(2)}%</td>
                  <td className="tabular">{(r.win_rate * 100).toFixed(1)}%</td>
                  <td className="tabular">{r.profit_factor !== null ? r.profit_factor.toFixed(2) : '—'}</td>
                  <td className="tabular">{r.trade_count}</td>
                  <td className="tabular">{r.deflated_sharpe.toFixed(2)}</td>
                  <td>
                    <span
                      className={`pill ${
                        r.badge === 'PASS' ? 'profit' : r.badge === 'BORDERLINE' ? 'warn' : 'loss'
                      }`}
                    >
                      {r.badge}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
