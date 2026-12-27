import React, { useState } from 'react'
import { apiUrl } from './apiConfig'
import { TournamentResult, TournamentTrade } from './types'

type Props = {
  symbol: string
  interval: string
  feeBps: number
  slippageBps: number
  apiToken: string
  onInspectTrade?: (agent: string, trade: TournamentTrade, tournamentRunId?: string) => void
}

export function TournamentPanel({ symbol, interval, feeBps, slippageBps, apiToken, onInspectTrade }: Props) {
  const [bars, setBars] = useState(600)
  const [nSplits, setNSplits] = useState(3)
  const [purgeBars, setPurgeBars] = useState(12)
  const [source, setSource] = useState<'auto' | 'synthetic'>('auto')
  const [compareModelsText, setCompareModelsText] = useState('')
  const [running, setRunning] = useState(false)
  const [exporting, setExporting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<TournamentResult | null>(null)
  const [exportInfo, setExportInfo] = useState<{
    sft_path: string
    dpo_path: string
    sft_rows: number
    dpo_rows: number
  } | null>(null)

  const headers = (): Record<string, string> => {
    const h: Record<string, string> = { 'Content-Type': 'application/json' }
    if (apiToken) h.Authorization = `Bearer ${apiToken}`
    return h
  }

  const runTournament = async () => {
    setRunning(true)
    setError(null)
    setExportInfo(null)
    try {
      const compareModels = compareModelsText
        .split(',')
        .map(s => s.trim())
        .filter(Boolean)
      const res = await fetch(apiUrl('/api/tournament/run'), {
        method: 'POST',
        headers: headers(),
        body: JSON.stringify({
          symbol,
          interval,
          bars,
          source,
          fee_bps: feeBps,
          slippage_bps: slippageBps,
          n_splits: nSplits,
          purge_bars: purgeBars,
          compare_models: compareModels.length ? compareModels : undefined,
        }),
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({}))
        throw new Error(err.detail || `HTTP ${res.status}`)
      }
      const data: TournamentResult = await res.json()
      setResult(data)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Tournament failed')
    } finally {
      setRunning(false)
    }
  }

  const handleExport = async () => {
    setExporting(true)
    setError(null)
    try {
      const res = await fetch(apiUrl('/api/tournament/export'), {
        method: 'POST',
        headers: headers(),
        body: JSON.stringify({
          run_id: result?.run_id,
          prefix: `${result?.symbol || symbol}_${result?.interval || interval}_winners`,
        }),
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({}))
        throw new Error(err.detail || `HTTP ${res.status}`)
      }
      const data = await res.json()
      setExportInfo(data)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Export failed')
    } finally {
      setExporting(false)
    }
  }

  return (
    <div className="tournament-panel">
      <div className="tournament-head">
        <strong>Purged Walk-Forward Swarm Tournament</strong>
        <span className="muted-tiny">Zero-lookahead OOS benchmark (1x &amp; 2x costs + DSR) · includes HTF/funding, vol-breakout, and EMA-pullback rule strategies</span>
      </div>

      <div className="tournament-controls">
        <label>
          Bars
          <select value={bars} onChange={e => setBars(Number(e.target.value))}>
            <option value={300}>300</option>
            <option value={600}>600</option>
            <option value={1000}>1,000</option>
            <option value={2000}>2,000</option>
          </select>
        </label>
        <label>
          Folds
          <select value={nSplits} onChange={e => setNSplits(Number(e.target.value))}>
            <option value={2}>2</option>
            <option value={3}>3</option>
            <option value={4}>4</option>
          </select>
        </label>
        <label>
          Purge
          <input
            type="number"
            min={2}
            max={40}
            value={purgeBars}
            onChange={e => setPurgeBars(Number(e.target.value))}
          />
        </label>
        <label>
          Data
          <select value={source} onChange={e => setSource(e.target.value as 'auto' | 'synthetic')}>
            <option value="auto">Binance REST</option>
            <option value="synthetic">Synthetic</option>
          </select>
        </label>
      </div>

      <label className="tournament-model-compare">
        <span className="muted-tiny">Optional Model Comparison (comma-separated local Ollama models vs base LLM &amp; swarms)</span>
        <input
          type="text"
          placeholder="e.g. chart-agent-v5, qwen2.5:3b"
          value={compareModelsText}
          onChange={e => setCompareModelsText(e.target.value)}
        />
      </label>

      <div className="tournament-actions">
        <button className="btn-primary" onClick={runTournament} disabled={running}>
          {running ? 'Running Purged Splits...' : `Run Tournament (${symbol} ${interval})`}
        </button>
        {result && (
          <button className="btn-secondary" onClick={handleExport} disabled={exporting}>
            {exporting ? 'Exporting...' : 'Export Winning Trajectories (JSONL)'}
          </button>
        )}
      </div>

      {error && <div className="tournament-err">{error}</div>}

      {exportInfo && (
        <div className="tournament-export-ok">
          <div>
            Exported <strong>{exportInfo.sft_rows}</strong> SFT + <strong>{exportInfo.dpo_rows}</strong> DPO OOS trajectories:
          </div>
          <code className="export-path">{exportInfo.sft_path}</code>
          <code className="export-path">{exportInfo.dpo_path}</code>
        </div>
      )}

      {result && (
        <>
          <div className="tournament-summary">
            <span className="badge-pill pass">PASS {result.summary.pass_count}</span>
            <span className="badge-pill borderline">BORDERLINE {result.summary.borderline_count}</span>
            <span className="badge-pill kill">KILL {result.summary.kill_count}</span>
            <span className="muted-tiny">
              {result.total_bars} bars ({result.source}) · {result.splits.length} folds · {result.n_configs_tested} configs · {result.summary.profitable_oos_trajectories} winning OOS trades
            </span>
          </div>

          <div className="tournament-table-wrap">
            <table className="tournament-table">
              <thead>
                <tr>
                  <th>Config</th>
                  <th>Verdict</th>
                  <th>1x Sh</th>
                  <th>2x Sh</th>
                  <th>DSR</th>
                  <th>OOS Ret</th>
                  <th>MDD</th>
                  <th>Win%</th>
                  <th>Trd</th>
                </tr>
              </thead>
              <tbody>
                {result.leaderboard.map(row => (
                  <tr key={row.id} title={row.badge_reason}>
                    <td>
                      <div className="t-name">{row.name}</div>
                      <div className="muted-tiny">{row.kind.replace('_', ' ')}</div>
                    </td>
                    <td>
                      <span className={`badge-pill ${row.badge.toLowerCase()}`}>{row.badge}</span>
                    </td>
                    <td>{row.net_sharpe_1x.toFixed(2)}</td>
                    <td className={row.stress_sharpe_2x > 0 ? 'pos' : 'neg'}>
                      {row.stress_sharpe_2x.toFixed(2)}
                    </td>
                    <td>{row.deflated_sharpe.toFixed(2)}</td>
                    <td className={row.oos_net_return >= 0 ? 'pos' : 'neg'}>
                      {(row.oos_net_return * 100).toFixed(2)}%
                    </td>
                    <td className="neg">{(row.max_drawdown * 100).toFixed(1)}%</td>
                    <td>{(row.win_rate * 100).toFixed(0)}%</td>
                    <td>{row.trade_count}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {result.oos_trades && result.oos_trades.length > 0 && onInspectTrade && (
            <div className="oos-trades-list">
              <div className="muted-tiny" style={{ marginBottom: 4 }}>
                Sample OOS Closed Trades (click to open Trade Autopsy)
              </div>
              {result.oos_trades.slice(0, 8).map((t, idx) => (
                <button
                  key={`oost-${idx}`}
                  type="button"
                  className="trade-click-row"
                  onClick={() => onInspectTrade(t.agent, t, result?.run_id)}
                >
                  <span>
                    <b>{t.agent}</b> · {t.side.toUpperCase()} #{t.opened_index + 1}→{(t.closed_index ?? t.opened_index) + 1}
                  </span>
                  <span className={t.pnl >= 0 ? 'pos' : 'neg'}>
                    {t.pnl >= 0 ? '+' : ''}${(t.pnl ?? 0).toFixed(2)} ({(t.pnl_pct * 100).toFixed(2)}%)
                  </span>
                </button>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  )
}
