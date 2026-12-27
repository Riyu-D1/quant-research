import React, { useCallback, useEffect, useState } from 'react'

import { getApiBase } from './apiConfig'
const API_BASE = getApiBase()

function authHeaders(): Record<string, string> {
  const tok = localStorage.getItem('chart_lab_api_token') || ''
  return tok ? { Authorization: `Bearer ${tok}` } : {}
}

interface GateResult {
  eligible: boolean
  reasons: string[]
  verdict: string
  sharpe_2x: number
  max_drawdown_pct: number
  max_drawdown_limit_pct: number
}

interface RankedCandidate {
  name: string
  preset_id: string
  kind?: string
  verdict: string
  sharpe_1x: number
  sharpe_2x: number
  max_drawdown_pct: number
  win_rate: number
  dsr: number
  trades: number
  oos_expected_slippage_bps: number
  gate: GateResult
}

interface PromotedSwarm {
  id: string
  name: string
  preset_id: string
  symbol: string
  interval: string
  verdict: string
  sharpe_1x: number
  sharpe_2x: number
  max_drawdown_pct: number
  win_rate: number
  dsr: number
  trades: number
  manual_override: boolean
  override_warning: string
  status: string
  promoted_at: number
}

interface DriftSnapshot {
  live_trades: number
  live_win_rate: number
  live_sharpe: number
  live_drawdown_pct: number
  live_avg_slippage_bps: number
  expected_win_rate: number
  expected_sharpe: number
  drift_score: number
  breached: boolean
  reasons: string[]
}

interface AutopilotDecision {
  id: number
  ts: number
  symbol: string
  interval: string
  action: string
  direction: string
  conviction_pct: number
  skip_reason: string
  source: string
}

interface AutopilotStatus {
  enabled: boolean
  paused: boolean
  pause_reason: string
  active_promotion: PromotedSwarm | null
  promoted_swarms: PromotedSwarm[]
  latest_drift: DriftSnapshot | null
  latest_decision?: AutopilotDecision | null
  decisions?: AutopilotDecision[]
  events: { id: number; ts: number; event_type: string; severity: string; message: string }[]
  poller?: { running: boolean; tracked_symbols: string[]; unwatched_symbols: string[]; ticks: number }
  runner?: { running: boolean; ticks: number; last_error: string | null; last_source: string | null; poll_sec: number }
}

interface RegimeSnapshot {
  features?: {
    regime?: string
    vol_regime?: string
    chop?: boolean
    htf_label?: string
    htf_alignment?: number
    adx?: number
    funding_rate?: number | null
    oi_change_pct?: number | null
    derivatives_available?: boolean
  }
  gate?: { blocked?: boolean; reason?: string }
  derivatives?: { available?: boolean; funding_rate?: number | null; open_interest?: number | null; oi_change_pct?: number | null; reason?: string }
}

interface Props {
  symbol: string
  interval: string
}

export const AutopilotPanel: React.FC<Props> = ({ symbol, interval }) => {
  const [status, setStatus] = useState<AutopilotStatus | null>(null)
  const [candidates, setCandidates] = useState<RankedCandidate[]>([])
  const [testedTarget, setTestedTarget] = useState<{ symbol: string; interval: string } | null>(null)
  const [running, setRunning] = useState(false)
  const [checkingDrift, setCheckingDrift] = useState(false)
  const [allowOverride, setAllowOverride] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [regime, setRegime] = useState<RegimeSnapshot | null>(null)

  const refresh = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/api/autopilot/status`, { headers: authHeaders() })
      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      setStatus(await res.json())
      setError(null)
    } catch (e: any) {
      setError(e?.message || 'Failed to load autopilot status')
    }
    try {
      const rg = await fetch(`${API_BASE}/api/regime/context?symbol=${encodeURIComponent(symbol)}&interval=${encodeURIComponent(interval)}`)
      if (rg.ok) setRegime(await rg.json())
    } catch {
      /* regime strip is optional */
    }
  }, [symbol, interval])

  useEffect(() => {
    refresh()
    const id = window.setInterval(refresh, 4000)
    return () => window.clearInterval(id)
  }, [refresh])

  // Clear stale tournament candidates whenever the chart symbol or timeframe changes
  useEffect(() => {
    if (testedTarget && (testedTarget.symbol !== symbol || testedTarget.interval !== interval)) {
      setCandidates([])
      setTestedTarget(null)
    }
  }, [symbol, interval, testedTarget])

  const runTournament = async () => {
    setRunning(true)
    setError(null)
    setNotice(null)
    const reqSymbol = symbol
    const reqInterval = interval
    try {
      const res = await fetch(`${API_BASE}/api/autopilot/run-tournament`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...authHeaders() },
        body: JSON.stringify({ symbol: reqSymbol, interval: reqInterval, source: 'auto', limit: 240, n_splits: 3 }),
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`)
      const targetSym = String(data.symbol || reqSymbol)
      const targetInt = String(data.interval || reqInterval)
      setCandidates(data.ranked_candidates || [])
      setTestedTarget({ symbol: targetSym, interval: targetInt })
      setNotice(`Ranked ${(data.ranked_candidates || []).length} candidates on ${targetSym} ${targetInt} (${data.source}).`)
    } catch (e: any) {
      setError(e?.message || 'Tournament run failed')
    } finally {
      setRunning(false)
    }
  }

  const promote = async (cand: RankedCandidate, override: boolean) => {
    setError(null)
    setNotice(null)
    const targetSym = testedTarget?.symbol || symbol
    const targetInt = testedTarget?.interval || interval
    try {
      const res = await fetch(`${API_BASE}/api/autopilot/promote`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...authHeaders() },
        body: JSON.stringify({ candidate: cand, symbol: targetSym, interval: targetInt, manual_override: override }),
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`)
      setStatus(data.status)
      setNotice(`Promoted ${cand.name} (${targetSym} ${targetInt}) to Live Paper Desk.`)
    } catch (e: any) {
      setError(e?.message || 'Promotion failed')
    }
  }

  const checkDrift = async () => {
    setCheckingDrift(true)
    setError(null)
    try {
      const res = await fetch(`${API_BASE}/api/autopilot/check-drift`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...authHeaders() },
        body: JSON.stringify({}),
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`)
      setStatus(data.status)
      setNotice(data.drift?.breached ? 'Drift threshold breached — Autopilot auto-paused!' : 'Live drift check passed.')
    } catch (e: any) {
      setError(e?.message || 'Drift check failed')
    } finally {
      setCheckingDrift(false)
    }
  }

  const togglePause = async () => {
    if (!status) return
    const endpoint = status.paused ? '/api/autopilot/resume' : '/api/autopilot/pause'
    const res = await fetch(`${API_BASE}${endpoint}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...authHeaders() },
      body: JSON.stringify({ reason: 'Paused manually from Autopilot tab' }),
    })
    if (res.ok) setStatus(await res.json())
  }

  const active = status?.active_promotion
  const drift = status?.latest_drift

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 10, fontSize: 12 }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
        <div>
          <strong style={{ color: '#e2e8f0' }}>Autonomous Paper-Trading Desk</strong>
          <span style={{ marginLeft: 8, color: '#94a3b8', fontSize: 11 }}>
            Purged Walk-Forward → Honesty Gate → Live Drift Monitor (Paper Only)
          </span>
        </div>
        <div style={{ display: 'flex', gap: 6 }}>
          <button
            onClick={runTournament}
            disabled={running}
            style={{ background: '#2563eb', color: '#fff', border: 'none', borderRadius: 4, padding: '4px 10px', cursor: 'pointer', fontSize: 11 }}
          >
            {running ? 'Running Tournament…' : `Run Tournament (${symbol} ${interval})`}
          </button>
          <button
            onClick={checkDrift}
            disabled={checkingDrift || !active}
            style={{ background: '#0f766e', color: '#fff', border: 'none', borderRadius: 4, padding: '4px 10px', cursor: 'pointer', fontSize: 11, opacity: active ? 1 : 0.5 }}
          >
            {checkingDrift ? 'Checking…' : 'Check Live Drift'}
          </button>
          {active && (
            <button
              onClick={togglePause}
              style={{
                background: status?.paused ? '#16a34a' : '#b45309',
                color: '#fff',
                border: 'none',
                borderRadius: 4,
                padding: '4px 10px',
                cursor: 'pointer',
                fontSize: 11,
              }}
            >
              {status?.paused ? 'Resume Autopilot' : 'Pause Autopilot'}
            </button>
          )}
        </div>
      </div>

      {error && <div style={{ background: '#7f1d1d', color: '#fecaca', padding: '6px 10px', borderRadius: 4 }}>{error}</div>}
      {regime?.features && (
        <div style={{ color: '#94a3b8', fontSize: 11 }}>
          Regime: <strong style={{ color: '#e2e8f0' }}>{regime.features.regime}</strong>
          {' · '}vol {regime.features.vol_regime}
          {' · '}HTF {regime.features.htf_label} ({(regime.features.htf_alignment ?? 0).toFixed(2)})
          {regime.features.chop ? ' · chop' : ''}
          {regime.derivatives?.available
            ? ` · funding ${((regime.derivatives.funding_rate ?? 0) * 100).toFixed(4)}% · OI Δ ${(regime.derivatives.oi_change_pct ?? 0).toFixed(2)}%`
            : ' · funding/OI unavailable'}
          {regime.gate?.blocked ? ` · ${regime.gate.reason}` : ''}
        </div>
      )}
      {notice && <div style={{ background: '#1e3a5f', color: '#bfdbfe', padding: '6px 10px', borderRadius: 4 }}>{notice}</div>}

      {/* Active Promoted Swarm Card */}
      <div style={{ background: '#0f172a', border: '1px solid #1e293b', borderRadius: 6, padding: 10 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
          <strong style={{ color: '#cbd5e1' }}>Active Paper Swarm</strong>
          {active ? (
            <span
              style={{
                padding: '2px 8px',
                borderRadius: 99,
                fontSize: 10,
                fontWeight: 700,
                background: status?.paused ? '#7f1d1d' : '#14532d',
                color: status?.paused ? '#fca5a5' : '#86efac',
              }}
            >
              {status?.paused ? 'PAUSED' : 'LIVE PAPER'}
            </span>
          ) : (
            <span style={{ color: '#64748b', fontSize: 11 }}>None promoted yet</span>
          )}
        </div>
        {active ? (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            <div style={{ display: 'flex', gap: 14, flexWrap: 'wrap', color: '#e2e8f0' }}>
              <span><strong>{active.name}</strong> ({active.symbol} {active.interval})</span>
              <span>Verdict: <strong>{active.verdict}</strong></span>
              <span>1x Sharpe: <strong>{active.sharpe_1x.toFixed(2)}</strong></span>
              <span>2x Sharpe: <strong>{active.sharpe_2x.toFixed(2)}</strong></span>
              <span>OOS Win Rate: <strong>{(active.win_rate * 100).toFixed(1)}%</strong></span>
              <span>Max DD: <strong>{active.max_drawdown_pct.toFixed(1)}%</strong></span>
            </div>
            {active.manual_override && (
              <div style={{ background: '#78350f', color: '#fde68a', padding: '4px 8px', borderRadius: 4, fontSize: 11 }}>
                WARNING: {active.override_warning}
              </div>
            )}
            {status?.paused && status.pause_reason && (
              <div style={{ background: '#7f1d1d', color: '#fecaca', padding: '4px 8px', borderRadius: 4, fontSize: 11 }}>
                Pause Reason: {status.pause_reason}
              </div>
            )}
            <div style={{ color: '#94a3b8', fontSize: 11 }}>
              Background runner: {status?.runner?.running ? 'ON' : 'OFF'}
              {status?.runner?.last_source ? ` · feed ${status.runner.last_source}` : ''}
              {status?.runner?.last_error ? ` · error ${status.runner.last_error}` : ''}
              {' · '}evaluates every closed bar even if this chart is closed
            </div>
            {status?.latest_decision && (
              <div style={{ background: '#1e293b', padding: '6px 8px', borderRadius: 4, fontSize: 11, color: '#e2e8f0' }}>
                Last bar: <strong>{status.latest_decision.action.toUpperCase()}</strong>
                {status.latest_decision.direction ? ` ${status.latest_decision.direction}` : ''}
                {status.latest_decision.conviction_pct ? ` · ${status.latest_decision.conviction_pct.toFixed(0)}% conviction` : ''}
                {status.latest_decision.skip_reason ? ` — ${status.latest_decision.skip_reason}` : ''}
              </div>
            )}
            {drift && (
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, minmax(110px, 1fr))', gap: 8, marginTop: 4 }}>
                <div style={{ background: '#1e293b', padding: 6, borderRadius: 4 }}>
                  <div style={{ color: '#94a3b8', fontSize: 10 }}>Live vs OOS Win Rate</div>
                  <div><strong>{(drift.live_win_rate * 100).toFixed(1)}%</strong> / {(drift.expected_win_rate * 100).toFixed(1)}%</div>
                </div>
                <div style={{ background: '#1e293b', padding: 6, borderRadius: 4 }}>
                  <div style={{ color: '#94a3b8', fontSize: 10 }}>Live vs OOS Sharpe</div>
                  <div><strong>{drift.live_sharpe.toFixed(2)}</strong> / {drift.expected_sharpe.toFixed(2)}</div>
                </div>
                <div style={{ background: '#1e293b', padding: 6, borderRadius: 4 }}>
                  <div style={{ color: '#94a3b8', fontSize: 10 }}>Live Drawdown</div>
                  <div style={{ color: drift.breached ? '#f87171' : '#86efac' }}><strong>{drift.live_drawdown_pct.toFixed(2)}%</strong></div>
                </div>
                <div style={{ background: '#1e293b', padding: 6, borderRadius: 4 }}>
                  <div style={{ color: '#94a3b8', fontSize: 10 }}>Drift Score</div>
                  <div style={{ color: drift.drift_score >= 50 ? '#fbbf24' : '#86efac' }}><strong>{drift.drift_score.toFixed(1)}</strong> / 100</div>
                </div>
              </div>
            )}
          </div>
        ) : (
          <div style={{ color: '#94a3b8' }}>
            Run a purged walk-forward Tournament above to rank swarms and promote a verified strategy.
          </div>
        )}
      </div>

      {/* Tournament Ranked Candidates */}
      {candidates.length > 0 && (
        <div style={{ background: '#0f172a', border: '1px solid #1e293b', borderRadius: 6, padding: 10 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
            <strong style={{ color: '#cbd5e1' }}>Tournament Candidates ({candidates.length})</strong>
            <label style={{ display: 'flex', alignItems: 'center', gap: 4, color: '#fbbf24', fontSize: 11, cursor: 'pointer' }}>
              <input type="checkbox" checked={allowOverride} onChange={(e) => setAllowOverride(e.target.checked)} />
              Allow paper-only manual override (with warning badge)
            </label>
          </div>
          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 11 }}>
              <thead>
                <tr style={{ color: '#94a3b8', borderBottom: '1px solid #1e293b', textAlign: 'left' }}>
                  <th style={{ padding: '4px 6px' }}>Strategy</th>
                  <th style={{ padding: '4px 6px' }}>Verdict</th>
                  <th style={{ padding: '4px 6px' }}>1x Sharpe</th>
                  <th style={{ padding: '4px 6px' }}>2x Sharpe</th>
                  <th style={{ padding: '4px 6px' }}>Max DD</th>
                  <th style={{ padding: '4px 6px' }}>Gate</th>
                  <th style={{ padding: '4px 6px' }}>Action</th>
                </tr>
              </thead>
              <tbody>
                {candidates.map((c) => (
                  <tr key={c.name} style={{ borderBottom: '1px solid #1e293b' }}>
                    <td style={{ padding: '4px 6px', fontWeight: 600 }}>{c.name}</td>
                    <td style={{ padding: '4px 6px', color: c.verdict === 'PASS' ? '#4ade80' : '#f87171' }}>{c.verdict}</td>
                    <td style={{ padding: '4px 6px' }}>{c.sharpe_1x.toFixed(2)}</td>
                    <td style={{ padding: '4px 6px' }}>{c.sharpe_2x.toFixed(2)}</td>
                    <td style={{ padding: '4px 6px' }}>{c.max_drawdown_pct.toFixed(1)}%</td>
                    <td style={{ padding: '4px 6px', color: c.gate.eligible ? '#4ade80' : '#fbbf24' }}>
                      {c.gate.eligible ? 'ELIGIBLE' : c.gate.reasons[0] || 'GATED'}
                    </td>
                    <td style={{ padding: '4px 6px' }}>
                      <button
                        onClick={() => promote(c, !c.gate.eligible)}
                        disabled={!c.gate.eligible && !allowOverride}
                        style={{
                          background: c.gate.eligible ? '#16a34a' : '#b45309',
                          color: '#fff',
                          border: 'none',
                          borderRadius: 4,
                          padding: '3px 8px',
                          cursor: c.gate.eligible || allowOverride ? 'pointer' : 'not-allowed',
                          opacity: c.gate.eligible || allowOverride ? 1 : 0.4,
                          fontSize: 10,
                        }}
                      >
                        {c.gate.eligible ? 'Promote' : 'Override (Paper)'}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {status && (status.decisions || []).length > 0 && (
        <div style={{ background: '#0f172a', border: '1px solid #1e293b', borderRadius: 6, padding: 8 }}>
          <strong style={{ color: '#94a3b8', fontSize: 11 }}>Bar-by-bar Autopilot decisions</strong>
          <div style={{ maxHeight: 160, overflowY: 'auto', marginTop: 4, display: 'flex', flexDirection: 'column', gap: 3 }}>
            {(status.decisions || []).slice(0, 12).map((d) => (
              <div key={d.id} style={{ fontSize: 11, color: d.action === 'trade' ? '#86efac' : d.action === 'error' ? '#fca5a5' : '#cbd5e1' }}>
                [{d.action}] {d.symbol} {d.interval}
                {d.direction ? ` ${d.direction}` : ''}
                {d.conviction_pct ? ` ${d.conviction_pct.toFixed(0)}%` : ''}
                {d.skip_reason ? ` — ${d.skip_reason}` : ''}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Recent Autopilot Events */}
      {status && status.events.length > 0 && (
        <div style={{ background: '#0f172a', border: '1px solid #1e293b', borderRadius: 6, padding: 8 }}>
          <strong style={{ color: '#94a3b8', fontSize: 11 }}>Autopilot Audit Log</strong>
          <div style={{ maxHeight: 110, overflowY: 'auto', marginTop: 4, display: 'flex', flexDirection: 'column', gap: 3 }}>
            {status.events.slice(0, 8).map((ev) => (
              <div key={ev.id} style={{ fontSize: 11, color: ev.severity === 'critical' ? '#fca5a5' : ev.severity === 'warning' ? '#fde68a' : '#cbd5e1' }}>
                [{ev.event_type}] {ev.message}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
