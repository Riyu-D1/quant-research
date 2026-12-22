import React from 'react'

export type DecisionPayload = {
  action: 'LONG' | 'SHORT' | 'NO TRADE' | string
  confidence_pct: number
  regime: string
  session: string
  why: string[]
  entry: number | null
  stop: number | null
  target: number | null
  invalidation?: string
  net_rr: number | null
  risk_pct: number
  size_qty: number
  size_notional: number
  active_skills: string[]
  selected_skill: {
    id: string
    name: string
    confluence_score: number
  } | null
  blocked_by: string | null
  swarm_summary: string
}

type Props = {
  decision: DecisionPayload | null
  loading: boolean
  error: string | null
  symbol: string
}

function fmtPx(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—'
  if (Math.abs(v) >= 1000) return v.toLocaleString(undefined, { maximumFractionDigits: 2 })
  if (Math.abs(v) >= 1) return v.toFixed(2)
  return v.toFixed(4)
}

export function DecisionCard({ decision, loading, error, symbol }: Props) {
  if (error) {
    return (
      <aside className="right-panel" aria-label="Trade Decision">
        <div className="error-banner">{error}</div>
      </aside>
    )
  }

  if (!decision) {
    return (
      <aside className="right-panel" aria-label="Trade Decision">
        <div className="decision-header">
          <div className="decision-action flat">{loading ? 'Evaluating…' : 'NO TRADE'}</div>
        </div>
        <div className="empty-state">Loading causal confluence and skill packs for {symbol}.</div>
      </aside>
    )
  }

  const actionCls =
    decision.action === 'LONG' ? 'long' : decision.action === 'SHORT' ? 'short' : 'flat'

  return (
    <aside className="right-panel" aria-label="Trade Decision" data-testid="decision-card">
      <div>
        <div className="decision-header">
          <div className={`decision-action ${actionCls}`} data-testid="decision-action">
            {decision.action}
          </div>
          <div className="decision-confidence tabular">
            {decision.confidence_pct > 0 ? `${decision.confidence_pct}% confidence` : 'Waiting'}
          </div>
        </div>
      </div>

      <div className="regime-line" data-testid="decision-regime">
        <span>{decision.regime}</span>
        <span className="muted-text">{decision.session} Session</span>
      </div>

      {decision.blocked_by && (
        <div className="error-banner">{decision.blocked_by}</div>
      )}

      <div>
        <h3 className="section-heading">Why</h3>
        <ul className="why-list" data-testid="decision-why">
          {(decision.why.length ? decision.why : ['No enabled skill pack triggered on the latest closed bar.']).map(
            (bullet, idx) => (
              <li key={idx}>{bullet}</li>
            )
          )}
        </ul>
      </div>

      <div>
        <h3 className="section-heading">Trade Plan (Paper Only)</h3>
        <div className="stat-grid">
          <div className="stat-cell">
            <span className="stat-label">Entry</span>
            <span className="stat-value tabular">{fmtPx(decision.entry)}</span>
          </div>
          <div className="stat-cell">
            <span className="stat-label">Stop</span>
            <span className="stat-value tabular neg-text">{fmtPx(decision.stop)}</span>
          </div>
          <div className="stat-cell">
            <span className="stat-label">Target</span>
            <span className="stat-value tabular pos-text">{fmtPx(decision.target)}</span>
          </div>
          <div className="stat-cell">
            <span className="stat-label">Net R:R</span>
            <span className="stat-value tabular">
              {decision.net_rr ? `${decision.net_rr.toFixed(2)}R` : '—'}
            </span>
          </div>
          <div className="stat-cell">
            <span className="stat-label">Risk</span>
            <span className="stat-value tabular">
              {decision.risk_pct > 0 ? `${decision.risk_pct.toFixed(2)}%` : '0.00%'}
            </span>
          </div>
          <div className="stat-cell">
            <span className="stat-label">Size</span>
            <span className="stat-value tabular">
              {decision.size_notional > 0 ? `$${decision.size_notional.toLocaleString()}` : '$0'}
            </span>
          </div>
        </div>
      </div>

      <div>
        <h3 className="section-heading">Active Skill Packs</h3>
        <div className="skill-pills">
          {decision.active_skills.length === 0 ? (
            <span className="pill warn">All skills paused</span>
          ) : (
            decision.active_skills.map(name => (
              <span
                key={name}
                className={`pill ${decision.selected_skill?.name === name ? 'active' : ''}`}
              >
                {name}
              </span>
            ))
          )}
        </div>
      </div>

      <div className="swarm-line" data-testid="decision-swarm-summary">
        {decision.swarm_summary}
      </div>
    </aside>
  )
}
