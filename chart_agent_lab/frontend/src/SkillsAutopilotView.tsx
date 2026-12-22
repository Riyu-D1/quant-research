import React, { useCallback, useEffect, useState } from 'react'
import { AutopilotPanel } from './AutopilotPanel'

export type SkillPackItem = {
  id: string
  name: string
  category: string
  description: string
  allowed_regimes: string[]
  min_confluence: number
  min_net_rr: number
  enabled: boolean
  pruned: boolean
  prune_reason: string
  live_trades: number
  live_win_rate: number
  live_expectancy_pct: number
  oos_expectancy_pct: number
  oos_sharpe_2x: number
  oos_win_rate: number
  oos_trades: number
  exit_template: {
    breakeven_r: number
    scale_out_r: number
    scale_out_fraction: number
    trailing_atr_mult: number
    exit_style: string
  }
}

type ProtectionsPayload = {
  blocked: boolean
  active_locks: { scope: string; lock_type: string; reason: string; remaining_sec: number }[]
  config: {
    stoploss_limit: number
    stoploss_window_min: number
    max_drawdown_lock_pct: number
    cooldown_min: number
    losing_streak_limit: number
  }
}

type Props = {
  apiBase: string
  symbol: string
  interval: string
  authHeaders: Record<string, string>
  onSkillsChanged?: () => void
}

export function SkillsAutopilotView({ apiBase, symbol, interval, authHeaders, onSkillsChanged }: Props) {
  const [skills, setSkills] = useState<SkillPackItem[]>([])
  const [protections, setProtections] = useState<ProtectionsPayload | null>(null)
  const [busyId, setBusyId] = useState<string | null>(null)
  const [err, setErr] = useState<string | null>(null)

  const refresh = useCallback(async () => {
    try {
      const [skRes, prRes] = await Promise.all([
        fetch(`${apiBase}/api/skills`),
        fetch(`${apiBase}/api/protections`),
      ])
      if (skRes.ok) {
        const d = await skRes.json()
        setSkills(d.skills || [])
      }
      if (prRes.ok) {
        setProtections(await prRes.json())
      }
      setErr(null)
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Failed to load skills')
    }
  }, [apiBase])

  useEffect(() => {
    refresh()
  }, [refresh])

  const toggleSkill = async (skill: SkillPackItem) => {
    setBusyId(skill.id)
    try {
      const res = await fetch(`${apiBase}/api/skills/${encodeURIComponent(skill.id)}/toggle`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...authHeaders },
        body: JSON.stringify({ enabled: !skill.enabled }),
      })
      if (!res.ok) throw new Error(`Toggle failed (${res.status})`)
      const d = await res.json()
      setSkills(d.skills || [])
      onSkillsChanged?.()
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Toggle failed')
    } finally {
      setBusyId(null)
    }
  }

  const resetLocks = async () => {
    try {
      const res = await fetch(`${apiBase}/api/protections/reset`, {
        method: 'POST',
        headers: authHeaders,
      })
      if (res.ok) setProtections(await res.json())
    } catch {
      // ignore
    }
  }

  return (
    <div className="view-scroll">
      <div className="view-header">
        <div>
          <h2 className="view-title">Autopilot &amp; Agent Skill Packs</h2>
          <p className="view-subtitle">
            Regime-disciplined playbooks with 5-factor confluence gating, 1.5R after-fee filter, fractional Kelly sizing, and Bayesian self-pruning.
          </p>
        </div>
      </div>

      {err && <div className="error-banner">{err}</div>}

      <section className="panel-section">
        <div className="view-header">
          <h3 className="view-title">Trading Skill Packs ({skills.length})</h3>
          <button className="btn btn-sm" onClick={refresh}>Refresh</button>
        </div>
        <div className="skills-grid">
          {skills.map(sk => (
            <div key={sk.id} className={`skill-card ${sk.pruned ? 'pruned' : ''}`}>
              <div className="skill-card-head">
                <span className="skill-name">{sk.name}</span>
                <button
                  className={`btn btn-sm ${sk.enabled ? 'btn-primary' : ''}`}
                  disabled={busyId === sk.id}
                  onClick={() => toggleSkill(sk)}
                >
                  {sk.enabled ? 'Enabled' : sk.pruned ? 'Re-enable' : 'Disabled'}
                </button>
              </div>
              <p className="skill-desc">{sk.description}</p>
              <div className="skill-pills">
                {sk.allowed_regimes.map(r => (
                  <span key={r} className="pill">{r}</span>
                ))}
                {sk.pruned && <span className="pill warn">Bayesian Pruned</span>}
              </div>
              {sk.pruned && sk.prune_reason && (
                <div className="warn-text" style={{ fontSize: '11px' }}>{sk.prune_reason}</div>
              )}
              <div className="stat-grid">
                <div className="stat-cell">
                  <span className="stat-label">OOS 2x Sharpe</span>
                  <span className={`stat-value tabular ${sk.oos_sharpe_2x >= 0 ? 'pos-text' : 'neg-text'}`}>
                    {sk.oos_trades > 0 ? sk.oos_sharpe_2x.toFixed(2) : '—'}
                  </span>
                </div>
                <div className="stat-cell">
                  <span className="stat-label">Live Expectancy</span>
                  <span className="stat-value tabular">
                    {sk.live_trades > 0 ? `${sk.live_expectancy_pct.toFixed(2)}% (${sk.live_trades})` : '0 trades'}
                  </span>
                </div>
              </div>
            </div>
          ))}
        </div>
      </section>

      <section className="panel-section">
        <div className="view-header">
          <div>
            <h3 className="view-title">Automated Risk Protections</h3>
            <p className="view-subtitle">
              Stoploss Guard ({protections?.config.stoploss_limit ?? 3} stops / {protections?.config.stoploss_window_min ?? 60}m) ·
              Max Drawdown Lock ({protections?.config.max_drawdown_lock_pct ?? 8}%) ·
              Cooldown ({protections?.config.cooldown_min ?? 5}m) ·
              Losing-Symbol Lock ({protections?.config.losing_streak_limit ?? 2} losses)
            </p>
          </div>
          <button className="btn btn-sm" onClick={resetLocks}>Clear Locks</button>
        </div>
        {!protections || protections.active_locks.length === 0 ? (
          <div className="muted-text">All protections green — no active symbol or global locks.</div>
        ) : (
          <div className="skill-pills">
            {protections.active_locks.map(lk => (
              <span key={lk.scope} className="pill loss">
                {lk.reason} ({Math.ceil(lk.remaining_sec / 60)}m left)
              </span>
            ))}
          </div>
        )}
      </section>

      <section className="panel-section">
        <AutopilotPanel symbol={symbol} interval={interval} />
      </section>
    </div>
  )
}
