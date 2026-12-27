import React, { useEffect, useState } from 'react'

import { apiUrl } from './apiConfig'

type RegimeSnapshot = {
  features?: {
    regime?: string
    vol_regime?: string
    chop?: boolean
    htf_label?: string
    htf_alignment?: number
  }
  gate?: { blocked?: boolean; reason?: string }
  derivatives?: {
    available?: boolean
    funding_rate?: number | null
    oi_change_pct?: number | null
  }
  rule_strategies?: { id: string; name: string; horizon?: string }[]
}

export function RegimeStrip({
  symbol,
  interval,
  showStrategies = false,
}: {
  symbol: string
  interval: string
  showStrategies?: boolean
}) {
  const [regime, setRegime] = useState<RegimeSnapshot | null>(null)

  useEffect(() => {
    let cancelled = false
    const load = async () => {
      try {
        const res = await fetch(
          apiUrl(`/api/regime/context?symbol=${encodeURIComponent(symbol)}&interval=${encodeURIComponent(interval)}`),
        )
        if (!res.ok) return
        const body = (await res.json()) as RegimeSnapshot
        if (!cancelled) setRegime(body)
      } catch {
        /* optional context strip */
      }
    }
    load()
    const id = window.setInterval(load, 15000)
    return () => {
      cancelled = true
      window.clearInterval(id)
    }
  }, [symbol, interval])

  if (!regime?.features) return null
  const funding = regime.derivatives?.available
    ? `funding ${((regime.derivatives.funding_rate ?? 0) * 100).toFixed(4)}% · OI Δ ${(regime.derivatives.oi_change_pct ?? 0).toFixed(2)}%`
    : 'funding/OI unavailable'

  return (
    <div className="muted-tiny" style={{ marginBottom: 8 }}>
      Regime: <strong>{regime.features.regime}</strong>
      {' · '}vol {regime.features.vol_regime}
      {' · '}HTF {regime.features.htf_label} ({(regime.features.htf_alignment ?? 0).toFixed(2)})
      {regime.features.chop ? ' · chop' : ''}
      {' · '}
      {funding}
      {regime.gate?.blocked ? ` · ${regime.gate.reason}` : ''}
      {showStrategies && (regime.rule_strategies || []).length > 0 && (
        <div>
          Slower-horizon candidates:{' '}
          {(regime.rule_strategies || []).map((s) => `${s.name} (${s.horizon || 'HTF'})`).join(' · ')}
        </div>
      )}
    </div>
  )
}
