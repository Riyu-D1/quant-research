import React from 'react'
import { AGENT_COLORS, AgentResult } from './types'

type Props = {
  agents: Record<string, AgentResult>
  selected: Record<string, boolean>
  cursor: number
}

export function EquityChart({ agents, selected, cursor }: Props) {
  const entries = Object.entries(agents).filter(([name, a]) => selected[name] && a.equity_curve?.length)
  if (!entries.length) return <div className="empty-box">No equity curves available.</div>

  const width = 460
  const height = 148
  const padX = 34
  const padY = 14

  let minV = Infinity
  let maxV = -Infinity
  let maxLen = 1
  for (const [, a] of entries) {
    const slice = a.equity_curve.slice(0, Math.max(2, cursor + 1))
    maxLen = Math.max(maxLen, slice.length)
    for (const v of slice) {
      if (v < minV) minV = v
      if (v > maxV) maxV = v
    }
  }
  if (!Number.isFinite(minV) || !Number.isFinite(maxV) || maxV === minV) {
    minV = 9800
    maxV = 10200
  }
  const span = Math.max(1e-6, maxV - minV)
  const xOf = (i: number, len: number) => padX + (i / Math.max(1, len - 1)) * (width - padX - 10)
  const yOf = (v: number) => height - padY - ((v - minV) / span) * (height - padY * 2)
  const baseY = yOf(10_000)

  return (
    <div className="equity-wrap">
      <svg viewBox={`0 0 ${width} ${height}`} className="equity-svg">
        {baseY >= padY && baseY <= height - padY && (
          <line x1={padX} y1={baseY} x2={width - 10} y2={baseY} stroke="#2a394e" strokeDasharray="3 3" />
        )}
        <text x={2} y={padY + 4} fill="#728096" fontSize={9} fontFamily="DM Mono, monospace">
          ${maxV.toFixed(0)}
        </text>
        <text x={2} y={height - padY} fill="#728096" fontSize={9} fontFamily="DM Mono, monospace">
          ${minV.toFixed(0)}
        </text>
        {entries.map(([name, a]) => {
          const slice = a.equity_curve.slice(0, Math.max(2, cursor + 1))
          const d = slice.map((v, i) => `${i === 0 ? 'M' : 'L'}${xOf(i, maxLen).toFixed(1)},${yOf(v).toFixed(1)}`).join(' ')
          return (
            <path
              key={name}
              d={d}
              fill="none"
              stroke={AGENT_COLORS[name] || '#68d5bc'}
              strokeWidth={name === 'committee' ? 2.2 : 1.5}
              strokeOpacity={name === 'buy_and_hold' ? 0.65 : 0.95}
              strokeDasharray={name === 'buy_and_hold' ? '4 3' : undefined}
            />
          )
        })}
      </svg>
    </div>
  )
}
