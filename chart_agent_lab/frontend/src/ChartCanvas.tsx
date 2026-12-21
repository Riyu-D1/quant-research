import React, { useEffect, useRef, useState } from 'react'
import {
  ColorType,
  createChart,
  IChartApi,
  ISeriesApi,
  SeriesMarker,
  Time,
} from 'lightweight-charts'
import { AGENT_COLORS, Candle, Drawing, ExternalAgentState, ReplayData } from './types'

type Props = {
  candles: Candle[]
  replay: ReplayData | null
  cursor: number
  selected: Record<string, boolean>
  externalState: ExternalAgentState
}

const FIB_LEVELS = [0, 0.236, 0.382, 0.5, 0.618, 0.786, 1]

export function ChartCanvas({ candles, replay, cursor, selected, externalState }: Props) {
  const wrapRef = useRef<HTMLDivElement>(null)
  const containerRef = useRef<HTMLDivElement>(null)
  const chartRef = useRef<IChartApi | null>(null)
  const seriesRef = useRef<ISeriesApi<'Candlestick'> | null>(null)
  const [renderTick, setRenderTick] = useState(0)
  const [dims, setDims] = useState({ width: 800, height: 480 })
  const colorOf = (name: string, fallback = '#68d5bc') => replay?.agents[name]?.color || AGENT_COLORS[name] || fallback

  // Initialize lightweight-charts once
  useEffect(() => {
    if (!containerRef.current) return
    const chart = createChart(containerRef.current, {
      layout: {
        background: { type: ColorType.Solid, color: '#0c121d' },
        textColor: '#98a2b3',
        fontFamily: "'DM Mono', monospace",
      },
      grid: {
        vertLines: { color: '#172233' },
        horzLines: { color: '#172233' },
      },
      crosshair: { mode: 0 },
      rightPriceScale: { borderColor: '#1d2c40' },
      timeScale: { borderColor: '#1d2c40', timeVisible: true, secondsVisible: false },
      height: 480,
    })
    const series = chart.addCandlestickSeries({
      upColor: '#43d19e',
      downColor: '#ef6b73',
      borderVisible: false,
      wickUpColor: '#43d19e',
      wickDownColor: '#ef6b73',
    })
    chartRef.current = chart
    seriesRef.current = series

    const bump = () => setRenderTick(t => t + 1)
    chart.timeScale().subscribeVisibleLogicalRangeChange(bump)
    chart.timeScale().subscribeVisibleTimeRangeChange(bump)

    const onResize = () => {
      if (!containerRef.current) return
      const w = containerRef.current.clientWidth || 800
      chart.applyOptions({ width: w, height: 480 })
      setDims({ width: w, height: 480 })
      bump()
    }
    onResize()
    const ro = new ResizeObserver(onResize)
    ro.observe(containerRef.current)
    window.addEventListener('resize', onResize)

    return () => {
      ro.disconnect()
      window.removeEventListener('resize', onResize)
      chart.remove()
      chartRef.current = null
      seriesRef.current = null
    }
  }, [])

  // Push visible candles & native trade markers into lightweight-charts
  useEffect(() => {
    const series = seriesRef.current
    const chart = chartRef.current
    if (!series || !chart || !candles.length) return

    const visible = candles.slice(0, Math.min(cursor + 1, candles.length))
    series.setData(
      visible.map(c => ({
        time: Math.floor(c.open_time / 1000) as Time,
        open: c.open,
        high: c.high,
        low: c.low,
        close: c.close,
      }))
    )

    // Native buy/sell/exit trade markers
    const markers: SeriesMarker<Time>[] = []
    if (replay) {
      for (const [name, agent] of Object.entries(replay.agents)) {
        if (!selected[name]) continue
        const color = colorOf(name)
        for (const t of agent.trades) {
          if (t.opened_index <= cursor && t.opened_time) {
            markers.push({
              time: Math.floor(t.opened_time / 1000) as Time,
              position: t.side === 'long' ? 'belowBar' : 'aboveBar',
              color,
              shape: t.side === 'long' ? 'arrowUp' : 'arrowDown',
              text: `${name.slice(0, 3).toUpperCase()} ${t.side === 'long' ? 'BUY' : 'SELL'}`,
            })
          }
          if (t.closed_index !== null && t.closed_index <= cursor && t.closed_time) {
            const win = (t.pnl || 0) > 0
            markers.push({
              time: Math.floor(t.closed_time / 1000) as Time,
              position: t.side === 'long' ? 'aboveBar' : 'belowBar',
              color: win ? '#43d19e' : '#ef6b73',
              shape: 'circle',
              text: `${win ? '+' : ''}${((t.pnl_pct || 0) * 100).toFixed(1)}%`,
            })
          }
        }
      }
    }
    markers.sort((a, b) => Number(a.time) - Number(b.time))
    series.setMarkers(markers)
    chart.timeScale().fitContent()
    const id = requestAnimationFrame(() => setRenderTick(t => t + 1))
    return () => cancelAnimationFrame(id)
  }, [candles, cursor, replay, selected])

  // Coordinate helpers for SVG overlay
  const chart = chartRef.current
  const series = seriesRef.current
  const visibleEnd = Math.min(cursor, candles.length - 1)
  const lastCandle = candles[visibleEnd]

  const xOf = (timeMs: number | undefined): number | null => {
    if (!chart || !timeMs) return null
    const coord = chart.timeScale().timeToCoordinate(Math.floor(timeMs / 1000) as Time)
    return coord === null ? null : Number(coord)
  }

  const yOf = (price: number | undefined): number | null => {
    if (!series || price === undefined || Number.isNaN(price)) return null
    const coord = series.priceToCoordinate(price)
    return coord === null ? null : Number(coord)
  }

  // Collect visible drawings up to cursor
  const visibleDrawings: Drawing[] = []
  if (replay) {
    for (const [name, agent] of Object.entries(replay.agents)) {
      if (!selected[name]) continue
      const recent = agent.drawings.filter(d => d.index <= cursor)
      visibleDrawings.push(...recent.slice(-24))
    }
  }
  for (const d of externalState.drawings) {
    visibleDrawings.push({
      kind: String(d.kind || 'level'),
      values: d as Record<string, number | string>,
      agent: String(d.agent || 'external'),
      index: cursor,
      time: lastCandle?.open_time,
    })
  }

  // Collect live multiplayer agent cursors at current bar
  const agentCursors: { name: string; color: string; x: number; y: number; action: string; pattern: string }[] = []
  if (replay && lastCandle) {
    let idxOffset = 0
    for (const [name, agent] of Object.entries(replay.agents)) {
      if (!selected[name] || !agent.cursors?.length) continue
      const c = agent.cursors[Math.min(cursor, agent.cursors.length - 1)]
      if (!c) continue
      const x = xOf(c.time)
      const y = yOf(c.price)
      if (x !== null && y !== null) {
        agentCursors.push({
          name,
          color: colorOf(name),
          x: Math.max(24, Math.min(dims.width - 140, x - idxOffset * 6)),
          y: Math.max(18, Math.min(dims.height - 28, y + (idxOffset - 1.5) * 18)),
          action: c.action,
          pattern: c.pattern,
        })
        idxOffset += 1
      }
    }
  }
  for (const ext of externalState.agents) {
    if (!ext.cursor?.price) continue
    const x = xOf(ext.cursor.time || lastCandle?.open_time) ?? dims.width - 160
    const y = yOf(ext.cursor.price) ?? dims.height / 2
    agentCursors.push({
      name: ext.name,
      color: ext.color || '#38bdf8',
      x: Math.max(24, Math.min(dims.width - 140, x)),
      y: Math.max(18, Math.min(dims.height - 28, y)),
      action: ext.cursor.action || 'ext',
      pattern: ext.cursor.pattern || '',
    })
  }

  // Collect active SL/TP lines for open trades at current cursor
  const slTpLines: { agent: string; color: string; sl: number | null; tp: number | null }[] = []
  if (replay) {
    for (const [name, agent] of Object.entries(replay.agents)) {
      if (!selected[name]) continue
      const openTrade = agent.trades.find(t => t.opened_index <= cursor && (t.closed_index === null || t.closed_index > cursor))
      if (openTrade) {
        slTpLines.push({ agent: name, color: colorOf(name), sl: openTrade.stop_loss, tp: openTrade.take_profit })
      }
    }
  }

  const plotRight = Math.max(100, dims.width - 68)

  return (
    <div ref={wrapRef} className="chart-wrap" data-render-tick={renderTick}>
      <div ref={containerRef} className="chart" />
      <svg className="chart-overlay" width={dims.width} height={dims.height} viewBox={`0 0 ${dims.width} ${dims.height}`}>
        {/* 1. Shaded Zones (FVG, Order Blocks, Demand/Supply) */}
        {visibleDrawings
          .filter(d => d.kind === 'zone')
          .map((d, i) => {
            const color = colorOf(d.agent, '#38bdf8')
            const yTop = yOf(Number(d.values.high))
            const yBot = yOf(Number(d.values.low))
            if (yTop === null || yBot === null) return null
            const x1 = xOf(Number(d.values.t1 || d.time)) ?? 40
            const x2 = Math.min(plotRight, Math.max(x1 + 70, plotRight - 10))
            const top = Math.min(yTop, yBot)
            const h = Math.max(6, Math.abs(yBot - yTop))
            return (
              <g key={`zone-${i}`}>
                <rect x={x1} y={top} width={Math.max(24, x2 - x1)} height={h} fill={color} fillOpacity={0.14} stroke={color} strokeOpacity={0.55} strokeWidth={1} />
                <text x={x1 + 5} y={top + 11} fill={color} fontSize={10} fontFamily="DM Mono, monospace">
                  {String(d.values.label || 'zone')}
                </text>
              </g>
            )
          })}

        {/* 2. Fib Retracements */}
        {visibleDrawings
          .filter(d => d.kind === 'fib')
          .slice(-3)
          .map((d, i) => {
            const color = AGENT_COLORS[d.agent] || '#56ccf2'
            const p1 = Number(d.values.p1)
            const p2 = Number(d.values.p2)
            const x1 = xOf(Number(d.values.t1)) ?? 60
            const x2 = Math.min(plotRight, Math.max((xOf(Number(d.values.t2)) ?? plotRight - 40), x1 + 80))
            return (
              <g key={`fib-${i}`}>
                {FIB_LEVELS.map(ratio => {
                  const lvl = p1 + (p2 - p1) * ratio
                  const y = yOf(lvl)
                  if (y === null) return null
                  return (
                    <g key={ratio}>
                      <line x1={x1} y1={y} x2={x2} y2={y} stroke={color} strokeOpacity={0.45} strokeDasharray="3 3" strokeWidth={1} />
                      <text x={x2 + 3} y={y + 3} fill={color} fontSize={9} fontFamily="DM Mono, monospace" opacity={0.85}>
                        {(ratio * 100).toFixed(1)}%
                      </text>
                    </g>
                  )
                })}
              </g>
            )
          })}

        {/* 3. Range / RR Measurement Boxes */}
        {visibleDrawings
          .filter(d => d.kind === 'measure')
          .slice(-4)
          .map((d, i) => {
            const color = colorOf(d.agent, '#bb6bd9')
            const x1 = xOf(Number(d.values.t1))
            const x2 = xOf(Number(d.values.t2))
            const y1 = yOf(Number(d.values.p1))
            const y2 = yOf(Number(d.values.p2))
            if (x1 === null || x2 === null || y1 === null || y2 === null) return null
            const left = Math.min(x1, x2)
            const top = Math.min(y1, y2)
            const w = Math.max(22, Math.abs(x2 - x1))
            const h = Math.max(16, Math.abs(y2 - y1))
            const pct = ((Number(d.values.p2) / Number(d.values.p1) - 1) * 100).toFixed(2)
            return (
              <g key={`meas-${i}`}>
                <rect x={left} y={top} width={w} height={h} fill={color} fillOpacity={0.12} stroke={color} strokeDasharray="4 2" strokeWidth={1.2} />
                <text x={left + 4} y={top + 12} fill={color} fontSize={10} fontFamily="DM Mono, monospace">
                  {String(d.values.label || 'RR')} ({pct}%)
                </text>
              </g>
            )
          })}

        {/* 4. Trendlines */}
        {visibleDrawings
          .filter(d => d.kind === 'trendline')
          .map((d, i) => {
            const color = AGENT_COLORS[d.agent] || '#56ccf2'
            const x1 = xOf(Number(d.values.t1))
            const x2 = xOf(Number(d.values.t2))
            const y1 = yOf(Number(d.values.p1))
            const y2 = yOf(Number(d.values.p2))
            if (x1 === null || x2 === null || y1 === null || y2 === null) return null
            return (
              <g key={`tl-${i}`}>
                <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={color} strokeWidth={1.8} strokeOpacity={0.9} />
                <circle cx={x1} cy={y1} r={3} fill={color} />
                <circle cx={x2} cy={y2} r={3} fill={color} />
                <text x={(x1 + x2) / 2 + 4} y={(y1 + y2) / 2 - 4} fill={color} fontSize={10} fontFamily="DM Mono, monospace">
                  {String(d.values.label || 'trend')}
                </text>
              </g>
            )
          })}

        {/* 5. Horizontal Price Levels */}
        {visibleDrawings
          .filter(d => d.kind === 'level')
          .slice(-10)
          .map((d, i) => {
            const color = colorOf(d.agent, '#f2c94c')
            const y = yOf(Number(d.values.price))
            if (y === null) return null
            return (
              <g key={`lvl-${i}`}>
                <line x1={0} y1={y} x2={plotRight} y2={y} stroke={color} strokeOpacity={0.55} strokeDasharray="5 4" strokeWidth={1} />
                <rect x={plotRight - 110} y={y - 10} width={108} height={15} rx={3} fill="#0c121d" fillOpacity={0.85} stroke={color} strokeOpacity={0.6} />
                <text x={plotRight - 105} y={y + 1} fill={color} fontSize={9.5} fontFamily="DM Mono, monospace">
                  {String(d.values.label || 'level').slice(0, 16)}
                </text>
              </g>
            )
          })}

        {/* 6. Active Open Trade SL / TP Guides */}
        {slTpLines.map((item, i) => {
          const ySl = item.sl ? yOf(item.sl) : null
          const yTp = item.tp ? yOf(item.tp) : null
          return (
            <g key={`sltp-${i}`}>
              {ySl !== null && (
                <>
                  <line x1={0} y1={ySl} x2={plotRight} y2={ySl} stroke="#ef6b73" strokeDasharray="2 3" strokeWidth={1.2} />
                  <text x={8} y={ySl - 3} fill="#ef6b73" fontSize={9.5} fontFamily="DM Mono, monospace">
                    {item.agent.slice(0, 3).toUpperCase()} SL {item.sl?.toFixed(2)}
                  </text>
                </>
              )}
              {yTp !== null && (
                <>
                  <line x1={0} y1={yTp} x2={plotRight} y2={yTp} stroke="#43d19e" strokeDasharray="2 3" strokeWidth={1.2} />
                  <text x={8} y={yTp - 3} fill="#43d19e" fontSize={9.5} fontFamily="DM Mono, monospace">
                    {item.agent.slice(0, 3).toUpperCase()} TP {item.tp?.toFixed(2)}
                  </text>
                </>
              )}
            </g>
          )
        })}

        {/* 7. Pattern & Committee Notes */}
        {visibleDrawings
          .filter(d => d.kind === 'note')
          .slice(-12)
          .map((d, i) => {
            const color = colorOf(d.agent)
            const x = xOf(Number(d.values.time || d.time))
            const y = yOf(Number(d.values.price))
            if (x === null || y === null) return null
            const text = String(d.values.text || 'note').slice(0, 20)
            const w = Math.max(44, text.length * 6.1 + 10)
            return (
              <g key={`note-${i}`} transform={`translate(${Math.max(4, Math.min(plotRight - w, x - w / 2))}, ${Math.max(14, y - 22)})`}>
                <rect width={w} height={16} rx={4} fill="#101827" stroke={color} strokeWidth={1} fillOpacity={0.92} />
                <text x={5} y={11} fill={color} fontSize={9.5} fontFamily="DM Mono, monospace">
                  {text}
                </text>
              </g>
            )
          })}

        {/* 8. Live Multiplayer Agent Cursors */}
        {agentCursors.map(c => {
          const safeAction = typeof c.action === 'string' ? c.action.slice(0, 14) : 'active'
          const safePattern = typeof c.pattern === 'string' ? c.pattern.slice(0, 10) : ''
          const label = `${String(c.name).replace(/_/g, ' ').slice(0, 11)} · ${safeAction}${safePattern ? ` (${safePattern})` : ''}`
          const w = Math.max(88, label.length * 6 + 14)
          return (
            <g key={`cur-${c.name}`} className="agent-cursor" transform={`translate(${c.x}, ${c.y})`}>
              <polygon points="0,0 11,5 6,7 4,12" fill={c.color} stroke="#080c13" strokeWidth={1} />
              <rect x={11} y={4} width={w} height={18} rx={9} fill={c.color} />
              <text x={18} y={16} fill="#080c13" fontSize={9.5} fontWeight={700} fontFamily="DM Mono, monospace">
                {label}
              </text>
            </g>
          )
        })}
      </svg>
    </div>
  )
}
