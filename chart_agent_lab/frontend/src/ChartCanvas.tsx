import React, { useEffect, useRef, useState } from 'react'
import {
  ColorType,
  createChart,
  IChartApi,
  IPriceLine,
  ISeriesApi,
  LineStyle,
  SeriesMarker,
  Time,
} from 'lightweight-charts'
import {
  AGENT_COLORS,
  Candle,
  Drawing,
  ExternalAgentState,
  HTFZone,
  OrderflowData,
  OrderflowLayers,
  ReplayData,
  SandboxPlot,
} from './types'
import { DEFAULT_PAC_LAYERS, PacLayerToggles, QuantDrawing } from './QuantPanel'

type ActivePositionProp = {
  symbol: string
  side: 'long' | 'short'
  qty: number
  entry_price: number
  mark_price?: number
  stop_loss?: number | null
  take_profit?: number | null
  unrealized_pnl?: number
}

type Props = {
  candles: Candle[]
  replay: ReplayData | null
  cursor: number
  selected: Record<string, boolean>
  externalState: ExternalAgentState
  orderflow?: OrderflowData | null
  orderflowLayers?: OrderflowLayers
  sandboxPlots?: SandboxPlot[]
  htfZones?: HTFZone[]
  showHtfZones?: boolean
  height?: number
  syncedTime?: number | null
  onCrosshairTime?: (timeSec: number | null) => void
  compact?: boolean
  showAgentOverlays?: boolean
  decisionSetup?: {
    action: string
    entry: number | null
    stop: number | null
    target: number | null
  } | null
  pacDrawings?: QuantDrawing[]
  pacLayers?: PacLayerToggles
  activePosition?: ActivePositionProp | null
  onPositionScaleClose?: (symbol: string, fraction: number) => void
  onPositionReverse?: (symbol: string) => void
  onPositionLevelsChange?: (symbol: string, levels: { stop_loss?: number; take_profit?: number }) => void
}

const FIB_LEVELS = [0, 0.236, 0.382, 0.5, 0.618, 0.786, 1]
const DEFAULT_LAYERS: OrderflowLayers = {
  volumeProfile: false,
  cvdPane: false,
  footprintWalls: false,
}

export function ChartCanvas({
  candles,
  replay,
  cursor,
  selected,
  externalState,
  orderflow,
  orderflowLayers = DEFAULT_LAYERS,
  sandboxPlots = [],
  htfZones = [],
  showHtfZones = true,
  height = 0,
  syncedTime = null,
  onCrosshairTime,
  compact = false,
  showAgentOverlays = false,
  decisionSetup = null,
  pacDrawings = [],
  pacLayers = DEFAULT_PAC_LAYERS,
  activePosition = null,
  onPositionScaleClose,
  onPositionReverse,
  onPositionLevelsChange,
}: Props) {
  const wrapRef = useRef<HTMLDivElement>(null)
  const containerRef = useRef<HTMLDivElement>(null)
  const chartRef = useRef<IChartApi | null>(null)
  const seriesRef = useRef<ISeriesApi<'Candlestick'> | null>(null)
  const overlaySeriesRef = useRef<ISeriesApi<'Line'>[]>([])
  const htfPriceLinesRef = useRef<IPriceLine[]>([])
  const setupLinesRef = useRef<IPriceLine[]>([])
  const onCrosshairRef = useRef(onCrosshairTime)
  onCrosshairRef.current = onCrosshairTime
  const [renderTick, setRenderTick] = useState(0)
  const [dims, setDims] = useState({ width: 800, height: height || 540 })
  const [dragLine, setDragLine] = useState<{ field: 'stop_loss' | 'take_profit'; price: number } | null>(null)
  const colorOf = (name: string, fallback = '#68d5bc') => replay?.agents[name]?.color || AGENT_COLORS[name] || fallback

  // Initialize lightweight-charts once
  useEffect(() => {
    if (!containerRef.current) return
    const initH = height > 0 ? height : (wrapRef.current?.clientHeight || 540)
    const chart = createChart(containerRef.current, {
      layout: {
        background: { type: ColorType.Solid, color: '#0b0e14' },
        textColor: '#a4b0c2',
        fontFamily: 'ui-monospace, "SF Mono", Menlo, Monaco, Consolas, monospace',
        fontSize: 11,
      },
      grid: {
        vertLines: { color: 'rgba(255, 255, 255, 0.045)' },
        horzLines: { color: 'rgba(255, 255, 255, 0.045)' },
      },
      crosshair: { mode: 0 },
      rightPriceScale: { borderColor: 'rgba(255, 255, 255, 0.08)' },
      timeScale: { borderColor: 'rgba(255, 255, 255, 0.08)', timeVisible: true, secondsVisible: false },
      height: initH,
    })
    const series = chart.addCandlestickSeries({
      upColor: '#22c55e',
      downColor: '#ef4444',
      borderVisible: false,
      wickUpColor: '#22c55e',
      wickDownColor: '#ef4444',
    })
    chartRef.current = chart
    seriesRef.current = series

    const bump = () => setRenderTick(t => t + 1)
    chart.timeScale().subscribeVisibleLogicalRangeChange(bump)
    chart.timeScale().subscribeVisibleTimeRangeChange(bump)
    chart.subscribeCrosshairMove(param => {
      if (!onCrosshairRef.current) return
      const t = typeof param.time === 'number' ? param.time : null
      onCrosshairRef.current(t)
    })

    const onResize = () => {
      if (!containerRef.current) return
      const w = wrapRef.current?.clientWidth || containerRef.current.clientWidth || 800
      const h = height > 0 ? height : Math.max(320, wrapRef.current?.clientHeight || 540)
      chart.applyOptions({ width: w, height: h })
      setDims({ width: w, height: h })
      bump()
    }
    onResize()
    const ro = new ResizeObserver(onResize)
    if (wrapRef.current) ro.observe(wrapRef.current)
    ro.observe(containerRef.current)
    window.addEventListener('resize', onResize)

    return () => {
      ro.disconnect()
      window.removeEventListener('resize', onResize)
      chart.remove()
      chartRef.current = null
      seriesRef.current = null
    }
  }, [height])

  // Render clean consensus Decision Setup lines (Entry / Stop / Target)
  useEffect(() => {
    const series = seriesRef.current
    if (!series) return
    for (const ln of setupLinesRef.current) {
      try {
        series.removePriceLine(ln)
      } catch {
        // ignore
      }
    }
    setupLinesRef.current = []
    if (!decisionSetup || decisionSetup.action === 'NO TRADE') return
    if (decisionSetup.entry) {
      setupLinesRef.current.push(
        series.createPriceLine({
          price: decisionSetup.entry,
          color: '#4c8dff',
          lineWidth: 1,
          lineStyle: LineStyle.Solid,
          axisLabelVisible: true,
          title: `Entry (${decisionSetup.action})`,
        })
      )
    }
    if (decisionSetup.stop) {
      setupLinesRef.current.push(
        series.createPriceLine({
          price: decisionSetup.stop,
          color: '#ef4444',
          lineWidth: 1,
          lineStyle: LineStyle.Dashed,
          axisLabelVisible: true,
          title: 'Stop',
        })
      )
    }
    if (decisionSetup.target) {
      setupLinesRef.current.push(
        series.createPriceLine({
          price: decisionSetup.target,
          color: '#22c55e',
          lineWidth: 1,
          lineStyle: LineStyle.Dashed,
          axisLabelVisible: true,
          title: 'Target',
        })
      )
    }
  }, [decisionSetup])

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

  // v6: Sync custom sandbox overlay LineSeries onto main chart
  useEffect(() => {
    const chart = chartRef.current
    if (!chart) return
    for (const ls of overlaySeriesRef.current) {
      try {
        chart.removeSeries(ls)
      } catch {
        // ignore removed series
      }
    }
    overlaySeriesRef.current = []
    if (!candles.length || !sandboxPlots.length) return
    const latestTimeSec = Math.floor(candles[Math.min(cursor, candles.length - 1)].open_time / 1000)
    for (const p of sandboxPlots) {
      if (p.pane !== 'overlay') continue
      const ls = chart.addLineSeries({
        color: p.color || '#38bdf8',
        lineWidth: 2,
        priceLineVisible: false,
        lastValueVisible: true,
        title: p.name,
      })
      const pts = p.data
        .map(d => ({ time: Math.floor(d.time / 1000) as Time, value: d.value }))
        .filter(d => (d.time as number) <= latestTimeSec)
      if (pts.length > 0) ls.setData(pts)
      overlaySeriesRef.current.push(ls)
    }
  }, [candles, cursor, sandboxPlots])

  // v7: Toggleable HTF Zones overlay (causal closed-HTF S/R, FVGs, Order Blocks)
  useEffect(() => {
    const series = seriesRef.current
    if (!series) return
    for (const pl of htfPriceLinesRef.current) {
      try {
        series.removePriceLine(pl)
      } catch {
        // ignore removed line
      }
    }
    htfPriceLinesRef.current = []
    if (!showHtfZones || !htfZones.length) return
    for (const z of htfZones.slice(0, 10)) {
      const pl = series.createPriceLine({
        price: z.price,
        color: z.color || '#38bdf8',
        lineWidth: 1,
        lineStyle: z.kind.includes('fvg') ? LineStyle.Dashed : LineStyle.Dotted,
        axisLabelVisible: true,
        title: z.label,
      })
      htfPriceLinesRef.current.push(pl)
    }
  }, [htfZones, showHtfZones])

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
    <div
      ref={wrapRef}
      className="chart-wrap"
      style={{ position: 'relative', width: '100%', height: height > 0 ? `${height}px` : '100%' }}
      data-render-tick={renderTick}
    >
      <div ref={containerRef} className="chart" style={{ width: '100%', height: '100%' }} />
      {showAgentOverlays && (
      <svg
        className="chart-overlay"
        style={{ position: 'absolute', inset: 0, pointerEvents: 'none' }}
        width={dims.width}
        height={dims.height}
        viewBox={`0 0 ${dims.width} ${dims.height}`}
      >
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

        {/* 9. Session Volume Profile Histogram + POC / VAH / VAL (strictly causal <= cursor) */}
        {orderflowLayers.volumeProfile && orderflow?.volume_profile?.bins?.length ? (() => {
          const atEnd = cursor >= candles.length - 1
          const vp = atEnd
            ? orderflow.volume_profile
            : (() => {
                const visC = candles.slice(0, cursor + 1)
                const visB = (orderflow.bars || []).filter(b => b.index <= cursor)
                if (!visC.length) return orderflow.volume_profile
                let lo = Infinity
                let hi = -Infinity
                for (const c of visC) {
                  if (c.low < lo) lo = c.low
                  if (c.high > hi) hi = c.high
                }
                const span = Math.max(hi - lo, 1e-6)
                const nBins = 24
                const step = span / nBins
                const bins = Array.from({ length: nBins }, (_, idx) => ({
                  price: lo + (idx + 0.5) * step,
                  volume: 0,
                  buy_vol: 0,
                  sell_vol: 0,
                  is_hvn: false,
                  is_lvn: false,
                }))
                let totalVol = 0
                for (let i = 0; i < visC.length; i++) {
                  const c = visC[i]
                  const ob = visB[i]
                  const typ = (c.high + c.low + c.close) / 3
                  const bi = Math.max(0, Math.min(nBins - 1, Math.floor((typ - lo) / step)))
                  const bv = ob ? ob.buy_vol : c.volume * 0.5
                  const sv = ob ? ob.sell_vol : c.volume * 0.5
                  bins[bi].buy_vol += bv
                  bins[bi].sell_vol += sv
                  bins[bi].volume += bv + sv
                  totalVol += bv + sv
                }
                let pocIdx = 0
                for (let i = 1; i < nBins; i++) {
                  if (bins[i].volume > bins[pocIdx].volume) pocIdx = i
                }
                let acc = bins[pocIdx].volume
                let l = pocIdx
                let r = pocIdx
                const target = totalVol * 0.7
                while (acc < target && (l > 0 || r < nBins - 1)) {
                  const lv = l > 0 ? bins[l - 1].volume : -1
                  const rv = r < nBins - 1 ? bins[r + 1].volume : -1
                  if (rv >= lv && r < nBins - 1) {
                    r += 1
                    acc += bins[r].volume
                  } else if (l > 0) {
                    l -= 1
                    acc += bins[l].volume
                  } else {
                    break
                  }
                }
                return {
                  bins,
                  poc: bins[pocIdx].price,
                  vah: bins[r].price,
                  val: bins[l].price,
                  total_volume: totalVol,
                  hvn_prices: [],
                  lvn_prices: [],
                }
              })()
          const maxVol = Math.max(...vp.bins.map(b => b.volume), 1e-9)
          const vpWidth = Math.min(96, Math.max(48, plotRight * 0.13))
          const barH = Math.max(3, Math.min(12, dims.height / Math.max(vp.bins.length, 12) - 1))
          const yPoc = yOf(vp.poc)
          const yVah = yOf(vp.vah)
          const yVal = yOf(vp.val)
          return (
            <g className="vp-layer">
              {vp.bins.map((b, i) => {
                const y = yOf(b.price)
                if (y === null) return null
                const totW = (b.volume / maxVol) * vpWidth
                const buyW = b.volume > 0 ? totW * (b.buy_vol / b.volume) : 0
                const sellW = Math.max(0, totW - buyW)
                return (
                  <g key={`vp-${i}`}>
                    <rect x={plotRight - totW} y={y - barH / 2} width={buyW} height={barH} fill="#43d19e" fillOpacity={0.32} />
                    <rect x={plotRight - sellW} y={y - barH / 2} width={sellW} height={barH} fill="#ef6b73" fillOpacity={0.32} />
                  </g>
                )
              })}
              {yPoc !== null && (
                <>
                  <line x1={0} y1={yPoc} x2={plotRight} y2={yPoc} stroke="#f59e0b" strokeWidth={1.3} strokeDasharray="6 3" />
                  <text x={plotRight - 88} y={yPoc - 3} fill="#f59e0b" fontSize={9} fontWeight={700} fontFamily="DM Mono, monospace">
                    POC {vp.poc.toFixed(1)}
                  </text>
                </>
              )}
              {yVah !== null && (
                <>
                  <line x1={0} y1={yVah} x2={plotRight} y2={yVah} stroke="#38bdf8" strokeOpacity={0.65} strokeWidth={1} strokeDasharray="3 4" />
                  <text x={plotRight - 88} y={yVah - 3} fill="#38bdf8" fontSize={8.5} fontFamily="DM Mono, monospace">
                    VAH {vp.vah.toFixed(1)}
                  </text>
                </>
              )}
              {yVal !== null && (
                <>
                  <line x1={0} y1={yVal} x2={plotRight} y2={yVal} stroke="#38bdf8" strokeOpacity={0.65} strokeWidth={1} strokeDasharray="3 4" />
                  <text x={plotRight - 88} y={yVal + 10} fill="#38bdf8" fontSize={8.5} fontFamily="DM Mono, monospace">
                    VAL {vp.val.toFixed(1)}
                  </text>
                </>
              )}
            </g>
          )
        })() : null}

        {/* 10. Footprint Imbalance & Orderbook Wall Markers */}
        {orderflowLayers.footprintWalls && orderflow ? (() => {
          const visBars = (orderflow.bars || []).filter(b => b.index <= cursor)
          const atEnd = cursor >= candles.length - 1
          const bidWalls = atEnd ? (orderflow.orderbook?.bid_walls || []) : []
          const askWalls = atEnd ? (orderflow.orderbook?.ask_walls || []) : []
          return (
            <g className="of-walls-layer">
              {bidWalls.slice(0, 3).map((w, i) => {
                const y = yOf(w.price)
                if (y === null) return null
                return (
                  <g key={`bw-${i}`}>
                    <line x1={0} y1={y} x2={plotRight} y2={y} stroke="#10b981" strokeOpacity={0.55} strokeWidth={1.6} />
                    <text x={8} y={y - 3} fill="#10b981" fontSize={8.5} fontFamily="DM Mono, monospace">
                      BID WALL {w.price.toFixed(1)} ({w.strength}x)
                    </text>
                  </g>
                )
              })}
              {askWalls.slice(0, 3).map((w, i) => {
                const y = yOf(w.price)
                if (y === null) return null
                return (
                  <g key={`aw-${i}`}>
                    <line x1={0} y1={y} x2={plotRight} y2={y} stroke="#f43f5e" strokeOpacity={0.55} strokeWidth={1.6} />
                    <text x={8} y={y + 10} fill="#f43f5e" fontSize={8.5} fontFamily="DM Mono, monospace">
                      ASK WALL {w.price.toFixed(1)} ({w.strength}x)
                    </text>
                  </g>
                )
              })}
              {visBars.slice(-45).map(b => {
                const x = xOf(b.open_time)
                const c = candles[b.index]
                if (x === null || !c) return null
                const yHi = yOf(c.high)
                const yLo = yOf(c.low)
                if (yHi === null || yLo === null) return null
                return (
                  <g key={`fp-${b.index}`}>
                    {b.stacked_buy_imbalances > 0 && (
                      <circle cx={x} cy={Math.min(dims.height - 8, yLo + 7)} r={3.2} fill="#43d19e" fillOpacity={0.88} />
                    )}
                    {b.stacked_sell_imbalances > 0 && (
                      <circle cx={x} cy={Math.max(8, yHi - 7)} r={3.2} fill="#ef6b73" fillOpacity={0.88} />
                    )}
                    {b.cvd_divergence === 'bullish_divergence' && (
                      <text x={x - 14} y={Math.min(dims.height - 4, yLo + 17)} fill="#43d19e" fontSize={8} fontWeight={700} fontFamily="DM Mono, monospace">
                        CVD+
                      </text>
                    )}
                    {b.cvd_divergence === 'bearish_divergence' && (
                      <text x={x - 14} y={Math.max(11, yHi - 12)} fill="#ef6b73" fontSize={8} fontWeight={700} fontFamily="DM Mono, monospace">
                        CVD-
                      </text>
                    )}
                  </g>
                )
              })}
            </g>
          )
        })() : null}

        {/* 11. Synced Multi-Chart Crosshair Line */}
        {syncedTime !== null && (() => {
          const sx = xOf(syncedTime * 1000)
          if (sx === null) return null
          return <line x1={sx} y1={0} x2={sx} y2={dims.height} stroke="#94a3b8" strokeOpacity={0.55} strokeDasharray="3 3" strokeWidth={1} />
        })()}
      </svg>
      )}

      {/* v10 LuxAlgo-grade PAC & Risk/Reward Trade Box SVG Overlay */}
      {pacDrawings.length > 0 && (
        <svg
          className="chart-overlay pac-overlay"
          style={{ position: 'absolute', inset: 0, pointerEvents: 'none' }}
          width={dims.width}
          height={dims.height}
          viewBox={`0 0 ${dims.width} ${dims.height}`}
        >
          {pacDrawings.map((d, i) => {
            if (!pacLayers[d.layer]) return null

            // Shaded zones: Order Blocks, Breakers, FVGs, Inverse FVGs, OTE
            if (d.type === 'zone' && d.high !== undefined && d.low !== undefined) {
              const yTop = yOf(d.high)
              const yBot = yOf(d.low)
              if (yTop === null || yBot === null) return null
              const x1 = d.is_ote ? Math.max(40, plotRight - 220) : (xOf(d.t1) ?? 40)
              const x2 = Math.min(plotRight, Math.max(x1 + 56, plotRight - 4))
              const top = Math.min(yTop, yBot)
              const h = Math.max(5, Math.abs(yBot - yTop))
              const isBull = d.direction === 'bullish'
              const stroke = d.is_ote
                ? '#a78bfa'
                : d.is_breaker
                  ? '#f59e0b'
                  : d.is_inverse
                    ? '#38bdf8'
                    : isBull
                      ? '#22c55e'
                      : '#ef4444'
              const fillOp = d.mitigated ? 0.06 : d.is_ote ? 0.12 : 0.15
              return (
                <g key={`pac-zone-${i}`} className="pac-anim-in">
                  <rect
                    x={x1}
                    y={top}
                    width={Math.max(24, x2 - x1)}
                    height={h}
                    fill={stroke}
                    fillOpacity={fillOp}
                    stroke={stroke}
                    strokeOpacity={0.6}
                    strokeDasharray={d.is_breaker || d.is_inverse ? '4 3' : undefined}
                    strokeWidth={1}
                  />
                  <text
                    x={x1 + 5}
                    y={Math.min(top + h - 3, top + 11)}
                    fill={stroke}
                    fontSize={9}
                    fontWeight={600}
                    fontFamily="ui-monospace, SF Mono, Menlo, monospace"
                  >
                    {d.label}
                  </text>
                </g>
              )
            }

            // Structure break lines (BOS / CHoCH / CHoCH+ / EQH / EQL)
            if (d.type === 'structure_break' && d.price !== undefined) {
              const y = yOf(d.price)
              if (y === null) return null
              const x1 = xOf(d.t1) ?? 40
              const x2 = Math.min(plotRight, Math.max(x1 + 36, xOf(d.t2) ?? plotRight - 10))
              const color = d.direction === 'bullish' ? '#22c55e' : '#ef4444'
              return (
                <g key={`pac-sb-${i}`} className="pac-anim-in">
                  <line x1={x1} y1={y} x2={x2} y2={y} stroke={color} strokeWidth={1.2} strokeDasharray="3 3" strokeOpacity={0.85} />
                  <text
                    x={(x1 + x2) / 2}
                    y={Math.max(11, y - 4)}
                    textAnchor="middle"
                    fill={color}
                    fontSize={9}
                    fontWeight={700}
                    fontFamily="ui-monospace, SF Mono, Menlo, monospace"
                  >
                    {d.label}
                  </text>
                </g>
              )
            }

            // Swing HH / HL / LH / LL labels
            if (d.type === 'swing_label' && d.price !== undefined) {
              const x = xOf(d.time)
              const y = yOf(d.price)
              if (x === null || y === null || x < 8 || x > plotRight) return null
              const isHigh = d.kind === 'high'
              const color = isHigh ? '#f87171' : '#4ade80'
              return (
                <text
                  key={`pac-sl-${i}`}
                  x={x}
                  y={isHigh ? Math.max(12, y - 7) : Math.min(dims.height - 6, y + 13)}
                  textAnchor="middle"
                  fill={color}
                  fontSize={9}
                  fontWeight={700}
                  fontFamily="ui-monospace, SF Mono, Menlo, monospace"
                  className="pac-anim-in"
                >
                  {d.label}
                </text>
              )
            }

            // Horizontal liquidity & key levels (BSL / SSL / PDH / PDL / Midnight Open / EQ 50%)
            if (d.type === 'level' && d.price !== undefined) {
              const y = yOf(d.price)
              if (y === null) return null
              const color = d.color || (d.direction === 'bullish' ? '#22c55e' : '#ef4444')
              return (
                <g key={`pac-lvl-${i}`} className="pac-anim-in">
                  <line
                    x1={0}
                    y1={y}
                    x2={plotRight}
                    y2={y}
                    stroke={color}
                    strokeOpacity={0.55}
                    strokeDasharray={d.dashed ? '4 4' : undefined}
                    strokeWidth={1}
                  />
                  <rect x={plotRight - 66} y={y - 8} width={62} height={15} rx={3} fill="#0b0e14" fillOpacity={0.86} stroke={color} strokeOpacity={0.55} strokeWidth={0.8} />
                  <text
                    x={plotRight - 35}
                    y={y + 3}
                    textAnchor="middle"
                    fill={color}
                    fontSize={8.5}
                    fontWeight={700}
                    fontFamily="ui-monospace, SF Mono, Menlo, monospace"
                  >
                    {d.label}
                  </text>
                </g>
              )
            }

            // Auto Trendlines
            if (d.type === 'trendline' && d.p1 !== undefined && d.p2 !== undefined) {
              const x1 = xOf(d.t1)
              const x2 = xOf(d.t2)
              const y1 = yOf(d.p1)
              const y2 = yOf(d.p2)
              if (x1 === null || x2 === null || y1 === null || y2 === null) return null
              const color = d.kind === 'support' ? '#38bdf8' : '#f59e0b'
              return (
                <line
                  key={`pac-tl-${i}`}
                  x1={x1}
                  y1={y1}
                  x2={x2}
                  y2={y2}
                  stroke={color}
                  strokeWidth={1.4}
                  strokeOpacity={0.8}
                  className="pac-anim-in"
                />
              )
            }

            // Liquidity Sweep badge
            if (d.type === 'note' && d.price !== undefined) {
              const x = xOf(d.time)
              const y = yOf(d.price)
              if (x === null || y === null || x < 10 || x > plotRight) return null
              const color = d.direction === 'bullish' ? '#22c55e' : '#ef4444'
              return (
                <g key={`pac-note-${i}`} className="pac-anim-in">
                  <circle cx={x} cy={y} r={3.5} fill={color} />
                  <text x={x + 6} y={y + 3} fill={color} fontSize={9} fontWeight={700} fontFamily="ui-monospace, SF Mono, Menlo, monospace">
                    {d.label}
                  </text>
                </g>
              )
            }

            // Vela-style Risk/Reward Trade Box
            if (d.type === 'trade_box' && d.entry !== undefined && d.stop !== undefined && d.target !== undefined) {
              const yEntry = yOf(d.entry)
              const yStop = yOf(d.stop)
              const yTarget = yOf(d.target)
              if (yEntry === null || yStop === null || yTarget === null) return null
              const boxW = Math.min(200, Math.max(100, plotRight * 0.24))
              const left = Math.max(24, plotRight - boxW - 8)
              const rewardTop = Math.min(yEntry, yTarget)
              const rewardH = Math.max(6, Math.abs(yTarget - yEntry))
              const riskTop = Math.min(yEntry, yStop)
              const riskH = Math.max(6, Math.abs(yStop - yEntry))
              const badgeY = Math.max(16, rewardTop - 18)
              return (
                <g key={`pac-rr-${i}`} className="pac-anim-in">
                  {/* Reward / Target Zone */}
                  <rect x={left} y={rewardTop} width={boxW} height={rewardH} fill="#22c55e" fillOpacity={0.18} stroke="#22c55e" strokeOpacity={0.75} strokeWidth={1} />
                  {/* Risk / Stop Zone */}
                  <rect x={left} y={riskTop} width={boxW} height={riskH} fill="#ef4444" fillOpacity={0.18} stroke="#ef4444" strokeOpacity={0.75} strokeWidth={1} />
                  {/* Entry line */}
                  <line x1={left} y1={yEntry} x2={left + boxW} y2={yEntry} stroke="#e2e8f0" strokeWidth={1.3} strokeDasharray="3 2" />
                  {/* R:R Badge */}
                  <rect x={left} y={badgeY} width={boxW} height={17} rx={4} fill="#0f172a" stroke={d.side === 'long' ? '#22c55e' : '#ef4444'} strokeWidth={1} />
                  <text x={left + 7} y={badgeY + 12} fill="#f8fafc" fontSize={9.5} fontWeight={700} fontFamily="ui-monospace, SF Mono, Menlo, monospace">
                    {d.label} ({(d.move_pct ?? 0) >= 0 ? '+' : ''}{(d.move_pct ?? 0).toFixed(2)}%)
                  </text>
                  <text x={left + 6} y={rewardTop + 12} fill="#86efac" fontSize={8.5} fontFamily="ui-monospace, SF Mono, Menlo, monospace">
                    TP {d.target.toFixed(2)}
                  </text>
                  <text x={left + 6} y={riskTop + riskH - 4} fill="#fca5a5" fontSize={8.5} fontFamily="ui-monospace, SF Mono, Menlo, monospace">
                    SL {d.stop.toFixed(2)}
                  </text>
                </g>
              )
            }

            return null
          })}
        </svg>
      )}

      {/* v10 On-Chart Active Position Controls (draggable SL/TP + quick close + Reverse) */}
      {activePosition && (
        <div
          className="onchart-pos-controls"
          data-testid="onchart-pos-controls"
          onPointerMove={e => {
            if (!dragLine || !seriesRef.current || !wrapRef.current) return
            const rect = wrapRef.current.getBoundingClientRect()
            const y = Math.max(8, Math.min(rect.height - 8, e.clientY - rect.top))
            const nextPrice = seriesRef.current.coordinateToPrice(y)
            if (nextPrice !== null && nextPrice > 0) {
              setDragLine({ field: dragLine.field, price: Number(nextPrice) })
            }
          }}
          onPointerUp={() => {
            if (dragLine && onPositionLevelsChange) {
              onPositionLevelsChange(activePosition.symbol, { [dragLine.field]: Number(dragLine.price.toFixed(4)) })
            }
            setDragLine(null)
          }}
        >
          <span className={`pos-chip ${activePosition.side}`}>
            {activePosition.side.toUpperCase()} {activePosition.qty} {activePosition.symbol}
          </span>
          {[0.25, 0.5, 0.75, 1.0].map(frac => (
            <button
              key={frac}
              type="button"
              className="pos-ctrl-btn"
              onClick={() => onPositionScaleClose?.(activePosition.symbol, frac)}
            >
              {Math.round(frac * 100)}%
            </button>
          ))}
          <button
            type="button"
            className="pos-ctrl-btn reverse"
            onClick={() => onPositionReverse?.(activePosition.symbol)}
          >
            Reverse
          </button>
        </div>
      )}

      {/* Draggable SL / TP handles on active paper position */}
      {activePosition && onPositionLevelsChange && (['stop_loss', 'take_profit'] as const).map(field => {
        const val = dragLine?.field === field ? dragLine.price : activePosition[field]
        if (!val) return null
        const y = yOf(val)
        if (y === null || y < 8 || y > dims.height - 8) return null
        const isSl = field === 'stop_loss'
        return (
          <div
            key={field}
            className={`drag-level-handle ${isSl ? 'sl' : 'tp'}`}
            style={{ top: `${y - 10}px`, right: '72px' }}
            onPointerDown={() => setDragLine({ field, price: val })}
            title={`Drag to adjust ${isSl ? 'Stop Loss' : 'Take Profit'}`}
          >
            {isSl ? 'SL' : 'TP'} {val.toFixed(2)} ⋮
          </div>
        )
      })}

      {/* Synchronized CVD & Bar Delta Sub-Pane */}
      {orderflowLayers.cvdPane && orderflow && orderflow.bars.length > 0 && (() => {
        const subH = compact ? 72 : 96
        const visBars = orderflow.bars.filter(b => b.index <= cursor)
        const plotted = visBars
          .map(b => ({ b, x: xOf(b.open_time) }))
          .filter((p): p is { b: typeof visBars[number]; x: number } => p.x !== null && p.x >= 0 && p.x <= plotRight)
        const maxAbsDelta = Math.max(...plotted.map(p => Math.abs(p.b.delta)), 1e-6)
        const cvdVals = plotted.map(p => p.b.cvd)
        const minCvd = cvdVals.length ? Math.min(...cvdVals) : 0
        const maxCvd = cvdVals.length ? Math.max(...cvdVals) : 1
        const cvdSpan = Math.max(maxCvd - minCvd, 1e-6)
        const midY = subH * 0.56
        const barW = plotted.length > 1 ? Math.max(2, Math.min(8, (plotRight / plotted.length) * 0.65)) : 4
        const cvdPoints = plotted
          .map(p => {
            const cy = 18 + (1 - (p.b.cvd - minCvd) / cvdSpan) * (subH - 26)
            return `${p.x.toFixed(1)},${cy.toFixed(1)}`
          })
          .join(' ')
        const latest = visBars[visBars.length - 1] || orderflow.latest
        const atEnd = cursor >= candles.length - 1
        const imb = orderflow.orderbook?.imbalance_ratio ?? 0

        return (
          <div className="cvd-subpane">
            <div className="cvd-header">
              <span className="cvd-title">CVD &amp; Bar Delta</span>
              <span className={orderflow.is_real ? 'of-source-pill real' : 'of-source-pill est'}>
                {orderflow.source}
              </span>
              <span className={latest.delta >= 0 ? 'pos' : 'neg'}>
                Delta: {latest.delta >= 0 ? '+' : ''}{latest.delta.toFixed(1)}
              </span>
              <span className="cvd-val">CVD: {latest.cvd.toFixed(1)}</span>
              {atEnd && orderflow.orderbook && (
                <span className={imb >= 0 ? 'pos' : 'neg'}>
                  Book Imb: {(imb * 100).toFixed(1)}%
                </span>
              )}
              {latest.cvd_divergence && (
                <span className="of-div-pill">{latest.cvd_divergence.replace('_', ' ')}</span>
              )}
            </div>
            <svg width="100%" height={subH} className="cvd-svg">
              <line x1={0} y1={midY} x2={plotRight} y2={midY} stroke="#1d2c40" strokeWidth={1} />
              {plotted.map(p => {
                const h = Math.max(1.5, (Math.abs(p.b.delta) / maxAbsDelta) * (subH * 0.38))
                const y = p.b.delta >= 0 ? midY - h : midY
                return (
                  <rect
                    key={`d-${p.b.index}`}
                    x={p.x - barW / 2}
                    y={y}
                    width={barW}
                    height={h}
                    fill={p.b.delta >= 0 ? '#43d19e' : '#ef6b73'}
                    fillOpacity={0.62}
                  />
                )
              })}
              {cvdPoints && (
                <polyline fill="none" stroke="#38bdf8" strokeWidth={1.7} points={cvdPoints} />
              )}
            </svg>
          </div>
        )
      })()}
      {/* v6 Custom Sandbox Sub-Panes */}
      {sandboxPlots
        .filter(p => p.pane === 'subpane' && p.data.length > 1)
        .map(p => {
          const vals = p.data.map(d => d.value)
          const minV = Math.min(...vals)
          const maxV = Math.max(...vals)
          const span = Math.max(1e-6, maxV - minV)
          const pts = p.data
            .map((d, idx) => {
              const x = (idx / Math.max(1, p.data.length - 1)) * 600
              const y = 44 - ((d.value - minV) / span) * 38
              return `${x.toFixed(1)},${y.toFixed(1)}`
            })
            .join(' ')
          const lastVal = vals[vals.length - 1]
          return (
            <div key={p.name} className="cvd-subpane" data-testid={`sandbox-subpane-${p.name}`}>
              <div className="cvd-header">
                <span className="cvd-title">{p.name}</span>
                <span className="of-source-pill real">Sandbox</span>
                <span style={{ color: p.color }}>{lastVal.toFixed(2)}</span>
              </div>
              <svg viewBox="0 0 600 48" preserveAspectRatio="none" width="100%" height={48} className="cvd-svg">
                <polyline fill="none" stroke={p.color || '#38bdf8'} strokeWidth={1.7} points={pts} />
              </svg>
            </div>
          )
        })}
    </div>
  )
}
