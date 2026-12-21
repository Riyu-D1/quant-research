import React, { useEffect, useRef, useState } from 'react'
import { ChartCanvas } from './ChartCanvas'
import { Candle, ExternalAgentState, OrderflowLayers, ReplayData } from './types'

type Props = {
  slotId: string
  initialSymbol: string
  initialInterval: string
  initialPreset: string
  feeBps: number
  slippageBps: number
  orderflowLayers: OrderflowLayers
  syncedTime: number | null
  onCrosshairTime: (t: number | null) => void
  compactHeight: number
}

const SYMBOLS = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'BNBUSDT']
const INTERVALS = ['1m', '5m', '15m']
const PRESETS = [
  { id: 'scalping_6', label: 'Scalping (6)' },
  { id: 'smc_orderflow_5', label: 'SMC+Flow (5)' },
  { id: 'hybrid_llm_algo_8', label: 'Hybrid (8)' },
]
const EMPTY_EXT: ExternalAgentState = { agents: [], drawings: [], trades: [] }

export function MultiChartTile({
  slotId,
  initialSymbol,
  initialInterval,
  initialPreset,
  feeBps,
  slippageBps,
  orderflowLayers,
  syncedTime,
  onCrosshairTime,
  compactHeight,
}: Props) {
  const [symbol, setSymbol] = useState(initialSymbol)
  const [interval, setInterval] = useState(initialInterval)
  const [preset, setPreset] = useState(initialPreset)
  const [live, setLive] = useState(false)
  const [replay, setReplay] = useState<ReplayData | null>(null)
  const [candles, setCandles] = useState<Candle[]>([])
  const [loading, setLoading] = useState(false)
  const wsRef = useRef<WebSocket | null>(null)

  useEffect(() => {
    if (live) return
    let cancelled = false
    setLoading(true)
    fetch(
      `/api/swarm/replay?symbol=${encodeURIComponent(symbol)}&interval=${encodeURIComponent(interval)}&limit=140&fee_bps=${feeBps}&slippage_bps=${slippageBps}&preset_id=${encodeURIComponent(preset)}`
    )
      .then(r => r.json())
      .then((data: ReplayData) => {
        if (cancelled) return
        setReplay(data)
        setCandles(data.candles || [])
      })
      .catch(() => {})
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [symbol, interval, preset, feeBps, slippageBps, live])

  useEffect(() => {
    if (!live) {
      if (wsRef.current) {
        wsRef.current.close()
        wsRef.current = null
      }
      return
    }
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const ws = new WebSocket(
      `${proto}//${window.location.host}/ws/live?symbol=${encodeURIComponent(symbol)}&interval=${encodeURIComponent(interval)}&fee_bps=${feeBps}&slippage_bps=${slippageBps}&swarm=true&preset_id=${encodeURIComponent(preset)}`
    )
    wsRef.current = ws
    ws.onmessage = ev => {
      try {
        const msg = JSON.parse(ev.data)
        if (msg.event === 'connected') {
          setCandles(msg.candles || [])
          setReplay(prev => ({
            ...(prev || ({} as ReplayData)),
            candles: msg.candles || [],
            agents: msg.snapshot?.agents || {},
            patterns_feed: msg.snapshot?.patterns_feed || [],
            tool_calls: msg.snapshot?.tool_calls || [],
            reflections: [],
            committee_decisions: msg.snapshot?.committee_decisions || [],
            guard_events: msg.snapshot?.guard_events || [],
            dataset_events: [],
            orderflow: msg.snapshot?.orderflow,
            consensus: msg.snapshot?.consensus,
          }))
        } else if (msg.event === 'candle_tick' && msg.candle) {
          setCandles(prev => {
            if (!prev.length) return [msg.candle]
            const copy = [...prev]
            if (copy[copy.length - 1].open_time === msg.candle.open_time) copy[copy.length - 1] = msg.candle
            else copy.push(msg.candle)
            return copy
          })
        } else if (msg.event === 'orderflow_tick' && msg.orderflow) {
          setReplay(prev => (prev ? { ...prev, orderflow: msg.orderflow } : prev))
        } else if (msg.event === 'closed_candle' && msg.candle) {
          setCandles(prev => [...prev.filter(c => c.open_time !== msg.candle.open_time), msg.candle])
          if (msg.snapshot) {
            setReplay(prev =>
              prev
                ? {
                    ...prev,
                    agents: msg.snapshot.agents || prev.agents,
                    orderflow: msg.snapshot.orderflow || prev.orderflow,
                    consensus: msg.snapshot.consensus || prev.consensus,
                  }
                : prev
            )
          }
        }
      } catch {
        // ignore malformed WS frames
      }
    }
    return () => {
      ws.close()
      wsRef.current = null
    }
  }, [live, symbol, interval, preset, feeBps, slippageBps])

  const selected: Record<string, boolean> = {}
  if (replay?.agents) {
    Object.keys(replay.agents)
      .slice(0, 3)
      .forEach(k => {
        selected[k] = true
      })
  }
  const consensus = replay?.consensus

  return (
    <div className="multi-tile" data-slot={slotId}>
      <div className="multi-tile-bar">
        <select value={symbol} onChange={e => setSymbol(e.target.value)}>
          {SYMBOLS.map(s => (
            <option key={s} value={s}>{s}</option>
          ))}
        </select>
        <select value={interval} onChange={e => setInterval(e.target.value)}>
          {INTERVALS.map(iv => (
            <option key={iv} value={iv}>{iv}</option>
          ))}
        </select>
        <select value={preset} onChange={e => setPreset(e.target.value)}>
          {PRESETS.map(p => (
            <option key={p.id} value={p.id}>{p.label}</option>
          ))}
        </select>
        <button className={live ? 'btn-live active' : 'btn-live'} onClick={() => setLive(v => !v)}>
          {live ? 'LIVE' : 'Replay'}
        </button>
        {consensus && (
          <span className={`mini-consensus ${consensus.direction}`}>
            {consensus.direction.toUpperCase()} {consensus.conviction_pct.toFixed(0)}%
          </span>
        )}
        {loading && <span className="muted-tiny">loading...</span>}
      </div>
      <ChartCanvas
        candles={candles}
        replay={replay}
        cursor={Math.max(0, candles.length - 1)}
        selected={selected}
        externalState={EMPTY_EXT}
        orderflow={replay?.orderflow}
        orderflowLayers={orderflowLayers}
        height={compactHeight}
        syncedTime={syncedTime}
        onCrosshairTime={onCrosshairTime}
        compact
      />
    </div>
  )
}
