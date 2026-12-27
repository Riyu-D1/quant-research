import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import './styles.css'

import { AlertsPanel } from './AlertsPanel'
import { ChartCanvas } from './ChartCanvas'
import { DecisionCard, DecisionPayload } from './DecisionCard'
import { DiagnosticsDrawer } from './DiagnosticsDrawer'
import { EdgeAnalyticsPanel } from './EdgeAnalyticsPanel'
import {
  IconActivity,
  IconBarChart,
  IconChart,
  IconCpu,
  IconFlask,
  IconLayers,
  IconPause,
  IconPlay,
  IconSearch,
  IconSettings,
  IconShield,
  IconStep,
} from './Icons'
import { OnboardingModal } from './OnboardingModal'
import { PositionsOrdersPanel } from './PositionsOrdersPanel'
import { RegimeStrip } from './RegimeStrip'
import { SettingsModal } from './SettingsModal'
import { SkillsAutopilotView } from './SkillsAutopilotView'
import { StrategySandboxPanel } from './StrategySandboxPanel'
import { TournamentPanel } from './TournamentPanel'
import { V9BenchmarkPanel } from './V9BenchmarkPanel'
import type {
  AppSettings,
  Candle,
  ExternalAgentState,
  HTFZone,
  OrderflowData,
  OrderflowLayers,
  ProBrokerSnapshot,
  ReplayData,
  SandboxPlot,
} from './types'

import { getApiBase, wsUrl } from './apiConfig'
import {
  DEFAULT_PAC_LAYERS,
  PacLayerToggles,
  QuantDrawing,
  QuantPanel,
  QuantProposal,
} from './QuantPanel'
const API_BASE = getApiBase()

type NavView = 'trade' | 'skills' | 'replay' | 'analytics' | 'lab'
type TrayTab = 'positions' | 'orders' | 'history'

const TIMEFRAMES = ['1m', '5m', '15m', '1h', '4h', '1d']
const QUICK_SYMBOLS = [
  { symbol: 'BTCUSDT', label: 'Bitcoin / USDT', group: 'Crypto' },
  { symbol: 'ETHUSDT', label: 'Ethereum / USDT', group: 'Crypto' },
  { symbol: 'SOLUSDT', label: 'Solana / USDT', group: 'Crypto' },
  { symbol: 'AAPL', label: 'Apple Inc.', group: 'US Stocks' },
  { symbol: 'NVDA', label: 'NVIDIA Corp.', group: 'US Stocks' },
  { symbol: 'SPY', label: 'SPDR S&P 500 ETF', group: 'US ETFs' },
  { symbol: 'EURUSD=X', label: 'EUR / USD', group: 'FX' },
  { symbol: 'GC=F', label: 'Gold Futures', group: 'Metals' },
]

const EMPTY_EXTERNAL: ExternalAgentState = { agents: [], drawings: [], trades: [] }
const DEFAULT_OF_LAYERS: OrderflowLayers = {
  volumeProfile: false,
  cvdPane: false,
  footprintWalls: false,
}

function App() {
  const [view, setView] = useState<NavView>('trade')
  const [symbol, setSymbol] = useState('BTCUSDT')
  const [interval, setIntervalTf] = useState('5m')
  const [mode, setMode] = useState<'live' | 'replay'>('live')

  // Market & decision state
  const [candles, setCandles] = useState<Candle[]>([])
  const [feedSource, setFeedSource] = useState<string>('loading')
  const [htfZones, setHtfZones] = useState<HTFZone[]>([])
  const [orderflow, setOrderflow] = useState<OrderflowData | null>(null)
  const [replayData, setReplayData] = useState<ReplayData | null>(null)
  const [decision, setDecision] = useState<DecisionPayload | null>(null)
  const [decisionLoading, setDecisionLoading] = useState(false)
  const [decisionErr, setDecisionErr] = useState<string | null>(null)

  // Replay transport state
  const [cursor, setCursor] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(2)

  // Chart layers popover (clean by default)
  const [layersOpen, setLayersOpen] = useState(false)
  const [showHtfZones, setShowHtfZones] = useState(true)
  const [showAgentOverlays, setShowAgentOverlays] = useState(false)
  const [ofLayers, setOfLayers] = useState<OrderflowLayers>(DEFAULT_OF_LAYERS)
  const [sandboxPlots, setSandboxPlots] = useState<SandboxPlot[]>([])

  // v10 Quant live markup, Undo stack, Confirm Card & mobile 5-tab navigation
  const [pacDrawings, setPacDrawings] = useState<QuantDrawing[]>([])
  const [pacHistory, setPacHistory] = useState<QuantDrawing[][]>([])
  const [pacLayers, setPacLayers] = useState<PacLayerToggles>(DEFAULT_PAC_LAYERS)
  const [activeProposal, setActiveProposal] = useState<QuantProposal | null>(null)
  const [autoTradeMode, setAutoTradeMode] = useState(false)
  const [mobileTab, setMobileTab] = useState<'watchlist' | 'chart' | 'quant' | 'positions' | 'menu'>('chart')

  // Bottom tray state (3 tabs)
  const [trayTab, setTrayTab] = useState<TrayTab>('positions')
  const [trayCollapsed, setTrayCollapsed] = useState(false)
  const [brokerSnap, setBrokerSnap] = useState<ProBrokerSnapshot | null>(null)
  const [emergencyPaused, setEmergencyPaused] = useState(false)

  // Modals / Drawers
  const [symbolModalOpen, setSymbolModalOpen] = useState(false)
  const [symbolQuery, setSymbolQuery] = useState('')
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [diagnosticsOpen, setDiagnosticsOpen] = useState(false)
  const [onboardingOpen, setOnboardingOpen] = useState(() => {
    try {
      return localStorage.getItem('chart_agent_lab_onboarded_v8') !== '1'
    } catch {
      return false
    }
  })

  // Auth token & fee settings
  const [apiToken, setApiToken] = useState(() => {
    try {
      return localStorage.getItem('chart_lab_api_token') || ''
    } catch {
      return ''
    }
  })
  const [feeBps, setFeeBps] = useState(4)
  const [slippageBps, setSlippageBps] = useState(3)

  const authHeaders = useMemo<Record<string, string>>(() => {
    const h: Record<string, string> = {}
    if (apiToken) h.Authorization = `Bearer ${apiToken}`
    return h
  }, [apiToken])

  const symbolInputRef = useRef<HTMLInputElement>(null)

  // v10 Live Auto-Trade paper mode refs (used inside the /ws/live handler without re-subscribing)
  const autoTradeModeRef = useRef(false)
  const apiTokenRef = useRef('')
  const autoTradeLastRef = useRef<Record<string, number>>({})
  useEffect(() => {
    autoTradeModeRef.current = autoTradeMode
  }, [autoTradeMode])
  useEffect(() => {
    apiTokenRef.current = apiToken
  }, [apiToken])

  // Fetch candles + HTF zones + Decision Card
  const loadMarketData = useCallback(async () => {
    setDecisionLoading(true)
    setDecisionErr(null)
    try {
      const [cRes, decRes, mtfRes] = await Promise.all([
        fetch(`${API_BASE}/api/candles?symbol=${encodeURIComponent(symbol)}&interval=${encodeURIComponent(interval)}&limit=200`),
        fetch(`${API_BASE}/api/decision?symbol=${encodeURIComponent(symbol)}&interval=${encodeURIComponent(interval)}&limit=200`),
        fetch(`${API_BASE}/api/mtf/context?symbol=${encodeURIComponent(symbol)}&interval=${encodeURIComponent(interval)}&limit=200`),
      ])
      if (cRes.ok) {
        const cd = await cRes.json()
        const list: Candle[] = cd.candles || []
        setCandles(list)
        setFeedSource(cd.source || 'market')
        setCursor(Math.max(0, list.length - 1))
      }
      if (decRes.ok) {
        const dd = await decRes.json()
        setDecision(dd.decision || null)
      }
      if (mtfRes.ok) {
        const md = await mtfRes.json()
        setHtfZones(md.zones || [])
      }
    } catch (e) {
      setDecisionErr(e instanceof Error ? e.message : 'Unable to reach Chart Agent Lab backend')
      setFeedSource('offline')
    } finally {
      setDecisionLoading(false)
    }
  }, [symbol, interval])

  // Fetch Pro Paper Broker & Risk Guard snapshot for Bottom Tray
  const loadBroker = useCallback(async () => {
    try {
      const [bRes, rRes] = await Promise.all([
        fetch(`${API_BASE}/api/broker/state`, { headers: authHeaders }),
        fetch(`${API_BASE}/api/risk/status`, { headers: authHeaders }),
      ])
      if (bRes.ok) {
        setBrokerSnap(await bRes.json())
      }
      if (rRes.ok) {
        const rd = await rRes.json()
        setEmergencyPaused(Boolean(rd?.emergency_paused))
      }
    } catch {
      // ignore transient poll errors
    }
  }, [authHeaders])

  // Load orderflow only when explicitly enabled in Layers popover
  useEffect(() => {
    if (!ofLayers.cvdPane && !ofLayers.volumeProfile && !ofLayers.footprintWalls) return
    let cancelled = false
    fetch(`${API_BASE}/api/orderflow?symbol=${encodeURIComponent(symbol)}&interval=${encodeURIComponent(interval)}&limit=200`)
      .then(r => (r.ok ? r.json() : null))
      .then(d => {
        if (!cancelled && d) setOrderflow(d)
      })
      .catch(() => {})
    return () => {
      cancelled = true
    }
  }, [symbol, interval, ofLayers])

  useEffect(() => {
    loadMarketData()
  }, [loadMarketData])

  // Subscribe to /ws/live in Live Paper mode so chart, alerts, and promoted Autopilot stay live
  useEffect(() => {
    if (mode !== 'live') return
    let ws: WebSocket | null = null
    let closed = false
    try {
      ws = new WebSocket(
        wsUrl(`/ws/live?symbol=${encodeURIComponent(symbol)}&interval=${encodeURIComponent(interval)}&swarm=true`)
      )
      ws.onmessage = ev => {
        if (closed) return
        try {
          const msg = JSON.parse(ev.data)
          if (msg.event === 'connected' && Array.isArray(msg.candles) && msg.candles.length > 0) {
            setCandles(msg.candles)
            setFeedSource(msg.source || 'live')
            setCursor(msg.candles.length - 1)
          } else if (msg.event === 'candle' && msg.candle) {
            const incoming: Candle = msg.candle
            setCandles(prev => {
              if (prev.length === 0) return [incoming]
              const last = prev[prev.length - 1]
              if (last.open_time === incoming.open_time) {
                return [...prev.slice(0, -1), incoming]
              }
              if (incoming.open_time > last.open_time) {
                return [...prev.slice(-199), incoming]
              }
              return prev
            })
          } else if (msg.event === 'closed_candle' && msg.candle) {
            const incoming: Candle = msg.candle
            setCandles(prev => {
              const filtered = prev.filter(c => c.open_time !== incoming.open_time)
              return [...filtered.slice(-199), incoming]
            })
            // Refresh causal Decision Card & broker snapshot on each closed bar
            fetch(`${API_BASE}/api/decision?symbol=${encodeURIComponent(symbol)}&interval=${encodeURIComponent(interval)}&limit=200`)
              .then(r => (r.ok ? r.json() : null))
              .then(dd => {
                if (!closed && dd?.decision) setDecision(dd.decision)
              })
              .catch(() => {})
            loadBroker()

            // v10 Live Auto-Trade (Paper Only): throttled scan on each closed candle.
            // Backend enforces 5-factor confluence, >=1.5R net after fees, fractional Kelly sizing,
            // Automated Risk Protections and a per-symbol throttle.
            if (autoTradeModeRef.current) {
              const nowMs = Date.now()
              const lastMs = autoTradeLastRef.current[symbol] || 0
              if (nowMs - lastMs >= 15_000) {
                autoTradeLastRef.current[symbol] = nowMs
                const autoHeaders: Record<string, string> = { 'Content-Type': 'application/json' }
                if (apiTokenRef.current) autoHeaders.Authorization = `Bearer ${apiTokenRef.current}`
                fetch(`${API_BASE}/api/quant/analyze`, {
                  method: 'POST',
                  headers: autoHeaders,
                  body: JSON.stringify({
                    symbol,
                    interval,
                    prompt: 'Live Auto-Trade paper scan',
                    auto_execute: true,
                    fast: true,
                    limit: 200,
                  }),
                })
                  .then(r => (r.ok ? r.json() : null))
                  .then(qd => {
                    if (closed || !qd) return
                    if (Array.isArray(qd.drawings)) setPacDrawings(qd.drawings)
                    if (qd.proposal) setActiveProposal(qd.proposal)
                    if (qd.auto_trade?.executed) loadBroker()
                  })
                  .catch(() => {})
              }
            }
          }
        } catch {
          // ignore malformed frames
        }
      }
    } catch {
      // fallback to initial REST snapshot
    }
    return () => {
      closed = true
      if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
        ws.close()
      }
    }
  }, [mode, symbol, interval, loadBroker])

  useEffect(() => {
    loadBroker()
    const id = window.setInterval(loadBroker, 5000)
    return () => window.clearInterval(id)
  }, [loadBroker])

  // Replay playback timer
  useEffect(() => {
    if (mode !== 'replay' || !playing || candles.length === 0) return
    const ms = Math.max(40, Math.round(600 / Math.max(1, speed)))
    const id = window.setInterval(() => {
      setCursor(prev => {
        if (prev >= candles.length - 1) {
          setPlaying(false)
          return prev
        }
        return prev + 1
      })
    }, ms)
    return () => window.clearInterval(id)
  }, [mode, playing, speed, candles.length])

  // Flatten All kill-switch (never resumes trading; Cmd/Ctrl+Shift+F always flattens)
  const handleFlattenAll = useCallback(async () => {
    const ok = window.confirm('Flatten all open paper positions and cancel all working orders?')
    if (!ok) return
    try {
      const res = await fetch(`${API_BASE}/api/risk/kill-switch`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...authHeaders },
        body: JSON.stringify({ symbol, market_price: candles[candles.length - 1]?.close || 0 }),
      })
      if (!res.ok) {
        const msg = await res.text()
        setDecisionErr(`Flatten All failed (${res.status}): ${msg}`)
        return
      }
      setEmergencyPaused(true)
      loadBroker()
      loadMarketData()
    } catch (e) {
      setDecisionErr(e instanceof Error ? e.message : 'Flatten All request failed')
    }
  }, [authHeaders, symbol, candles, loadBroker, loadMarketData])

  const handleResumeTrading = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/api/risk/resume`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...authHeaders },
        body: JSON.stringify({}),
      })
      if (!res.ok) {
        setDecisionErr(`Resume Trading failed (${res.status})`)
        return
      }
      setEmergencyPaused(false)
      loadBroker()
      loadMarketData()
    } catch (e) {
      setDecisionErr(e instanceof Error ? e.message : 'Resume Trading request failed')
    }
  }, [authHeaders, loadBroker, loadMarketData])

  const handleClosePosition = async (sym: string, markPrice: number) => {
    try {
      await fetch(`${API_BASE}/api/broker/positions/${encodeURIComponent(sym)}/close`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...authHeaders },
        body: JSON.stringify({ price: markPrice }),
      })
      loadBroker()
    } catch {
      // ignore
    }
  }

  const handleCancelOrder = async (orderId: string) => {
    try {
      await fetch(`${API_BASE}/api/broker/orders/${encodeURIComponent(orderId)}`, {
        method: 'DELETE',
        headers: authHeaders,
      })
      loadBroker()
    } catch {
      // ignore
    }
  }

  // Global keyboard shortcuts: Cmd/Ctrl+K, Space, ArrowRight, Cmd/Ctrl+Shift+F
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      const inInput = target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT')

      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setSymbolModalOpen(prev => !prev)
        setTimeout(() => symbolInputRef.current?.focus(), 20)
        return
      }
      if ((e.metaKey || e.ctrlKey) && e.shiftKey && e.key.toLowerCase() === 'f') {
        e.preventDefault()
        handleFlattenAll()
        return
      }
      if (e.key === 'Escape') {
        setSymbolModalOpen(false)
        setLayersOpen(false)
        return
      }
      if (inInput) return

      if (e.code === 'Space') {
        e.preventDefault()
        if (mode !== 'replay') {
          setMode('replay')
          setCursor(prev => (prev >= candles.length - 1 ? Math.max(20, Math.floor(candles.length * 0.6)) : prev))
          setPlaying(true)
        } else {
          setPlaying(p => !p)
        }
      } else if (e.key === 'ArrowRight') {
        e.preventDefault()
        if (mode !== 'replay') {
          setMode('replay')
          setPlaying(false)
          setCursor(Math.max(20, Math.floor(candles.length * 0.6)))
        } else {
          setPlaying(false)
          setCursor(prev => Math.min(Math.max(0, candles.length - 1), prev + 1))
        }
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [mode, candles.length, handleFlattenAll])

  const lastPrice = candles[candles.length - 1]?.close ?? 0
  const positions = brokerSnap?.positions || []
  const orders = brokerSnap?.working_orders || []
  const closedTrades = brokerSnap?.closed_trades || []
  const winCount = closedTrades.filter(t => t.net_pnl > 0).length
  const winRatePct = brokerSnap?.win_rate != null
    ? brokerSnap.win_rate * 100
    : closedTrades.length
      ? (winCount / closedTrades.length) * 100
      : 0
  const unrealized = brokerSnap?.unrealized_pnl ?? 0
  const realized = brokerSnap?.realized_pnl ?? 0
  const equity = brokerSnap?.equity ?? 10000
  const drawdownPct = brokerSnap?.drawdown_pct ?? (
    brokerSnap?.initial_equity
      ? Math.max(0, ((brokerSnap.initial_equity - equity) / brokerSnap.initial_equity) * 100)
      : 0
  )
  const maxDrawdownPct = brokerSnap?.max_drawdown_pct ?? drawdownPct
  const dailyRealized = brokerSnap?.daily_realized_pnl ?? 0
  const edgeTrades = closedTrades.map(t => ({
    side: (t.side === 'short' ? 'short' : 'long') as 'long' | 'short',
    size_pct: 0,
    entry: t.entry_price,
    exit: t.exit_price,
    stop_loss: null,
    take_profit: null,
    reason: t.reason,
    fee: t.fees,
    pnl: t.net_pnl,
    pnl_pct: null,
    r_multiple: null,
    opened_index: 0,
    closed_index: null,
    opened_time: t.opened_at,
    closed_time: t.closed_at,
    patterns: [],
    regime_label: t.regime || 'unknown',
  }))
  const edgeEquityCurve = (brokerSnap?.equity_curve || []).map(pt => ({
    time: pt.ts > 1e12 ? Math.floor(pt.ts / 1000) : pt.ts,
    equity: pt.equity,
  }))

  const filteredSymbols = QUICK_SYMBOLS.filter(
    s =>
      s.symbol.toLowerCase().includes(symbolQuery.trim().toLowerCase()) ||
      s.label.toLowerCase().includes(symbolQuery.trim().toLowerCase())
  )

  const toggleMode = () => {
    if (mode === 'live') {
      setMode('replay')
      setPlaying(false)
      setCursor(Math.max(20, Math.floor(candles.length * 0.7)))
    } else {
      setMode('live')
      setPlaying(false)
      setCursor(Math.max(0, candles.length - 1))
    }
  }

  const onTrayTabClick = (tab: TrayTab) => {
    if (trayTab === tab) {
      setTrayCollapsed(c => !c)
    } else {
      setTrayTab(tab)
      setTrayCollapsed(false)
    }
  }

  const selectedAgents = useMemo<Record<string, boolean>>(() => ({}), [])

  return (
    <div className="terminal-shell">
      {/* 1. Slim Top Bar (<= 48px) */}
      <header className="topbar">
        <div className="topbar-left">
          <button
            className="symbol-trigger"
            onClick={() => {
              setSymbolModalOpen(true)
              setTimeout(() => symbolInputRef.current?.focus(), 20)
            }}
            aria-label="Search symbol"
            data-testid="symbol-trigger"
          >
            <IconSearch size={14} />
            <span className="tabular">{symbol}</span>
            <span className="kbd">⌘K</span>
          </button>

          <select
            className="tf-select"
            value={interval}
            onChange={e => setIntervalTf(e.target.value)}
            aria-label="Timeframe"
          >
            {TIMEFRAMES.map(tf => (
              <option key={tf} value={tf}>{tf}</option>
            ))}
          </select>

          <div className="feed-status" title={`Feed: ${feedSource}`}>
            <span className={`status-dot ${feedSource === 'offline' ? 'err' : feedSource === 'synthetic' ? 'warn' : 'ok'}`} />
            <span>{feedSource === 'offline' ? 'Offline' : mode === 'replay' ? 'Replay' : 'Live Paper'}</span>
          </div>
        </div>

        <div className="topbar-center">
          <button
            className={`btn btn-sm ${mode === 'replay' ? 'btn-primary' : ''}`}
            onClick={toggleMode}
            aria-label="Toggle Live or Replay mode"
            data-testid="mode-toggle"
          >
            {mode === 'live' ? 'Replay Mode' : 'Exit Replay'}
          </button>

          {mode === 'replay' && (
            <div className="replay-inline" data-testid="replay-transport">
              <button
                className="btn btn-sm btn-icon"
                onClick={() => setPlaying(p => !p)}
                aria-label={playing ? 'Pause replay' : 'Play replay'}
              >
                {playing ? <IconPause size={14} /> : <IconPlay size={14} />}
              </button>
              <button
                className="btn btn-sm btn-icon"
                onClick={() => {
                  setPlaying(false)
                  setCursor(prev => Math.min(Math.max(0, candles.length - 1), prev + 1))
                }}
                aria-label="Step forward one bar"
              >
                <IconStep size={14} />
              </button>
              <select
                className="tf-select"
                style={{ height: '28px' }}
                value={speed}
                onChange={e => setSpeed(Number(e.target.value))}
                aria-label="Replay speed"
              >
                {[1, 2, 5, 10, 25].map(s => (
                  <option key={s} value={s}>{s}x</option>
                ))}
              </select>
              <span className="tabular muted-text" style={{ fontSize: '11px', padding: '0 6px' }}>
                Bar {cursor + 1}/{candles.length}
              </span>
            </div>
          )}
        </div>

        <div className="topbar-right">
          <button
            className={`btn btn-sm ${emergencyPaused ? 'btn-primary' : 'btn-danger'}`}
            onClick={emergencyPaused ? handleResumeTrading : handleFlattenAll}
            aria-label={emergencyPaused ? 'Resume paper trading' : 'Flatten all paper positions'}
          >
            <IconShield size={14} />
            <span>{emergencyPaused ? 'Resume Trading' : 'Flatten All'}</span>
          </button>
          <button
            className="btn btn-sm btn-icon"
            onClick={() => setDiagnosticsOpen(true)}
            aria-label="System Diagnostics"
            title="System Diagnostics"
          >
            <IconActivity size={15} />
          </button>
          <button
            className="btn btn-sm btn-icon"
            onClick={() => setSettingsOpen(true)}
            aria-label="Settings"
            title="Settings"
          >
            <IconSettings size={15} />
          </button>
        </div>
      </header>

      {/* 2. Body: Left Slim Rail (5 views) + Active Workspace */}
      <div className="terminal-body">
        <nav className="nav-rail" aria-label="Primary navigation">
          <button
            className={`nav-item ${view === 'trade' ? 'active' : ''}`}
            onClick={() => setView('trade')}
            aria-label="Trade"
            title="Trade"
          >
            <IconChart size={16} />
            <span>Trade</span>
          </button>
          <button
            className={`nav-item ${view === 'skills' ? 'active' : ''}`}
            onClick={() => setView('skills')}
            aria-label="Autopilot and Skills"
            title="Autopilot & Skills"
          >
            <IconCpu size={16} />
            <span>Skills</span>
          </button>
          <button
            className={`nav-item ${view === 'replay' ? 'active' : ''}`}
            onClick={() => setView('replay')}
            aria-label="Replay and Tournament"
            title="Replay & Tournament"
          >
            <IconPlay size={16} />
            <span>Replay</span>
          </button>
          <button
            className={`nav-item ${view === 'analytics' ? 'active' : ''}`}
            onClick={() => setView('analytics')}
            aria-label="Analytics"
            title="Analytics"
          >
            <IconBarChart size={16} />
            <span>Edge</span>
          </button>
          <button
            className={`nav-item ${view === 'lab' ? 'active' : ''}`}
            onClick={() => setView('lab')}
            aria-label="Lab"
            title="Strategy Lab & Alerts"
          >
            <IconFlask size={16} />
            <span>Lab</span>
          </button>
        </nav>

        {/* Primary View 1: Trade */}
        {view === 'trade' && (
          <main className="trade-layout">
            <div className="trade-main">
              <div className="chart-stage" data-testid="chart-stage">
                <div className="chart-layers-wrap">
                  <button
                    className="btn btn-sm"
                    onClick={() => setLayersOpen(o => !o)}
                    aria-label="Chart Layers"
                    data-testid="layers-btn"
                  >
                    <IconLayers size={13} />
                    <span>Layers</span>
                  </button>
                  {layersOpen && (
                    <div className="layers-popover" data-testid="layers-popover">
                      <label>
                        <input
                          type="checkbox"
                          checked={showHtfZones}
                          onChange={e => setShowHtfZones(e.target.checked)}
                        />
                        <span>HTF Key Levels</span>
                      </label>
                      <label>
                        <input
                          type="checkbox"
                          checked={showAgentOverlays}
                          onChange={e => setShowAgentOverlays(e.target.checked)}
                        />
                        <span>Agent Cursors &amp; Zones</span>
                      </label>
                      <label>
                        <input
                          type="checkbox"
                          checked={ofLayers.cvdPane}
                          onChange={e => setOfLayers(l => ({ ...l, cvdPane: e.target.checked }))}
                        />
                        <span>Orderflow CVD Pane</span>
                      </label>
                      <label>
                        <input
                          type="checkbox"
                          checked={ofLayers.footprintWalls}
                          onChange={e => setOfLayers(l => ({ ...l, footprintWalls: e.target.checked }))}
                        />
                        <span>Orderbook Walls</span>
                      </label>
                    </div>
                  )}
                </div>

                <ChartCanvas
                  candles={candles}
                  replay={replayData}
                  cursor={mode === 'replay' ? cursor : Math.max(0, candles.length - 1)}
                  selected={selectedAgents}
                  externalState={EMPTY_EXTERNAL}
                  orderflow={orderflow}
                  orderflowLayers={ofLayers}
                  sandboxPlots={sandboxPlots}
                  htfZones={htfZones}
                  showHtfZones={showHtfZones}
                  showAgentOverlays={showAgentOverlays}
                  pacDrawings={pacDrawings}
                  pacLayers={pacLayers}
                  activePosition={positions.find(p => p.symbol.toUpperCase() === symbol.toUpperCase()) || null}
                  onPositionScaleClose={async (sym, frac) => {
                    await fetch(`${API_BASE}/api/broker/positions/${encodeURIComponent(sym)}/close`, {
                      method: 'POST',
                      headers: { 'Content-Type': 'application/json', ...authHeaders },
                      body: JSON.stringify({ fraction: frac }),
                    })
                    loadBroker()
                  }}
                  onPositionReverse={async sym => {
                    await fetch(`${API_BASE}/api/broker/positions/${encodeURIComponent(sym)}/reverse`, {
                      method: 'POST',
                      headers: { 'Content-Type': 'application/json', ...authHeaders },
                      body: JSON.stringify({}),
                    })
                    loadBroker()
                  }}
                  onPositionLevelsChange={async (sym, levels) => {
                    await fetch(`${API_BASE}/api/broker/positions/${encodeURIComponent(sym)}`, {
                      method: 'PATCH',
                      headers: { 'Content-Type': 'application/json', ...authHeaders },
                      body: JSON.stringify(levels),
                    })
                    loadBroker()
                  }}
                  decisionSetup={
                    decision
                      ? {
                          action: decision.action,
                          entry: decision.entry,
                          stop: decision.stop,
                          target: decision.target,
                        }
                      : null
                  }
                />
              </div>

              {/* v10 Vela-style Quant Live Chart-Drawing & Paper Confirm Card */}
              <div className={`quant-stage-wrap ${mobileTab === 'quant' ? 'mobile-active' : ''}`}>
                <QuantPanel
                  symbol={symbol}
                  interval={interval}
                  apiToken={apiToken}
                  layers={pacLayers}
                  onLayersChange={setPacLayers}
                  drawingsCount={pacDrawings.length}
                  canUndo={pacHistory.length > 0}
                  onUndo={() => {
                    setPacHistory(prev => {
                      if (prev.length === 0) return prev
                      const nextStack = prev.slice(0, -1)
                      setPacDrawings(prev[prev.length - 1] || [])
                      return nextStack
                    })
                  }}
                  onClear={() => {
                    if (pacDrawings.length > 0) {
                      setPacHistory(h => [...h.slice(-19), pacDrawings])
                    }
                    setPacDrawings([])
                    setActiveProposal(null)
                  }}
                  onResult={res => {
                    setPacHistory(h => [...h.slice(-19), pacDrawings])
                    setPacDrawings(res.drawings)
                    setActiveProposal(res.proposal)
                    if (res.autoTrade?.executed) loadBroker()
                  }}
                  activeProposal={activeProposal}
                  onDismissProposal={() => setActiveProposal(null)}
                  onApproveProposal={async prop => {
                    const res = await fetch(`${API_BASE}/api/broker/orders`, {
                      method: 'POST',
                      headers: { 'Content-Type': 'application/json', ...authHeaders },
                      body: JSON.stringify({
                        symbol: prop.symbol,
                        side: prop.side,
                        order_type: 'market',
                        qty: prop.qty,
                        price: prop.entry,
                        stop_loss: prop.stop_loss,
                        take_profit: prop.take_profit,
                        breakeven_r: 1.0,
                        scale_out_r: 1.35,
                        scale_out_fraction: 0.45,
                        notes: `quant_confirm:${prop.skill_id}`,
                      }),
                    })
                    if (!res.ok) {
                      const body = await res.json().catch(() => ({}))
                      throw new Error(body.detail || `Paper order rejected (HTTP ${res.status})`)
                    }
                    setActiveProposal(null)
                    loadBroker()
                  }}
                  autoTradeMode={autoTradeMode}
                  onAutoTradeModeChange={setAutoTradeMode}
                />
              </div>

              {/* Collapsible 3-Tab Bottom Tray */}
              <section className={`bottom-tray ${trayCollapsed ? 'collapsed' : ''}`} aria-label="Paper Broker Tray">
                <div className="tray-header">
                  <div className="tray-tabs">
                    <button
                      className={`tray-tab ${trayTab === 'positions' && !trayCollapsed ? 'active' : ''}`}
                      onClick={() => onTrayTabClick('positions')}
                    >
                      Open Positions ({positions.length})
                    </button>
                    <button
                      className={`tray-tab ${trayTab === 'orders' && !trayCollapsed ? 'active' : ''}`}
                      onClick={() => onTrayTabClick('orders')}
                    >
                      Working Orders ({orders.length})
                    </button>
                    <button
                      className={`tray-tab ${trayTab === 'history' && !trayCollapsed ? 'active' : ''}`}
                      onClick={() => onTrayTabClick('history')}
                    >
                      Closed Trades ({closedTrades.length})
                    </button>
                  </div>
                  <div className="tray-metrics tabular">
                    <span>
                      Unrealized
                      <strong className={unrealized >= 0 ? 'pos-text' : 'neg-text'}>
                        {unrealized >= 0 ? '+' : ''}${unrealized.toFixed(2)}
                      </strong>
                    </span>
                    <span>
                      Realized
                      <strong className={realized >= 0 ? 'pos-text' : 'neg-text'}>
                        {realized >= 0 ? '+' : ''}${realized.toFixed(2)}
                      </strong>
                    </span>
                    <span>
                      Win Rate<strong>{winRatePct.toFixed(0)}%</strong>
                    </span>
                    <span>
                      Drawdown<strong className={drawdownPct > 0 ? 'neg-text' : ''}>{drawdownPct.toFixed(1)}%</strong>
                    </span>
                    <span>
                      Max DD<strong>{maxDrawdownPct.toFixed(1)}%</strong>
                    </span>
                    <span>
                      Day realized
                      <strong className={dailyRealized >= 0 ? 'pos-text' : 'neg-text'}>
                        {dailyRealized >= 0 ? '+' : ''}${dailyRealized.toFixed(2)}
                      </strong>
                    </span>
                  </div>
                </div>

                {!trayCollapsed && (
                  <div className="tray-content">
                    {trayTab === 'positions' && (
                      positions.length === 0 ? (
                        <div className="empty-state">No open paper positions.</div>
                      ) : (
                        <table className="data-table">
                          <thead>
                            <tr>
                              <th>Symbol</th>
                              <th>Side</th>
                              <th>Qty</th>
                              <th>Entry</th>
                              <th>Mark</th>
                              <th>Stop / Target</th>
                              <th>Unrealized P&amp;L</th>
                              <th>Action</th>
                            </tr>
                          </thead>
                          <tbody>
                            {positions.map(p => (
                              <tr key={p.symbol}>
                                <td className="tabular">{p.symbol}</td>
                                <td className={p.side === 'long' ? 'pos-text' : 'neg-text'}>{p.side}</td>
                                <td className="tabular">{p.qty}</td>
                                <td className="tabular">{p.entry_price.toFixed(2)}</td>
                                <td className="tabular">{p.mark_price.toFixed(2)}</td>
                                <td className="tabular">
                                  {p.stop_loss ? p.stop_loss.toFixed(2) : '—'} / {p.take_profit ? p.take_profit.toFixed(2) : '—'}
                                </td>
                                <td className={`tabular ${p.unrealized_pnl >= 0 ? 'pos-text' : 'neg-text'}`}>
                                  {p.unrealized_pnl >= 0 ? '+' : ''}${p.unrealized_pnl.toFixed(2)}
                                </td>
                                <td>
                                  <button
                                    className="btn btn-sm btn-danger"
                                    onClick={() => handleClosePosition(p.symbol, p.mark_price)}
                                  >
                                    Close
                                  </button>
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      )
                    )}

                    {trayTab === 'orders' && (
                      orders.length === 0 ? (
                        <div className="empty-state">No working paper orders.</div>
                      ) : (
                        <table className="data-table">
                          <thead>
                            <tr>
                              <th>Symbol</th>
                              <th>Type</th>
                              <th>Side</th>
                              <th>Qty</th>
                              <th>Limit / Stop</th>
                              <th>Action</th>
                            </tr>
                          </thead>
                          <tbody>
                            {orders.map(o => (
                              <tr key={o.id}>
                                <td className="tabular">{o.symbol}</td>
                                <td>{o.order_type}</td>
                                <td>{o.side}</td>
                                <td className="tabular">{o.qty}</td>
                                <td className="tabular">{o.limit_price ?? o.stop_price ?? '—'}</td>
                                <td>
                                  <button className="btn btn-sm" onClick={() => handleCancelOrder(o.id)}>
                                    Cancel
                                  </button>
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      )
                    )}

                    {trayTab === 'history' && (
                      closedTrades.length === 0 ? (
                        <div className="empty-state">No closed paper trades yet.</div>
                      ) : (
                        <table className="data-table">
                          <thead>
                            <tr>
                              <th>Symbol</th>
                              <th>Side</th>
                              <th>Entry</th>
                              <th>Exit</th>
                              <th>Net P&amp;L</th>
                              <th>Reason</th>
                            </tr>
                          </thead>
                          <tbody>
                            {closedTrades.slice(0, 30).map(t => (
                              <tr key={t.id}>
                                <td className="tabular">{t.symbol}</td>
                                <td>{t.side}</td>
                                <td className="tabular">{t.entry_price.toFixed(2)}</td>
                                <td className="tabular">{t.exit_price.toFixed(2)}</td>
                                <td className={`tabular ${t.net_pnl >= 0 ? 'pos-text' : 'neg-text'}`}>
                                  {t.net_pnl >= 0 ? '+' : ''}${t.net_pnl.toFixed(2)}
                                </td>
                                <td className="muted-text">{t.reason}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      )
                    )}
                  </div>
                )}
              </section>
            </div>

            {/* Right "Now" Panel — Plain-English Decision Card */}
            <DecisionCard
              decision={decision}
              loading={decisionLoading}
              error={decisionErr}
              symbol={symbol}
            />
          </main>
        )}

        {/* Primary View 2: Autopilot & Skills */}
        {view === 'skills' && (
          <SkillsAutopilotView
            apiBase={API_BASE}
            symbol={symbol}
            interval={interval}
            authHeaders={authHeaders}
            onSkillsChanged={loadMarketData}
          />
        )}

        {/* Primary View 3: Replay & Tournament */}
        {view === 'replay' && (
          <div className="view-scroll">
            <V9BenchmarkPanel
              apiBase={API_BASE}
              symbol={symbol}
              interval={interval}
              authHeaders={authHeaders}
            />
            <section className="panel-section">
              <RegimeStrip symbol={symbol} interval={interval} showStrategies />
              <TournamentPanel
                symbol={symbol}
                interval={interval}
                feeBps={feeBps}
                slippageBps={slippageBps}
                apiToken={apiToken}
              />
            </section>
          </div>
        )}

        {/* Primary View 4: Analytics */}
        {view === 'analytics' && (
          <div className="view-scroll">
            <div className="view-header">
              <div>
                <h2 className="view-title">Edge Analytics &amp; Session Breakdown</h2>
                <p className="view-subtitle">
                  Plain-English equity curve, session × volatility regime performance, and trade breakdown.
                </p>
              </div>
            </div>
            <section className="panel-section">
              <EdgeAnalyticsPanel
                trades={edgeTrades}
                candles={candles}
                equityCurve={edgeEquityCurve}
                apiToken={apiToken}
              />
            </section>
          </div>
        )}

        {/* Primary View 5: Lab (Sandbox, Alerts, MCP/API) */}
        {view === 'lab' && (
          <div className="view-scroll">
            <div className="view-header">
              <div>
                <h2 className="view-title">Strategy Lab, Alerts &amp; MCP</h2>
                <p className="view-subtitle">
                  AST-validated custom indicator sandbox, real-time alert rules, and local MCP server tools.
                </p>
              </div>
            </div>
            <section className="panel-section">
              <RegimeStrip symbol={symbol} interval={interval} showStrategies />
              <StrategySandboxPanel
                symbol={symbol}
                interval={interval}
                feeBps={feeBps}
                slippageBps={slippageBps}
                apiToken={apiToken}
                onPlotsChange={setSandboxPlots}
              />
            </section>
            <section className="panel-section">
              <PositionsOrdersPanel symbol={symbol} currentPrice={lastPrice} apiToken={apiToken} />
            </section>
            <section className="panel-section">
              <AlertsPanel symbol={symbol} currentPrice={lastPrice} apiToken={apiToken} />
            </section>
          </div>
        )}
      </div>

      {/* Quick Symbol Switcher Modal (Cmd/Ctrl+K) */}
      {symbolModalOpen && (
        <div className="modal-backdrop" onClick={() => setSymbolModalOpen(false)} data-testid="symbol-modal">
          <div className="modal-card" onClick={e => e.stopPropagation()}>
            <div className="view-header">
              <h3 className="view-title">Switch Symbol</h3>
              <button className="btn btn-sm" onClick={() => setSymbolModalOpen(false)}>Close</button>
            </div>
            <input
              ref={symbolInputRef}
              className="input-field"
              placeholder="Type symbol (e.g. BTCUSDT, NVDA, SPY, EURUSD=X) and press Enter…"
              value={symbolQuery}
              onChange={e => setSymbolQuery(e.target.value)}
              onKeyDown={e => {
                if (e.key === 'Enter' && symbolQuery.trim()) {
                  setSymbol(symbolQuery.trim().toUpperCase())
                  setSymbolQuery('')
                  setSymbolModalOpen(false)
                }
              }}
            />
            <div className="skills-grid" style={{ gridTemplateColumns: 'repeat(2, 1fr)' }}>
              {filteredSymbols.map(item => (
                <button
                  key={item.symbol}
                  className="btn"
                  style={{ justifyContent: 'space-between' }}
                  onClick={() => {
                    setSymbol(item.symbol)
                    setSymbolQuery('')
                    setSymbolModalOpen(false)
                  }}
                >
                  <span className="tabular">{item.symbol}</span>
                  <span className="muted-text" style={{ fontSize: '11px' }}>{item.group}</span>
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Settings Modal */}
      <SettingsModal
        open={settingsOpen}
        apiToken={apiToken}
        onTokenChange={tok => {
          setApiToken(tok)
          try {
            localStorage.setItem('chart_lab_api_token', tok)
          } catch {
            // ignore
          }
        }}
        onClose={() => setSettingsOpen(false)}
        onSaved={(s: AppSettings) => {
          if (typeof s.default_fee_bps === 'number') setFeeBps(s.default_fee_bps)
          if (typeof s.default_slippage_bps === 'number') setSlippageBps(s.default_slippage_bps)
          setSettingsOpen(false)
          loadMarketData()
        }}
      />

      {/* Diagnostics Drawer */}
      <DiagnosticsDrawer open={diagnosticsOpen} onClose={() => setDiagnosticsOpen(false)} />

      {/* First-Run Onboarding Modal */}
      <OnboardingModal
        open={onboardingOpen}
        onDismiss={() => {
          setOnboardingOpen(false)
          try {
            localStorage.setItem('chart_agent_lab_onboarded_v8', '1')
          } catch {
            // ignore
          }
        }}
        onOpenSettings={() => {
          setOnboardingOpen(false)
          setSettingsOpen(true)
        }}
      />

      {/* v10 Vela-style Mobile 5-Tab Bottom Navigation Bar (<= 768px) */}
      <nav className="mobile-bottom-nav" aria-label="Mobile Navigation" data-testid="mobile-bottom-nav">
        <button
          type="button"
          className={`mobile-tab ${mobileTab === 'watchlist' ? 'active' : ''}`}
          onClick={() => {
            setMobileTab('watchlist')
            setSymbolModalOpen(true)
          }}
        >
          <span>Watchlist</span>
        </button>
        <button
          type="button"
          className={`mobile-tab ${mobileTab === 'chart' && view === 'trade' ? 'active' : ''}`}
          onClick={() => {
            setView('trade')
            setMobileTab('chart')
          }}
        >
          <span>Chart</span>
        </button>
        <button
          type="button"
          className={`mobile-tab ${mobileTab === 'quant' && view === 'trade' ? 'active' : ''}`}
          onClick={() => {
            setView('trade')
            setMobileTab('quant')
          }}
        >
          <span>Quant</span>
        </button>
        <button
          type="button"
          className={`mobile-tab ${mobileTab === 'positions' ? 'active' : ''}`}
          onClick={() => {
            setView('trade')
            setMobileTab('positions')
            setTrayTab('positions')
            setTrayCollapsed(false)
          }}
        >
          <span>Positions</span>
        </button>
        <button
          type="button"
          className={`mobile-tab ${mobileTab === 'menu' ? 'active' : ''}`}
          onClick={() => {
            setMobileTab('menu')
            setSettingsOpen(true)
          }}
        >
          <span>Menu</span>
        </button>
      </nav>
    </div>
  )
}

const rootEl = document.getElementById('root')
if (rootEl) {
  createRoot(rootEl).render(<App />)
}
