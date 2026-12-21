import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { ChartCanvas } from './ChartCanvas'
import { EquityChart } from './EquityChart'
import { MultiChartTile } from './MultiChartTile'
import { SettingsModal } from './SettingsModal'
import { SwarmPanel } from './SwarmPanel'
import { TournamentPanel } from './TournamentPanel'
import { TradeAutopsyCard } from './TradeAutopsyCard'
import { SymbolSearchBar } from './SymbolSearchBar'
import { StrategySandboxPanel } from './StrategySandboxPanel'
import { EdgeAnalyticsPanel } from './EdgeAnalyticsPanel'
import { AlertsPanel } from './AlertsPanel'
import { PositionsOrdersPanel } from './PositionsOrdersPanel'
import { AutopilotPanel } from './AutopilotPanel'
import { DiagnosticsDrawer } from './DiagnosticsDrawer'
import { OnboardingModal } from './OnboardingModal'
import {
  AGENT_COLORS,
  AlertEvent,
  AppSettings,
  AutopsySnapshot,
  Candle,
  ExternalAgentState,
  GlobalRiskStatus,
  LayoutMode,
  MarketProfile,
  MCPStatus,
  MTFContext,
  OrderflowLayers,
  OverlayFilter,
  RegimeTag,
  ReplayData,
  SandboxPlot,
  SwarmConsensus,
  SwarmState,
  TournamentTrade,
  Trade,
} from './types'
import './styles.css'

const API = import.meta.env.VITE_API_URL ?? ''

function wsBaseUrl(): string {
  if (API) return API.replace(/^http/, 'ws')
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${proto}//${window.location.host}`
}

type SideTab = 'swarm' | 'positions' | 'autopilot' | 'feed' | 'leaderboard' | 'memory' | 'tournament' | 'sandbox' | 'edge' | 'alerts' | 'api'

function App() {
  const [runMode, setRunMode] = useState<'replay' | 'live'>('replay')
  const [symbol, setSymbol] = useState('BTCUSDT')
  const [interval, setIntervalTf] = useState('5m')
  const [sourcePref, setSourcePref] = useState<'auto' | 'synthetic'>('auto')
  const [agentMode, setAgentMode] = useState<'mock' | 'llm'>('mock')
  const [enableCommittee, setEnableCommittee] = useState(true)
  const [feeBps, setFeeBps] = useState(10)
  const [slippageBps, setSlippageBps] = useState(5)

  const [replay, setReplay] = useState<ReplayData | null>(null)
  const [liveCandles, setLiveCandles] = useState<Candle[]>([])
  const [liveStatus, setLiveStatus] = useState('disconnected')
  const [loading, setLoading] = useState(false)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)

  const [cursor, setCursor] = useState(120)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState<1 | 2 | 5 | 10 | 25 | 50>(5)
  const [showHtfZones, setShowHtfZones] = useState(true)
  const [mtfContext, setMtfContext] = useState<MTFContext | null>(null)
  const [regimeTag, setRegimeTag] = useState<RegimeTag | null>(null)
  const [tab, setTab] = useState<SideTab>('swarm')
  const [memAgent, setMemAgent] = useState('smc_alpha')
  const [copiedKey, setCopiedKey] = useState<string | null>(null)
  const [swarm, setSwarm] = useState<SwarmState | null>(null)
  const [consensus, setConsensus] = useState<SwarmConsensus | null>(null)
  const [swarmBusy, setSwarmBusy] = useState(false)
  const [overlayFilter, setOverlayFilter] = useState<OverlayFilter>('top3')
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [apiToken, setApiToken] = useState('')
  const [sandboxPlots, setSandboxPlots] = useState<SandboxPlot[]>([])
  const [alertToasts, setAlertToasts] = useState<AlertEvent[]>([])

  // v4: Orderflow layers, Multi-Chart layout, Connection Health & Native Notifications
  const [layoutMode, setLayoutMode] = useState<LayoutMode>('1x1')
  const [diagnosticsOpen, setDiagnosticsOpen] = useState(false)
  const [onboardingOpen, setOnboardingOpen] = useState(() => localStorage.getItem('chart_lab_v8_onboarded') !== '1')
  const [syncCrosshair, setSyncCrosshair] = useState(true)
  const [syncedTime, setSyncedTime] = useState<number | null>(null)
  const [orderflowLayers, setOrderflowLayers] = useState<OrderflowLayers>({
    volumeProfile: true,
    cvdPane: true,
    footprintWalls: true,
  })
  const [streamLatencyMs, setStreamLatencyMs] = useState<number | null>(null)
  const [notificationsOn, setNotificationsOn] = useState(false)
  const notificationsOnRef = useRef(notificationsOn)
  notificationsOnRef.current = notificationsOn
  const lastNotifKeyRef = useRef<string>('')

  const fireDesktopNotification = useCallback(
    (title: string, body: string, dedupKey: string) => {
      if (!notificationsOnRef.current || lastNotifKeyRef.current === dedupKey) return
      lastNotifKeyRef.current = dedupKey
      if (typeof window !== 'undefined' && 'Notification' in window && Notification.permission === 'granted') {
        try {
          new Notification(title, { body })
        } catch {
          // ignore notification errors in headless/sandboxed environments
        }
      }
    },
    []
  )

  const toggleNotifications = async () => {
    if (notificationsOn) {
      setNotificationsOn(false)
      return
    }
    if (typeof window !== 'undefined' && 'Notification' in window) {
      if (Notification.permission === 'default') {
        await Notification.requestPermission().catch(() => {})
      }
    }
    setNotificationsOn(true)
  }

  const [selected, setSelected] = useState<Record<string, boolean>>({})
  const [externalState, setExternalState] = useState<ExternalAgentState>({ agents: [], drawings: [], trades: [] })
  const wsRef = useRef<WebSocket | null>(null)
  const seenAlertsRef = useRef<Set<string>>(new Set())

  // v5: Global Risk & Kill-Switch, Trade Autopsy, and Native MCP status
  const [riskStatus, setRiskStatus] = useState<GlobalRiskStatus | null>(null)
  const [maxDdInput, setMaxDdInput] = useState(5)
  const [maxPosInput, setMaxPosInput] = useState(3)
  const [maxRiskInput, setMaxRiskInput] = useState(2)
  const [riskBusy, setRiskBusy] = useState(false)
  const [autopsy, setAutopsy] = useState<AutopsySnapshot | null>(null)
  const [mcpStatus, setMcpStatus] = useState<MCPStatus | null>(null)

  const refreshRiskStatus = useCallback(() => {
    const headers: Record<string, string> = {}
    if (apiToken) headers.Authorization = `Bearer ${apiToken}`
    fetch(`${API}/api/risk/status`, { headers })
      .then(r => (r.ok ? r.json() : null))
      .then((st: GlobalRiskStatus | null) => {
        if (!st) return
        setRiskStatus(st)
        setMaxDdInput(st.limits.max_daily_drawdown_pct)
        setMaxPosInput(st.limits.max_concurrent_positions)
        setMaxRiskInput(st.limits.max_trade_risk_pct)
      })
      .catch(() => {})
  }, [apiToken])

  const saveRiskLimits = async () => {
    setRiskBusy(true)
    try {
      const headers: Record<string, string> = { 'Content-Type': 'application/json' }
      if (apiToken) headers.Authorization = `Bearer ${apiToken}`
      const res = await fetch(`${API}/api/risk/limits`, {
        method: 'POST',
        headers,
        body: JSON.stringify({
          max_daily_drawdown_pct: maxDdInput,
          max_concurrent_positions: maxPosInput,
          max_trade_risk_pct: maxRiskInput,
        }),
      })
      const out = await res.json()
      if (!res.ok) {
        setErrorMsg(out.detail || `Failed to update risk limits (${res.status})`)
        return
      }
      setRiskStatus(out)
    } finally {
      setRiskBusy(false)
    }
  }

  const triggerKillSwitch = async () => {
    setRiskBusy(true)
    try {
      const headers: Record<string, string> = { 'Content-Type': 'application/json' }
      if (apiToken) headers.Authorization = `Bearer ${apiToken}`
      const res = await fetch(`${API}/api/risk/kill-switch`, {
        method: 'POST',
        headers,
        body: JSON.stringify({ fee_bps: feeBps, slippage_bps: slippageBps }),
      })
      const out = await res.json()
      if (!res.ok) {
        setErrorMsg(out.detail || `Kill-switch failed (${res.status})`)
        return
      }
      if (out.status) setRiskStatus(out.status)
      if (out.swarm) setSwarm(out.swarm)
      setPlaying(false)
    } finally {
      setRiskBusy(false)
    }
  }

  const resumeAfterKillSwitch = async () => {
    setRiskBusy(true)
    try {
      const headers: Record<string, string> = {}
      if (apiToken) headers.Authorization = `Bearer ${apiToken}`
      const res = await fetch(`${API}/api/risk/resume`, { method: 'POST', headers })
      const out = await res.json()
      if (!res.ok) {
        setErrorMsg(out.detail || `Resume failed (${res.status})`)
        return
      }
      if (out.status) setRiskStatus(out.status)
      if (out.swarm) setSwarm(out.swarm)
    } finally {
      setRiskBusy(false)
    }
  }

  const inspectTrade = useCallback(
    async (agentName: string, trade: Trade | TournamentTrade, tournamentRunId?: string) => {
      const openIdx = Math.max(0, trade.opened_index ?? 0)
      const closeIdx = trade.closed_index ?? openIdx
      if (!tournamentRunId) {
        setPlaying(false)
        setCursor(Math.min(Math.max(closeIdx, openIdx), Math.max(0, (replay?.candles.length || 1) - 1)))
      }
      try {
        const headers: Record<string, string> = { 'Content-Type': 'application/json' }
        if (apiToken) headers.Authorization = `Bearer ${apiToken}`
        const res = await fetch(`${API}/api/autopsy/snapshot`, {
          method: 'POST',
          headers,
          body: JSON.stringify({
            agent: agentName,
            opened_index: openIdx,
            closed_index: closeIdx,
            trade,
            tournament_run_id: tournamentRunId || undefined,
            drawings: tournamentRunId ? [] : (replay?.agents[agentName]?.drawings || []),
            committee_decisions: tournamentRunId ? [] : (replay?.committee_decisions || []),
          }),
        })
        if (res.ok) {
          const snap: AutopsySnapshot = await res.json()
          setAutopsy(snap)
        }
      } catch {
        // ignore transient errors
      }
    },
    [replay, apiToken]
  )

  const syncSelectedForAgents = useCallback((agents: Record<string, unknown>) => {
    const names = Object.keys(agents)
    setSelected(prev => {
      const next: Record<string, boolean> = {}
      for (const n of names) next[n] = prev[n] !== undefined ? prev[n] : true
      return next
    })
    if (names.length > 0) {
      setMemAgent(prev => (agents[prev] ? prev : names[0]))
    }
  }, [])

  // Load persisted settings on mount
  useEffect(() => {
    fetch(`${API}/api/settings`)
      .then(r => (r.ok ? r.json() : null))
      .then((cfg: AppSettings | null) => {
        if (!cfg) return
        if (typeof cfg.default_fee_bps === 'number') setFeeBps(cfg.default_fee_bps)
        if (typeof cfg.default_slippage_bps === 'number') setSlippageBps(cfg.default_slippage_bps)
      })
      .catch(() => {})
    fetch(`${API}/api/swarm/state`)
      .then(r => (r.ok ? r.json() : null))
      .then((st: SwarmState | null) => {
        if (st) {
          setSwarm(st)
          setConsensus(st.consensus)
        }
      })
      .catch(() => {})
    refreshRiskStatus()
  }, [refreshRiskStatus])

  // Poll MCP status when API tab is active
  useEffect(() => {
    if (tab !== 'api') return
    const loadMcp = () => {
      const headers: Record<string, string> = {}
      if (apiToken) headers.Authorization = `Bearer ${apiToken}`
      fetch(`${API}/mcp/status`, { headers })
        .then(r => (r.ok ? r.json() : null))
        .then((st: MCPStatus | null) => {
          if (st) setMcpStatus(st)
        })
        .catch(() => {})
    }
    loadMcp()
    const timer = window.setInterval(loadMcp, 4000)
    return () => window.clearInterval(timer)
  }, [tab, apiToken])

  const loadReplay = useCallback(async () => {
    setLoading(true)
    setErrorMsg(null)
    setPlaying(false)
    try {
      const qs = new URLSearchParams({
        symbol,
        interval,
        limit: '240',
        source: sourcePref,
        fee_bps: String(feeBps),
        slippage_bps: String(slippageBps),
        committee: String(enableCommittee),
      })
      const r = await fetch(`${API}/api/swarm/replay?${qs.toString()}`)
      const data: ReplayData = await r.json()
      if (!r.ok) {
        setErrorMsg((data as unknown as { detail?: string }).detail || `Request failed (${r.status})`)
        return
      }
      setReplay(data)
      if (data.swarm) setSwarm(data.swarm)
      if (data.consensus) setConsensus(data.consensus)
      syncSelectedForAgents(data.agents || {})
      setCursor(Math.max(0, (data.candles?.length || 1) - 1))
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : 'Failed to load swarm replay')
    } finally {
      setLoading(false)
    }
  }, [symbol, interval, sourcePref, feeBps, slippageBps, enableCommittee, syncSelectedForAgents])

  const mutateSwarm = useCallback(
    async (path: string, method: 'POST' | 'DELETE', body?: Record<string, unknown>) => {
      setSwarmBusy(true)
      try {
        const headers: Record<string, string> = {}
        if (body) headers['Content-Type'] = 'application/json'
        if (apiToken) headers.Authorization = `Bearer ${apiToken}`
        const res = await fetch(`${API}${path}`, {
          method,
          headers: Object.keys(headers).length ? headers : undefined,
          body: body ? JSON.stringify(body) : undefined,
        })
        const out = await res.json()
        if (!res.ok) {
          setErrorMsg(out.detail || `Swarm request failed (${res.status})`)
          return
        }
        const st: SwarmState | undefined = out.swarm || (out.agents ? out : undefined)
        if (st) {
          setSwarm(st)
          setConsensus(st.consensus)
        }
        if (runMode === 'replay') {
          await loadReplay()
        }
      } finally {
        setSwarmBusy(false)
      }
    },
    [runMode, loadReplay, apiToken]
  )

  // Load replay whenever replay parameters change in replay mode
  useEffect(() => {
    if (runMode === 'replay') {
      wsRef.current?.close()
      wsRef.current = null
      setLiveStatus('disconnected')
      loadReplay()
    }
  }, [runMode, loadReplay])

  // Live WebSocket stream mode
  useEffect(() => {
    if (runMode !== 'live') return
    setPlaying(false)
    setErrorMsg(null)
    setLiveStatus('connecting…')
    const deliverAlerts = (fired: AlertEvent[]) => {
      const fresh = fired.filter(ev => ev.id && !seenAlertsRef.current.has(ev.id))
      if (!fresh.length) return
      for (const ev of fresh) seenAlertsRef.current.add(ev.id)
      setAlertToasts(prev => [...fresh, ...prev].slice(0, 4))
      for (const ev of fresh) {
        fireDesktopNotification(ev.title, ev.message, ev.id)
      }
    }
    const syncAuthedAlerts = (barTime: number) => {
      if (!apiToken) return
      fetch(`${API}/api/alerts`, { headers: { Authorization: `Bearer ${apiToken}` } })
        .then(r => (r.ok ? r.json() : null))
        .then((d: { events?: AlertEvent[] } | null) => {
          const sym = symbol.toUpperCase()
          const recent = (d?.events || []).filter(
            ev => ev.bar_time === barTime && (ev.symbol || '').toUpperCase() === sym
          )
          if (recent.length) deliverAlerts(recent)
        })
        .catch(() => {})
    }
    const url = `${wsBaseUrl()}/ws/live?symbol=${symbol}&interval=${interval}&fee_bps=${feeBps}&slippage_bps=${slippageBps}&committee=${enableCommittee}&swarm=true`
    const ws = new WebSocket(url)
    wsRef.current = ws
    ws.onmessage = evt => {
      const msg = JSON.parse(evt.data)
      if (typeof msg.latency_ms === 'number') {
        setStreamLatencyMs(msg.latency_ms)
      } else if (typeof msg.server_ts_ms === 'number') {
        setStreamLatencyMs(Math.max(0, Date.now() - msg.server_ts_ms))
      }
      if (msg.event === 'connected') {
        setLiveStatus(`live (${msg.source})`)
        const bars: Candle[] = msg.candles || []
        setLiveCandles(bars)
        setCursor(Math.max(0, bars.length - 1))
        if (msg.snapshot) {
          if (Array.isArray(msg.snapshot.triggered_alerts) && msg.snapshot.triggered_alerts.length > 0) {
            deliverAlerts(msg.snapshot.triggered_alerts)
          } else if (bars.length > 0) {
            syncAuthedAlerts(bars[bars.length - 1].open_time)
          }
          if (msg.snapshot.swarm) setSwarm(msg.snapshot.swarm)
          if (msg.snapshot.consensus) setConsensus(msg.snapshot.consensus)
          syncSelectedForAgents(msg.snapshot.agents || {})
          setReplay({
            candles: bars,
            agents: msg.snapshot.agents,
            patterns_feed: msg.snapshot.patterns_feed || [],
            tool_calls: msg.snapshot.tool_calls || [],
            reflections: [],
            committee_decisions: msg.snapshot.committee_decisions || [],
            guard_events: msg.snapshot.guard_events || [],
            dataset_events: [],
            orderflow: msg.snapshot.orderflow,
            swarm: msg.snapshot.swarm,
            consensus: msg.snapshot.consensus,
            source: msg.source,
            symbol,
            interval,
          })
        }
      } else if (msg.event === 'orderflow_tick' && msg.orderflow) {
        setReplay(r => (r ? { ...r, orderflow: msg.orderflow } : r))
      } else if (msg.event === 'candle_tick' && msg.candle) {
        setLiveStatus(`tick (${msg.source})`)
        setLiveCandles(prev => {
          const idx = prev.findIndex(c => c.open_time === msg.candle.open_time)
          const next = idx >= 0 ? prev.map((c, i) => (i === idx ? msg.candle : c)) : [...prev, msg.candle].sort((a, b) => a.open_time - b.open_time)
          setCursor(next.length - 1)
          return next
        })
      } else if (msg.event === 'closed_candle' && msg.candle) {
        setLiveStatus(`closed (${msg.source})`)
        setLiveCandles(prev => {
          const idx = prev.findIndex(c => c.open_time === msg.candle.open_time)
          const next = idx >= 0 ? prev.map((c, i) => (i === idx ? msg.candle : c)) : [...prev, msg.candle].sort((a, b) => a.open_time - b.open_time)
          setCursor(next.length - 1)
          if (msg.snapshot) {
            if (Array.isArray(msg.snapshot.triggered_alerts) && msg.snapshot.triggered_alerts.length > 0) {
              deliverAlerts(msg.snapshot.triggered_alerts)
            } else {
              syncAuthedAlerts(msg.candle.open_time)
            }
            if (msg.snapshot.swarm) setSwarm(msg.snapshot.swarm)
            if (msg.snapshot.consensus) {
              setConsensus(msg.snapshot.consensus)
              const cons = msg.snapshot.consensus as SwarmConsensus
              if (cons.direction !== 'neutral' && cons.conviction_pct >= 70) {
                fireDesktopNotification(
                  `Swarm Consensus: ${cons.direction.toUpperCase()} (${cons.conviction_pct.toFixed(0)}%)`,
                  `${symbol} ${interval} · ${cons.participating}/${cons.total_active} agents voting`,
                  `cons-${msg.candle.open_time}-${cons.direction}`
                )
              }
            }
            const pausedGuards = (msg.snapshot.guard_events || []).filter((g: { state?: string }) => g.state === 'paused')
            if (pausedGuards.length > 0) {
              const g = pausedGuards[pausedGuards.length - 1]
              fireDesktopNotification(
                `Self-Healing Guard Paused ${g.agent}`,
                g.reason || 'Drawdown / losing-streak brake triggered',
                `guard-${g.agent}-${g.bar_index}`
              )
            }
            setReplay(r => ({
              candles: next,
              agents: msg.snapshot.agents,
              patterns_feed: msg.snapshot.patterns_feed || r?.patterns_feed || [],
              tool_calls: msg.snapshot.tool_calls || r?.tool_calls || [],
              reflections: r?.reflections || [],
              committee_decisions: msg.snapshot.committee_decisions || r?.committee_decisions || [],
              guard_events: msg.snapshot.guard_events || r?.guard_events || [],
              dataset_events: r?.dataset_events || [],
              orderflow: msg.snapshot.orderflow || r?.orderflow,
              swarm: msg.snapshot.swarm || r?.swarm,
              consensus: msg.snapshot.consensus || r?.consensus,
              source: msg.source,
              symbol,
              interval,
            }))
          }
          return next
        })
      }
    }
    ws.onerror = () => setLiveStatus('ws error')
    ws.onclose = () => setLiveStatus('closed')
    return () => {
      ws.close()
      wsRef.current = null
    }
  }, [runMode, symbol, interval, feeBps, slippageBps, enableCommittee, apiToken])

  // Playback timer (v7 speeds: 1x, 2x, 5x, 10x, 25x, 50x)
  useEffect(() => {
    if (!playing || runMode !== 'replay' || !replay) return
    const ms = Math.max(20, Math.round(1000 / speed))
    const id = window.setInterval(() => {
      setCursor(c => {
        if (c >= replay.candles.length - 1) {
          setPlaying(false)
          return c
        }
        return c + 1
      })
    }, ms)
    return () => window.clearInterval(id)
  }, [playing, speed, runMode, replay])

  // v7: Fetch causal MTF context & live session/volatility regime badge
  useEffect(() => {
    const controller = new AbortController()
    const t = window.setTimeout(() => {
      const q = new URLSearchParams({ symbol, interval, bar_index: String(cursor) })
      fetch(`${API}/api/mtf/context?${q.toString()}`, { signal: controller.signal })
        .then(r => (r.ok ? r.json() : null))
        .then((d: MTFContext | null) => {
          if (d) setMtfContext(d)
        })
        .catch(() => {})
      fetch(`${API}/api/regimes/current?${q.toString()}`, { signal: controller.signal })
        .then(r => (r.ok ? r.json() : null))
        .then((d: RegimeTag | null) => {
          if (d) setRegimeTag(d)
        })
        .catch(() => {})
    }, 180)
    return () => {
      window.clearTimeout(t)
      controller.abort()
    }
  }, [symbol, interval, cursor])

  // Poll external headless agent state
  useEffect(() => {
    let active = true
    const poll = async () => {
      try {
        const r = await fetch(`${API}/api/agents/state`)
        if (r.ok && active) setExternalState(await r.json())
      } catch {
        // ignore transient poll failures
      }
    }
    poll()
    const id = window.setInterval(poll, 4000)
    return () => {
      active = false
      window.clearInterval(id)
    }
  }, [])

  const activeCandles = runMode === 'live' ? liveCandles : replay?.candles || []
  const maxCursor = Math.max(0, activeCandles.length - 1)
  const stepBar = () => setCursor(c => Math.min(c + 1, maxCursor))

  // v8 Pro Keyboard Shortcuts: Space (play/pause), ArrowRight (step +1), 1/2/4 (grid layout),
  // Cmd/Ctrl+K (quick symbol search focus), Cmd/Ctrl+Shift+F (Flatten All with confirmation).
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      const isEditable =
        !!target &&
        (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT' || target.isContentEditable)

      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        const symInput = document.querySelector<HTMLInputElement>('input[placeholder*="symbol" i], input[aria-label*="symbol" i]')
        if (symInput) {
          symInput.focus()
          symInput.select()
        }
        return
      }
      if ((e.metaKey || e.ctrlKey) && e.shiftKey && e.key.toLowerCase() === 'f') {
        e.preventDefault()
        if (window.confirm('Flatten All paper positions & trigger Emergency Pause?')) {
          triggerKillSwitch()
        }
        return
      }
      if (isEditable || e.metaKey || e.ctrlKey || e.altKey) return

      if (e.code === 'Space' && runMode === 'replay') {
        e.preventDefault()
        setPlaying(p => !p)
      } else if (e.key === 'ArrowRight' && runMode === 'replay') {
        e.preventDefault()
        setCursor(c => Math.min(c + 1, maxCursor))
      } else if (e.key === '1') {
        setLayoutMode('1x1')
      } else if (e.key === '2') {
        setLayoutMode('1x2')
      } else if (e.key === '4') {
        setLayoutMode('2x2')
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [runMode, maxCursor])
  const resetReplay = () => {
    setPlaying(false)
    setCursor(Math.min(35, maxCursor))
  }

  const exportDataset = async (fmt: 'sft' | 'dpo') => {
    if (!replay) return
    const r = await fetch(`${API}/api/dataset/format`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ events: replay.dataset_events || [], format: fmt }),
    })
    if (!r.ok) return
    const text = await r.text()
    const blob = new Blob([text], { type: 'application/x-ndjson' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `chart_agent_lab_${symbol}_${interval}.${fmt}.jsonl`
    a.click()
    URL.revokeObjectURL(url)
  }

  const copyText = (key: string, text: string) => {
    navigator.clipboard?.writeText(text)
    setCopiedKey(key)
    window.setTimeout(() => setCopiedKey(null), 1500)
  }

  const baseOrigin = API || window.location.origin
  const curlSnippet = `curl -X POST ${baseOrigin}/api/agents/register \\\n  -H 'content-type: application/json' \\\n  -d '{"name":"my-bot","persona":"structure"}'\n\ncurl ${baseOrigin}/api/agents/patterns`
  const pythonSnippet = `import requests\nbase = "${baseOrigin}"\nreg = requests.post(f"{base}/api/agents/register", json={"name": "alpha-py"}).json()\naid = reg["agent_id"]\npats = requests.get(f"{base}/api/agents/patterns").json()\nrequests.post(f"{base}/api/agents/{aid}/cursor", json={"price": 65000, "action": "scan", "pattern": (pats["pattern_tags"] or [""])[0]})\nrequests.post(f"{base}/api/agents/{aid}/drawings", json={"kind": "level", "price": 65000, "label": "alpha support"})`

  const visibleAgentNames = replay ? Object.keys(replay.agents) : []
  const selectedMemData = replay?.agents[memAgent]

  // Chart overlay filter: Top 3 Performers | Show All | Selected Only
  const effectiveSelected = useMemo(() => {
    if (!replay) return selected
    const names = Object.keys(replay.agents)
    if (overlayFilter === 'all') {
      const allMap: Record<string, boolean> = {}
      for (const n of names) allMap[n] = selected[n] !== false
      return allMap
    }
    if (overlayFilter === 'selected') {
      const only: Record<string, boolean> = {}
      for (const n of names) only[n] = n === memAgent
      return only
    }
    // 'top3'
    const ranked = names
      .filter(n => n !== 'buy_and_hold')
      .sort((a, b) => (replay.agents[b]?.metrics.net_return ?? -999) - (replay.agents[a]?.metrics.net_return ?? -999))
      .slice(0, 3)
    const topSet = new Set(ranked)
    const out: Record<string, boolean> = {}
    for (const n of names) out[n] = topSet.has(n) && selected[n] !== false
    return out
  }, [replay, overlayFilter, selected, memAgent])

  const activeConsensus = consensus || replay?.consensus || swarm?.consensus || null

  return (
    <main>
      <header className="topbar">
        <div>
          <span className="eyebrow">CHART AGENT LAB v7 · MTF · BAR REPLAY · PRO BROKER · REGIMES · PAPER ONLY</span>
          <h1>Multi-agent orderflow &amp; swarm arena</h1>
        </div>
        <div className="top-actions">
          <div className="health-pill" title="Stream connection health and latency">
            <span
              className={`health-dot ${
                runMode === 'live'
                  ? liveStatus.includes('error') || liveStatus === 'closed'
                    ? 'bad'
                    : liveStatus.includes('fallback')
                      ? 'warn'
                      : 'ok'
                  : 'ok'
              }`}
            />
            <span>
              {runMode === 'live'
                ? `${liveStatus}${streamLatencyMs !== null ? ` · ${streamLatencyMs.toFixed(0)}ms` : ''}`
                : `Replay · ${replay?.orderflow?.source || 'Estimated OHLCV Delta'}`}
            </span>
          </div>
          <div className="segmented small" aria-label="Chart Layout">
            {(['1x1', '1x2', '2x2'] as LayoutMode[]).map(m => (
              <button key={m} className={layoutMode === m ? 'active' : ''} onClick={() => setLayoutMode(m)}>
                {m}
              </button>
            ))}
          </div>
          <button className={notificationsOn ? 'active-toggle' : ''} onClick={toggleNotifications}>
            {notificationsOn ? 'Alerts On' : 'Alerts Off'}
          </button>
          <div className="segmented">
            <button className={runMode === 'replay' ? 'active' : ''} onClick={() => setRunMode('replay')}>
              Replay
            </button>
            <button className={runMode === 'live' ? 'active' : ''} onClick={() => setRunMode('live')}>
              Live WS
            </button>
          </div>
          <button onClick={() => setDiagnosticsOpen(true)} title="System Diagnostics (v8.0)">
            Diagnostics
          </button>
          <button onClick={() => setSettingsOpen(true)}>
            Settings
          </button>
          <button onClick={() => exportDataset('sft')} disabled={!replay}>
            Export SFT JSONL
          </button>
          <button onClick={() => exportDataset('dpo')} disabled={!replay}>
            Export DPO JSONL
          </button>
        </div>
      </header>

      <SettingsModal
        open={settingsOpen}
        apiToken={apiToken}
        onTokenChange={setApiToken}
        onClose={() => setSettingsOpen(false)}
        onSaved={cfg => {
          setFeeBps(cfg.default_fee_bps)
          setSlippageBps(cfg.default_slippage_bps)
        }}
      />

      <DiagnosticsDrawer open={diagnosticsOpen} onClose={() => setDiagnosticsOpen(false)} />
      <OnboardingModal
        open={onboardingOpen}
        onDismiss={() => {
          localStorage.setItem('chart_lab_v8_onboarded', '1')
          setOnboardingOpen(false)
        }}
        onOpenSettings={() => setSettingsOpen(true)}
      />

      {errorMsg && <div className="error-banner">{errorMsg}</div>}

      {/* v5 Global Portfolio Risk & Emergency Kill-Switch Bar */}
      <section className={`risk-bar ${riskStatus?.emergency_paused ? 'paused' : ''}`} data-testid="risk-kill-switch-bar">
        <div className="risk-stats">
          <span className={`risk-pill ${riskStatus?.emergency_paused ? 'bad' : 'ok'}`}>
            {riskStatus?.emergency_paused ? 'EMERGENCY PAUSED' : 'RISK GUARD ACTIVE'}
          </span>
          <span>
            Open Pos: <b>{riskStatus?.open_count ?? 0}/{riskStatus?.limits.max_concurrent_positions ?? maxPosInput}</b>
          </span>
          <span>
            Daily DD: <b>{(riskStatus?.daily_drawdown_pct ?? 0).toFixed(2)}%</b> / {riskStatus?.limits.max_daily_drawdown_pct ?? maxDdInput}%
          </span>
        </div>
        <div className="risk-controls">
          <label className="num-input">
            <span>Max DD</span>
            <input type="number" min={0.5} max={50} step={0.5} value={maxDdInput} onChange={e => setMaxDdInput(Number(e.target.value))} />
            <small>%</small>
          </label>
          <label className="num-input">
            <span>Max Pos</span>
            <input type="number" min={1} max={20} step={1} value={maxPosInput} onChange={e => setMaxPosInput(Number(e.target.value))} />
          </label>
          <label className="num-input">
            <span>Risk/Tr</span>
            <input type="number" min={0.1} max={25} step={0.2} value={maxRiskInput} onChange={e => setMaxRiskInput(Number(e.target.value))} />
            <small>%</small>
          </label>
          <button className="btn-xs" onClick={saveRiskLimits} disabled={riskBusy}>
            Save Limits
          </button>
          {riskStatus?.emergency_paused ? (
            <button className="btn-resume" onClick={resumeAfterKillSwitch} disabled={riskBusy}>
              Resume Swarm
            </button>
          ) : (
            <button className="btn-kill" onClick={triggerKillSwitch} disabled={riskBusy}>
              Flatten All &amp; Emergency Pause
            </button>
          )}
        </div>
      </section>

      {/* Swarm Consensus Banner */}
      {activeConsensus && (
        <section className={`consensus-banner ${activeConsensus.direction}`}>
          <div className="consensus-main">
            <span className={`consensus-badge ${activeConsensus.direction}`}>
              SWARM CONSENSUS: {activeConsensus.direction.toUpperCase()} ({activeConsensus.conviction_pct.toFixed(0)}%)
            </span>
            <span>
              <b>{activeConsensus.participating}/{activeConsensus.total_active}</b> agents voting ·{' '}
              Long <b>{activeConsensus.long_votes}</b> / Short <b>{activeConsensus.short_votes}</b> / Hold{' '}
              <b>{activeConsensus.hold_votes}</b>
            </span>
          </div>
          <div className="consensus-patterns">
            {activeConsensus.top_patterns.slice(0, 4).map(p => (
              <span key={p} className="tag-chip">{p}</span>
            ))}
            <span className="muted">Filter: {overlayFilter === 'top3' ? 'Top 3' : overlayFilter === 'all' ? 'All' : memAgent}</span>
          </div>
        </section>
      )}

      {/* Controls Toolbar */}
      <section className="toolbar">
        <SymbolSearchBar
          symbol={symbol}
          onSelectMarket={(profile: MarketProfile) => {
            setSymbol(profile.symbol)
            setFeeBps(profile.fee_bps)
            setSlippageBps(profile.slippage_bps)
            if (!profile.supports_live_ws && runMode === 'live') {
              setRunMode('replay')
            }
          }}
        />

        <select aria-label="Timeframe" value={interval} onChange={e => setIntervalTf(e.target.value)}>
          <option value="1m">1m</option>
          <option value="5m">5m</option>
          <option value="15m">15m</option>
        </select>

        <select aria-label="Data Source" value={sourcePref} onChange={e => setSourcePref(e.target.value as 'auto' | 'synthetic')}>
          <option value="auto">Real Exchange</option>
          <option value="synthetic">Synthetic Demo</option>
        </select>

        <div className="divider" />

        {runMode === 'replay' ? (
          <>
            <button onClick={() => setPlaying(p => !p)} disabled={!replay}>
              {playing ? 'Pause' : 'Play'}
            </button>
            <button onClick={stepBar} disabled={!replay || cursor >= maxCursor}>
              Step 1 Bar
            </button>
            <button onClick={resetReplay} disabled={!replay}>
              Reset
            </button>
            <div className="segmented small">
              {([1, 2, 5, 10, 25, 50] as const).map(s => (
                <button key={s} className={speed === s ? 'active' : ''} onClick={() => setSpeed(s)}>
                  {s}x
                </button>
              ))}
            </div>
          </>
        ) : (
          <span className="pill live">{liveStatus}</span>
        )}

        <div className="divider" />

        <div className="segmented small">
          <button className={agentMode === 'mock' ? 'active' : ''} onClick={() => setAgentMode('mock')}>
            Mock
          </button>
          <button className={agentMode === 'llm' ? 'active' : ''} onClick={() => setAgentMode('llm')}>
            LLM
          </button>
        </div>

        <label className="inline-check">
          <input type="checkbox" checked={enableCommittee} onChange={e => setEnableCommittee(e.target.checked)} />
          <span>Committee/Veto</span>
        </label>

        <label className="num-input">
          <span>Fee</span>
          <input type="number" min={0} max={100} step={1} value={feeBps} onChange={e => setFeeBps(Number(e.target.value))} />
          <small>bps</small>
        </label>

        <label className="num-input">
          <span>Slip</span>
          <input type="number" min={0} max={100} step={1} value={slippageBps} onChange={e => setSlippageBps(Number(e.target.value))} />
          <small>bps</small>
        </label>

        <label className="inline-check">
          <input
            type="checkbox"
            checked={orderflowLayers.volumeProfile}
            onChange={e => setOrderflowLayers(l => ({ ...l, volumeProfile: e.target.checked }))}
          />
          <span>Vol Profile</span>
        </label>

        <label className="inline-check">
          <input
            type="checkbox"
            checked={orderflowLayers.cvdPane}
            onChange={e => setOrderflowLayers(l => ({ ...l, cvdPane: e.target.checked }))}
          />
          <span>CVD</span>
        </label>

        <label className="inline-check">
          <input
            type="checkbox"
            checked={orderflowLayers.footprintWalls}
            onChange={e => setOrderflowLayers(l => ({ ...l, footprintWalls: e.target.checked }))}
          />
          <span>Walls/Imb</span>
        </label>
        <label className="inline-check" title="Toggle causal Higher-Timeframe Zones (closed HTF S/R, FVGs, Order Blocks)">
          <input type="checkbox" checked={showHtfZones} onChange={e => setShowHtfZones(e.target.checked)} />
          <span>HTF Zones</span>
        </label>

        {layoutMode !== '1x1' && (
          <label className="inline-check">
            <input type="checkbox" checked={syncCrosshair} onChange={e => setSyncCrosshair(e.target.checked)} />
            <span>Sync Crosshair</span>
          </label>
        )}

        <button onClick={loadReplay} disabled={loading || runMode !== 'replay'}>
          {loading ? 'Loading…' : 'Reload'}
        </button>
      </section>

      {/* Agent Layer Toggle Strip */}
      <section className="layer-strip">
        {visibleAgentNames.map(name => {
          const a = replay?.agents[name]
          const on = !!effectiveSelected[name]
          const color = a?.color || AGENT_COLORS[name] || '#68d5bc'
          return (
            <button
              key={name}
              className={`layer-pill ${on ? 'on' : 'off'}`}
              style={{ borderColor: on ? color : '#1d2c40' }}
              onClick={() => {
                setMemAgent(name)
                setSelected(s => ({ ...s, [name]: !s[name] }))
              }}
            >
              <span className="dot" style={{ background: color }} />
              <span>{name.replace(/_/g, ' ')}</span>
              <small>
                {a?.drawings.length || 0} marks · {a?.metrics.trade_count || 0} tr
              </small>
            </button>
          )
        })}
        <span className="status-right">
          Bar {Math.min(cursor + 1, activeCandles.length)} / {activeCandles.length} · source: <b>{replay?.source || 'loading'}</b>
        </span>
      </section>

      {/* Main Split: Interactive Chart(s) + 6-Tab Side Panel */}
      <section className="workspace">
        <div className="panel chart-panel">
          <div className="panel-title">
            <b>
              {symbol} · {interval} {layoutMode === '1x1' ? 'Shared Multiplayer Chart' : `Multi-Chart Workspace (${layoutMode})`}
            </b>
            <span style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
              {regimeTag && (
                <span className="pill" title={`ADX ${regimeTag.adx.toFixed(1)} · ATR ${regimeTag.atr_pct.toFixed(2)}%`}>
                  {regimeTag.session} · {regimeTag.regime}
                </span>
              )}
              {mtfContext && (
                <span className="pill" title="Causal Multi-Timeframe Alignment Score (-1 to +1)">
                  MTF {mtfContext.alignment_score >= 0 ? '+' : ''}
                  {mtfContext.alignment_score.toFixed(2)} ({mtfContext.confluence_label})
                </span>
              )}
              <span>
                {replay?.orderflow?.source || 'Estimated OHLCV Delta'} · Volume Profile · CVD · Live Cursors
              </span>
            </span>
          </div>
          {runMode === 'replay' && replay && activeCandles.length > 1 && (() => {
            const visEnd = Math.min(cursor, activeCandles.length - 1)
            const firstPx = activeCandles[0]?.close || 1
            const curPx = activeCandles[visEnd]?.close || firstPx
            const bhPct = ((curPx - firstPx) / firstPx) * 100
            const focusKey = replay.agents[memAgent] ? memAgent : Object.keys(replay.agents)[0] || 'agent'
            const focus = replay.agents[focusKey]
            const closedNow = (focus?.trades || []).filter(t => t.closed_index != null && t.closed_index <= visEnd)
            const netPnl = closedNow.reduce((acc, t) => acc + (t.pnl ?? 0), 0)
            const pnlPct = (netPnl / 10000) * 100
            const wins = closedNow.filter(t => (t.pnl ?? 0) > 0).length
            const wr = closedNow.length ? (wins / closedNow.length) * 100 : 0
            return (
              <div className="layer-strip" style={{ marginBottom: 6, padding: '4px 10px', fontSize: 12 }}>
                <span><b>Replay Summary ({focusKey})</b></span>
                <span>PnL: <b className={netPnl >= 0 ? 'pos' : 'neg'}>{netPnl >= 0 ? '+' : ''}${netPnl.toFixed(2)} ({pnlPct >= 0 ? '+' : ''}{pnlPct.toFixed(2)}%)</b></span>
                <span>Win Rate: <b>{wr.toFixed(0)}%</b> ({closedNow.length} tr)</span>
                <span>Buy &amp; Hold: <b className={bhPct >= 0 ? 'pos' : 'neg'}>{bhPct >= 0 ? '+' : ''}{bhPct.toFixed(2)}%</b></span>
                <span>Alpha: <b className={pnlPct - bhPct >= 0 ? 'pos' : 'neg'}>{pnlPct - bhPct >= 0 ? '+' : ''}{(pnlPct - bhPct).toFixed(2)}%</b></span>
              </div>
            )
          })()}
          <div className={`multi-grid layout-${layoutMode}`}>
            <div className="primary-chart-slot">
              <ChartCanvas
                key={`primary-${layoutMode}`}
                candles={activeCandles}
                replay={replay}
                cursor={cursor}
                selected={effectiveSelected}
                externalState={externalState}
                orderflow={replay?.orderflow}
                orderflowLayers={orderflowLayers}
                sandboxPlots={sandboxPlots}
                htfZones={mtfContext?.zones || []}
                showHtfZones={showHtfZones}
                height={layoutMode === '2x2' ? 245 : layoutMode === '1x2' ? 360 : 440}
                syncedTime={syncCrosshair ? syncedTime : null}
                onCrosshairTime={t => {
                  if (syncCrosshair) setSyncedTime(t)
                }}
                compact={layoutMode !== '1x1'}
              />
              {runMode === 'replay' && activeCandles.length > 1 && (
                <div className="scrubber">
                  <input
                    type="range"
                    min={0}
                    max={maxCursor}
                    value={cursor}
                    onChange={e => setCursor(Number(e.target.value))}
                  />
                </div>
              )}
            </div>
            {layoutMode !== '1x1' && (
              <MultiChartTile
                slotId="slot-2"
                initialSymbol={symbol === 'BTCUSDT' ? 'BTCUSDT' : 'BTCUSDT'}
                initialInterval={interval === '15m' ? '1m' : '15m'}
                initialPreset="smc_orderflow_5"
                feeBps={feeBps}
                slippageBps={slippageBps}
                orderflowLayers={orderflowLayers}
                syncedTime={syncCrosshair ? syncedTime : null}
                onCrosshairTime={t => {
                  if (syncCrosshair) setSyncedTime(t)
                }}
                compactHeight={layoutMode === '2x2' ? 245 : 360}
              />
            )}
            {layoutMode === '2x2' && (
              <>
                <MultiChartTile
                  slotId="slot-3"
                  initialSymbol="ETHUSDT"
                  initialInterval="5m"
                  initialPreset="scalping_6"
                  feeBps={feeBps}
                  slippageBps={slippageBps}
                  orderflowLayers={orderflowLayers}
                  syncedTime={syncCrosshair ? syncedTime : null}
                  onCrosshairTime={t => {
                    if (syncCrosshair) setSyncedTime(t)
                  }}
                  compactHeight={245}
                />
                <MultiChartTile
                  slotId="slot-4"
                  initialSymbol="SOLUSDT"
                  initialInterval="5m"
                  initialPreset="smc_orderflow_5"
                  feeBps={feeBps}
                  slippageBps={slippageBps}
                  orderflowLayers={orderflowLayers}
                  syncedTime={syncCrosshair ? syncedTime : null}
                  onCrosshairTime={t => {
                    if (syncCrosshair) setSyncedTime(t)
                  }}
                  compactHeight={245}
                />
              </>
            )}
          </div>
          {autopsy && (
            <TradeAutopsyCard
              snapshot={autopsy}
              onClose={() => setAutopsy(null)}
              onJumpToBar={barIdx => setCursor(Math.max(0, Math.min(barIdx, maxCursor)))}
            />
          )}
        </div>

        <aside className="panel side-panel">
          <div className="tabs">
            {(
              [
                ['swarm', `Swarm (${swarm?.agent_count ?? 0})`],
                ['positions', 'Positions'],
                ['autopilot', 'Autopilot'],
                ['feed', 'Feed'],
                ['leaderboard', 'Board'],
                ['memory', 'Learning'],
                ['tournament', 'Tournament'],
                ['sandbox', 'Sandbox'],
                ['edge', 'Edge'],
                ['alerts', 'Alerts'],
                ['api', 'API'],
              ] as [SideTab, string][]
            ).map(([key, label]) => (
              <button key={key} className={tab === key ? 'active' : ''} onClick={() => setTab(key)}>
                {label}
              </button>
            ))}
          </div>

          <div className="tab-body">
            {tab === 'sandbox' && (
              <StrategySandboxPanel
                symbol={symbol}
                interval={interval}
                feeBps={feeBps}
                slippageBps={slippageBps}
                apiToken={apiToken}
                onPlotsChange={setSandboxPlots}
              />
            )}
            {tab === 'edge' && (() => {
              const visEnd = Math.min(cursor, Math.max(0, activeCandles.length - 1))
              const visCandles = runMode === 'replay' ? activeCandles.slice(0, visEnd + 1) : activeCandles
              const visTrades = Object.values(replay?.agents || {})
                .flatMap(a => a.trades || [])
                .filter(t => runMode !== 'replay' || (t.closed_index != null && t.closed_index <= visEnd))
              const first = Object.values(replay?.agents || {})[0]
              const rawEq = first?.equity_curve || []
              const slicedEq = runMode === 'replay' ? rawEq.slice(0, visEnd + 1) : rawEq
              const rawBh = replay?.agents?.buy_and_hold?.equity_curve || []
              const slicedBh = runMode === 'replay' ? rawBh.slice(0, visEnd + 1) : rawBh
              return (
                <EdgeAnalyticsPanel
                  trades={visTrades}
                  candles={visCandles}
                  equityCurve={slicedEq.map((eq: number, i: number) => ({
                    time: visCandles[Math.min(i, Math.max(0, visCandles.length - 1))]?.open_time || i,
                    equity: eq,
                  }))}
                  buyHoldCurve={
                    slicedBh.length
                      ? slicedBh.map((eq: number, i: number) => ({
                          time: visCandles[Math.min(i, Math.max(0, visCandles.length - 1))]?.open_time || i,
                          equity: eq,
                        }))
                      : undefined
                  }
                  apiToken={apiToken}
                />
              )
            })()}
            {tab === 'alerts' && (
              <AlertsPanel
                symbol={symbol}
                currentPrice={activeCandles.length > 0 ? activeCandles[activeCandles.length - 1].close : 0}
                apiToken={apiToken}
              />
            )}
            {tab === 'positions' && (
              <PositionsOrdersPanel
                symbol={symbol}
                currentPrice={activeCandles.length > 0 ? activeCandles[Math.min(cursor, activeCandles.length - 1)].close : 0}
                apiToken={apiToken}
              />
            )}
            {tab === 'autopilot' && <AutopilotPanel symbol={symbol} interval={interval} />}
            {tab === 'tournament' && (
              <TournamentPanel
                symbol={symbol}
                interval={interval}
                feeBps={feeBps}
                slippageBps={slippageBps}
                apiToken={apiToken}
                onInspectTrade={inspectTrade}
              />
            )}
            {/* TAB 0: SWARM ROSTER & CONTROLS */}
            {tab === 'swarm' && (
              <SwarmPanel
                swarm={swarm}
                overlayFilter={overlayFilter}
                selectedAgentName={memAgent}
                onOverlayFilterChange={setOverlayFilter}
                onSelectAgent={name => setMemAgent(name)}
                onLoadPreset={presetId => mutateSwarm('/api/swarm/preset', 'POST', { preset_id: presetId })}
                onLaunchCustom={(count, llmCount, modelOverride) =>
                  mutateSwarm('/api/swarm/custom', 'POST', {
                    count,
                    llm_count: llmCount,
                    model_override: modelOverride,
                  })
                }
                onToggleSwarmPause={paused => mutateSwarm('/api/swarm/pause', 'POST', { paused })}
                onAddAgent={(persona, engine, modelOverride) =>
                  mutateSwarm('/api/swarm/agents', 'POST', { persona, engine, model_override: modelOverride })
                }
                onCloneAgent={agentId => mutateSwarm(`/api/swarm/agents/${agentId}/clone`, 'POST')}
                onToggleAgentStatus={(agentId, nextStatus) =>
                  mutateSwarm(`/api/swarm/agents/${agentId}/status`, 'POST', { status: nextStatus })
                }
                onRemoveAgent={agentId => mutateSwarm(`/api/swarm/agents/${agentId}`, 'DELETE')}
                busy={swarmBusy || loading}
              />
            )}
            {/* TAB 1: FEED */}
            {tab === 'feed' && (
              <div className="feed-list">
                <h4>Committee Decisions &amp; Vetoes</h4>
                {(replay?.committee_decisions || [])
                  .filter(d => d.bar_index <= cursor)
                  .slice(-8)
                  .reverse()
                  .map((d, i) => (
                    <div key={`cd-${i}`} className={`feed-card ${d.verdict}`}>
                      <div className="feed-head">
                        <span className={`badge ${d.verdict}`}>{d.verdict.toUpperCase()}</span>
                        <small>bar #{d.bar_index + 1}</small>
                      </div>
                      <p>{d.reason}</p>
                    </div>
                  ))}

                <h4>Detected Patterns (Causal)</h4>
                {(replay?.patterns_feed || [])
                  .filter(p => p.bar_index <= cursor)
                  .slice(-8)
                  .reverse()
                  .map((p, i) => (
                    <div key={`pf-${i}`} className="feed-card">
                      <div className="feed-head">
                        <strong>Bar #{p.bar_index + 1}</strong>
                        <small>${p.price.toFixed(2)}</small>
                      </div>
                      <div className="tag-row">
                        {p.tags.map(t => (
                          <span key={t} className="tag">
                            {t.replace(/_/g, ' ')}
                          </span>
                        ))}
                      </div>
                    </div>
                  ))}

                <h4>Agent Reasoning &amp; Tool Calls</h4>
                {replay &&
                  Object.entries(replay.agents).map(([name, a]) => {
                    if (!selected[name]) return null
                    const latest = [...a.reasoning].reverse().find(r => (r.index ?? 0) <= cursor)
                    if (!latest) return null
                    return (
                      <div key={`r-${name}`} className="feed-card">
                        <div className="feed-head">
                          <strong style={{ color: AGENT_COLORS[name] }}>{name.replace(/_/g, ' ')}</strong>
                          <small>{latest.action || 'scan'}</small>
                        </div>
                        <p>{latest.message}</p>
                      </div>
                    )
                  })}

                {(replay?.tool_calls || [])
                  .filter(tc => tc.bar_index <= cursor)
                  .slice(-8)
                  .reverse()
                  .map((tc, i) => (
                    <div key={`tc-${i}`} className="tool-line">
                      <span style={{ color: AGENT_COLORS[tc.agent] }}>{tc.agent.slice(0, 5)}</span> · <code>{tc.tool}</code>
                      <small>#{tc.bar_index + 1}</small>
                    </div>
                  ))}

                <h4>Closed Trades (Click for Autopsy)</h4>
                {replay &&
                  Object.entries(replay.agents)
                    .flatMap(([name, a]) =>
                      a.trades
                        .filter(t => t.closed_index !== null && t.closed_index <= cursor)
                        .map(t => ({ name, t }))
                    )
                    .slice(-8)
                    .reverse()
                    .map(({ name, t }, idx) => (
                      <button
                        key={`ft-${idx}`}
                        type="button"
                        className="trade-click-row"
                        onClick={() => inspectTrade(name, t)}
                      >
                        <span>
                          <b>{name.replace(/_/g, ' ')}</b> · {t.side.toUpperCase()} #{t.opened_index + 1}→{(t.closed_index ?? t.opened_index) + 1}
                        </span>
                        <span className={(t.pnl ?? 0) >= 0 ? 'pos' : 'neg'}>
                          {(t.pnl ?? 0) >= 0 ? '+' : ''}${(t.pnl ?? 0).toFixed(2)}
                        </span>
                      </button>
                    ))}
              </div>
            )}

            {/* TAB 2: LEADERBOARD + EQUITY CURVE */}
            {tab === 'leaderboard' && replay && (
              <div className="lb-tab">
                <h4>Equity Curve ($10,000 paper start)</h4>
                <EquityChart agents={replay.agents} selected={selected} cursor={cursor} />

                <h4>Net After-Fee Leaderboard (1x vs 2x Cost Stress)</h4>
                <div className="table-scroll">
                  <table>
                    <thead>
                      <tr>
                        <th>Agent</th>
                        <th>Net</th>
                        <th>1x SR</th>
                        <th>2x SR</th>
                        <th>MDD</th>
                        <th>Win%</th>
                        <th>Fees</th>
                        <th>Tr</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(replay.agents).map(([name, a]) => (
                        <tr key={name}>
                          <td>
                            <span className="dot" style={{ background: AGENT_COLORS[name] }} /> {name.replace(/_/g, ' ')}
                          </td>
                          <td className={a.metrics.net_return >= 0 ? 'pos' : 'neg'}>
                            {(a.metrics.net_return * 100).toFixed(2)}%
                          </td>
                          <td>{a.metrics.net_sharpe.toFixed(2)}</td>
                          <td>{(a.stress_2x.net_sharpe ?? 0).toFixed(2)}</td>
                          <td>{(a.metrics.max_drawdown * 100).toFixed(1)}%</td>
                          <td>{(a.metrics.win_rate * 100).toFixed(0)}%</td>
                          <td>${a.metrics.fee_drag.toFixed(1)}</td>
                          <td>{a.metrics.trade_count}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <h4>Recent Closed Trades (Click for Trade Autopsy)</h4>
                <div className="oos-trades-list">
                  {Object.entries(replay.agents)
                    .flatMap(([name, a]) =>
                      a.trades
                        .filter(t => t.closed_index !== null && t.closed_index <= cursor)
                        .map(t => ({ name, t }))
                    )
                    .slice(-10)
                    .reverse()
                    .map(({ name, t }, idx) => (
                      <button
                        key={`lbt-${idx}`}
                        type="button"
                        className="trade-click-row"
                        onClick={() => inspectTrade(name, t)}
                      >
                        <span>
                          <b>{name.replace(/_/g, ' ')}</b> · {t.side.toUpperCase()} #{t.opened_index + 1}→{(t.closed_index ?? t.opened_index) + 1}
                        </span>
                        <span className={(t.pnl ?? 0) >= 0 ? 'pos' : 'neg'}>
                          {(t.pnl ?? 0) >= 0 ? '+' : ''}${(t.pnl ?? 0).toFixed(2)} ({((t.pnl_pct ?? 0) * 100).toFixed(2)}%)
                        </span>
                      </button>
                    ))}
                </div>
              </div>
            )}

            {/* TAB 3: LEARNING & MEMORY */}
            {tab === 'memory' && replay && (
              <div className="mem-tab">
                <div className="mem-header">
                  <select value={memAgent} onChange={e => setMemAgent(e.target.value)}>
                    {Object.keys(replay.agents)
                      .filter(k => k !== 'buy_and_hold')
                      .map(name => (
                        <option key={name} value={name}>
                          {name.replace(/_/g, ' ')}
                        </option>
                      ))}
                  </select>
                  {selectedMemData && (
                    <span className={`badge ${selectedMemData.guard.state}`}>
                      Guard: {selectedMemData.guard.state} ({(selectedMemData.guard.size_multiplier * 100).toFixed(0)}% size)
                    </span>
                  )}
                </div>

                {selectedMemData && (
                  <>
                    <div className="stat-grid">
                      <div className="stat-box">
                        <small>Early Expectancy</small>
                        <b>{(selectedMemData.learning.early_expectancy_pct * 100).toFixed(3)}%</b>
                      </div>
                      <div className="stat-box">
                        <small>Recent Expectancy</small>
                        <b>{(selectedMemData.learning.recent_expectancy_pct * 100).toFixed(3)}%</b>
                      </div>
                      <div className="stat-box">
                        <small>Learning Delta</small>
                        <b className={selectedMemData.learning.improvement_pct >= 0 ? 'pos' : 'neg'}>
                          {selectedMemData.learning.improvement_pct >= 0 ? '+' : ''}
                          {(selectedMemData.learning.improvement_pct * 100).toFixed(3)}%
                        </b>
                      </div>
                    </div>

                    <h4>Per-Pattern Win Rate &amp; Expectancy</h4>
                    <div className="table-scroll">
                      <table>
                        <thead>
                          <tr>
                            <th>Pattern</th>
                            <th>Tr</th>
                            <th>Win%</th>
                            <th>Avg R</th>
                            <th>Exp%</th>
                          </tr>
                        </thead>
                        <tbody>
                          {selectedMemData.learning.pattern_table.slice(0, 12).map(row => (
                            <tr key={row.pattern}>
                              <td>{row.pattern.replace(/_/g, ' ')}</td>
                              <td>{row.trades}</td>
                              <td>{(row.win_rate * 100).toFixed(0)}%</td>
                              <td>{row.avg_r.toFixed(2)}R</td>
                              <td className={row.expectancy_pct >= 0 ? 'pos' : 'neg'}>
                                {(row.expectancy_pct * 100).toFixed(2)}%
                              </td>
                            </tr>
                          ))}
                          {!selectedMemData.learning.pattern_table.length && (
                            <tr>
                              <td colSpan={5} className="muted">
                                No closed trades yet for this agent.
                              </td>
                            </tr>
                          )}
                        </tbody>
                      </table>
                    </div>

                    <h4>Episodic Trade Memory &amp; Lessons</h4>
                    {selectedMemData.memory.slice(0, 8).map((ep, i) => (
                      <div key={`ep-${i}`} className="feed-card">
                        <div className="feed-head">
                          <strong>{ep.setup.slice(0, 34)}</strong>
                          <small className={ep.pnl_pct >= 0 ? 'pos' : 'neg'}>
                            {(ep.pnl_pct * 100).toFixed(2)}% ({ep.r_multiple.toFixed(2)}R)
                          </small>
                        </div>
                        <p>{ep.lesson}</p>
                      </div>
                    ))}

                    {selectedMemData.guard.events.length > 0 && (
                      <>
                        <h4>Self-Healing Drift Guard Events</h4>
                        {selectedMemData.guard.events.map((ev, i) => (
                          <div key={`ge-${i}`} className="feed-card veto">
                            <div className="feed-head">
                              <span className="badge veto">{ev.state}</span>
                              <small>bar #{(ev.bar_index ?? 0) + 1}</small>
                            </div>
                            <p>{ev.reason}</p>
                          </div>
                        ))}
                      </>
                    )}
                  </>
                )}
              </div>
            )}

            {/* TAB 4: HEADLESS EXTERNAL AGENT API & NATIVE MCP SERVER */}
            {tab === 'api' && (() => {
              const origin = typeof window !== 'undefined' ? window.location.origin : 'http://127.0.0.1:8765'
              const sseUrl = `${origin}/mcp/sse`
              const cursorEntry: Record<string, unknown> = { url: sseUrl }
              if (apiToken) {
                cursorEntry.headers = { Authorization: `Bearer ${apiToken}` }
              }
              const cursorMcpConfig = JSON.stringify(
                { mcpServers: { 'chart-agent-lab': cursorEntry } },
                null,
                2
              )
              const stdioEnv: Record<string, string> = { CHART_LAB_URL: origin }
              if (apiToken) {
                stdioEnv.LAB_API_TOKEN = apiToken
              }
              const claudeStdioConfig = JSON.stringify(
                {
                  mcpServers: {
                    'chart-agent-lab': {
                      command: 'python',
                      args: ['-m', 'chart_agent_lab.backend.mcp_server'],
                      env: stdioEnv,
                    },
                  },
                },
                null,
                2
              )
              const codexEnvStr = apiToken
                ? `{ CHART_LAB_URL = "${origin}", LAB_API_TOKEN = "${apiToken}" }`
                : `{ CHART_LAB_URL = "${origin}" }`
              const codexMcpConfig = `[mcp_servers.chart_agent_lab]\ncommand = "python"\nargs = ["-m", "chart_agent_lab.backend.mcp_server"]\nenv = ${codexEnvStr}`
              return (
              <div className="api-tab" data-testid="mcp-api-tab">
                <h4>Native MCP Server ({mcpStatus?.tool_count ?? 20} Tools · SSE + Stdio)</h4>
                <div className="feed-card">
                  <div className="feed-head">
                    <strong>Status: {mcpStatus ? 'ONLINE' : 'READY'}</strong>
                    <small>{mcpStatus?.active_sessions.length ?? 0} live SSE client(s)</small>
                  </div>
                  <p>
                    SSE: <code>{sseUrl}</code> · Stdio: <code>python -m chart_agent_lab.backend.mcp_server</code>
                  </p>
                  {mcpStatus && mcpStatus.recent_calls.length > 0 && (
                    <div className="muted-tiny" style={{ marginTop: 6 }}>
                      Recent MCP tool calls:{' '}
                      {mcpStatus.recent_calls.slice(-5).map(c => c.tool).join(', ')}
                    </div>
                  )}
                </div>

                <div className="snippet-head">
                  <h4>Cursor MCP Config (SSE JSON)</h4>
                  <button onClick={() => copyText('cursor-mcp', cursorMcpConfig)}>
                    {copiedKey === 'cursor-mcp' ? 'Copied' : 'Copy'}
                  </button>
                </div>
                <pre className="code-box">{cursorMcpConfig}</pre>

                <div className="snippet-head">
                  <h4>Claude Desktop MCP Config (Stdio JSON)</h4>
                  <button onClick={() => copyText('claude-mcp', claudeStdioConfig)}>
                    {copiedKey === 'claude-mcp' ? 'Copied' : 'Copy'}
                  </button>
                </div>
                <pre className="code-box">{claudeStdioConfig}</pre>

                <div className="snippet-head">
                  <h4>Codex CLI MCP Config (TOML)</h4>
                  <button onClick={() => copyText('codex-mcp', codexMcpConfig)}>
                    {copiedKey === 'codex-mcp' ? 'Copied' : 'Copy'}
                  </button>
                </div>
                <pre className="code-box">{codexMcpConfig}</pre>

                <h4>Connected External &amp; MCP Agents ({externalState.agents.length})</h4>
                {externalState.agents.length === 0 ? (
                  <p className="muted">No external agents connected yet. Connect via MCP above or HTTP below to push live cursors, drawings, and paper trades onto this chart.</p>
                ) : (
                  externalState.agents.map(a => (
                    <div key={a.id} className="feed-card">
                      <div className="feed-head">
                        <strong>{a.name}</strong>
                        <small>{a.persona}</small>
                      </div>
                      <p>
                        ID: <code>{a.id}</code> · Cursor: {a.cursor ? `$${a.cursor.price} (${a.cursor.action || 'active'})` : 'none'}
                      </p>
                    </div>
                  ))
                )}

                <div className="snippet-head">
                  <h4>Quickstart: curl</h4>
                  <button onClick={() => copyText('curl', curlSnippet)}>{copiedKey === 'curl' ? 'Copied' : 'Copy'}</button>
                </div>
                <pre className="code-box">{curlSnippet}</pre>

                <div className="snippet-head">
                  <h4>Quickstart: Python</h4>
                  <button onClick={() => copyText('py', pythonSnippet)}>{copiedKey === 'py' ? 'Copied' : 'Copy'}</button>
                </div>
                <pre className="code-box">{pythonSnippet}</pre>
              </div>
              )
            })()}
          </div>
        </aside>
      </section>

      {alertToasts.length > 0 && (
        <div className="alert-toast-stack" data-testid="alert-toast-stack">
          {alertToasts.map(ev => (
            <div key={ev.id} className="alert-toast">
              <div>
                <b>{ev.title}</b>
                <div className="muted-tiny">{ev.message}</div>
              </div>
              <button
                type="button"
                onClick={() => setAlertToasts(prev => prev.filter(x => x.id !== ev.id))}
              >
                ✕
              </button>
            </div>
          ))}
        </div>
      )}

      <footer>
        Paper-only execution. Next-bar open fills. Stop-loss takes priority on tie. No exchange order endpoints exist in this lab.
      </footer>
    </main>
  )
}

createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
)
