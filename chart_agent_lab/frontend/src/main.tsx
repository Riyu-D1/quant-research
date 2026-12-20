import React, { useCallback, useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { ChartCanvas } from './ChartCanvas'
import { EquityChart } from './EquityChart'
import { AGENT_COLORS, Candle, ExternalAgentState, ReplayData } from './types'
import './styles.css'

const API = import.meta.env.VITE_API_URL ?? ''

function wsBaseUrl(): string {
  if (API) return API.replace(/^http/, 'ws')
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${proto}//${window.location.host}`
}

type SideTab = 'feed' | 'leaderboard' | 'memory' | 'api'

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
  const [speed, setSpeed] = useState<1 | 5 | 20>(5)
  const [tab, setTab] = useState<SideTab>('feed')
  const [memAgent, setMemAgent] = useState('structure_smc')
  const [copiedKey, setCopiedKey] = useState<string | null>(null)

  const [selected, setSelected] = useState<Record<string, boolean>>({
    structure_smc: true,
    orderflow_momentum: true,
    mean_reversion_vol: true,
    committee: true,
    buy_and_hold: true,
  })
  const [externalState, setExternalState] = useState<ExternalAgentState>({ agents: [], drawings: [], trades: [] })
  const wsRef = useRef<WebSocket | null>(null)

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
        mode: agentMode,
      })
      const r = await fetch(`${API}/api/replay/sample?${qs.toString()}`)
      const data = await r.json()
      if (!r.ok) {
        setErrorMsg(data.detail || `Request failed (${r.status})`)
        return
      }
      setReplay(data)
      setCursor(Math.max(0, (data.candles?.length || 1) - 1))
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : 'Failed to load replay')
    } finally {
      setLoading(false)
    }
  }, [symbol, interval, sourcePref, feeBps, slippageBps, enableCommittee, agentMode])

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
    const url = `${wsBaseUrl()}/ws/live?symbol=${symbol}&interval=${interval}&fee_bps=${feeBps}&slippage_bps=${slippageBps}&committee=${enableCommittee}`
    const ws = new WebSocket(url)
    wsRef.current = ws
    ws.onmessage = evt => {
      const msg = JSON.parse(evt.data)
      if (msg.event === 'connected') {
        setLiveStatus(`live (${msg.source})`)
        const bars: Candle[] = msg.candles || []
        setLiveCandles(bars)
        setCursor(Math.max(0, bars.length - 1))
        if (msg.snapshot) {
          setReplay({
            candles: bars,
            agents: msg.snapshot.agents,
            patterns_feed: msg.snapshot.patterns_feed || [],
            tool_calls: msg.snapshot.tool_calls || [],
            reflections: [],
            committee_decisions: msg.snapshot.committee_decisions || [],
            guard_events: msg.snapshot.guard_events || [],
            dataset_events: [],
            source: msg.source,
            symbol,
            interval,
          })
        }
      } else if (msg.event === 'candle_tick' && msg.candle) {
        setLiveStatus(`tick (${msg.source})`)
        setLiveCandles(prev => {
          if (!prev.length) return [msg.candle]
          const next = [...prev]
          if (next[next.length - 1].open_time === msg.candle.open_time) {
            next[next.length - 1] = msg.candle
          } else {
            next.push(msg.candle)
          }
          setCursor(next.length - 1)
          return next
        })
      } else if (msg.event === 'closed_candle' && msg.candle) {
        setLiveStatus(`closed (${msg.source})`)
        setLiveCandles(prev => {
          const next = [...prev]
          if (next.length && next[next.length - 1].open_time === msg.candle.open_time) {
            next[next.length - 1] = msg.candle
          } else {
            next.push(msg.candle)
          }
          setCursor(next.length - 1)
          if (msg.snapshot) {
            setReplay(r => ({
              candles: next,
              agents: msg.snapshot.agents,
              patterns_feed: msg.snapshot.patterns_feed || r?.patterns_feed || [],
              tool_calls: msg.snapshot.tool_calls || r?.tool_calls || [],
              reflections: r?.reflections || [],
              committee_decisions: msg.snapshot.committee_decisions || r?.committee_decisions || [],
              guard_events: msg.snapshot.guard_events || r?.guard_events || [],
              dataset_events: r?.dataset_events || [],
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
  }, [runMode, symbol, interval, feeBps, slippageBps, enableCommittee])

  // Playback timer
  useEffect(() => {
    if (!playing || runMode !== 'replay' || !replay) return
    const ms = speed === 20 ? 60 : speed === 5 ? 180 : 600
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

  return (
    <main>
      <header className="topbar">
        <div>
          <span className="eyebrow">CHART AGENT LAB v2 · PAPER ONLY · ZERO LOOKAHEAD</span>
          <h1>Multi-agent pattern &amp; learning arena</h1>
        </div>
        <div className="top-actions">
          <div className="segmented">
            <button className={runMode === 'replay' ? 'active' : ''} onClick={() => setRunMode('replay')}>
              Replay
            </button>
            <button className={runMode === 'live' ? 'active' : ''} onClick={() => setRunMode('live')}>
              Live WS
            </button>
          </div>
          <button onClick={() => exportDataset('sft')} disabled={!replay}>
            Export SFT JSONL
          </button>
          <button onClick={() => exportDataset('dpo')} disabled={!replay}>
            Export DPO JSONL
          </button>
        </div>
      </header>

      {errorMsg && <div className="error-banner">{errorMsg}</div>}

      {/* Controls Toolbar */}
      <section className="toolbar">
        <select aria-label="Symbol" value={symbol} onChange={e => setSymbol(e.target.value)}>
          <option value="BTCUSDT">BTCUSDT</option>
          <option value="ETHUSDT">ETHUSDT</option>
          <option value="SOLUSDT">SOLUSDT</option>
        </select>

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
              {([1, 5, 20] as const).map(s => (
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

        <button onClick={loadReplay} disabled={loading || runMode !== 'replay'}>
          {loading ? 'Loading…' : 'Reload'}
        </button>
      </section>

      {/* Agent Layer Toggle Strip */}
      <section className="layer-strip">
        {visibleAgentNames.map(name => {
          const a = replay?.agents[name]
          const on = !!selected[name]
          const color = AGENT_COLORS[name] || '#68d5bc'
          return (
            <button
              key={name}
              className={`layer-pill ${on ? 'on' : 'off'}`}
              style={{ borderColor: on ? color : '#1d2c40' }}
              onClick={() => setSelected(s => ({ ...s, [name]: !s[name] }))}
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

      {/* Main Split: Interactive Chart + 4-Tab Side Panel */}
      <section className="workspace">
        <div className="panel chart-panel">
          <div className="panel-title">
            <b>
              {symbol} · {interval} Shared Multiplayer Chart
            </b>
            <span>Levels · Zones (FVG/OB) · Trendlines · Fibs · RR Boxes · Pattern Notes · Live Cursors</span>
          </div>
          <ChartCanvas
            candles={activeCandles}
            replay={replay}
            cursor={cursor}
            selected={selected}
            externalState={externalState}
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

        <aside className="panel side-panel">
          <div className="tabs">
            {(
              [
                ['feed', 'Feed'],
                ['leaderboard', 'Leaderboard'],
                ['memory', 'Learning & Memory'],
                ['api', 'Headless API'],
              ] as [SideTab, string][]
            ).map(([key, label]) => (
              <button key={key} className={tab === key ? 'active' : ''} onClick={() => setTab(key)}>
                {label}
              </button>
            ))}
          </div>

          <div className="tab-body">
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
                    const latest = [...a.reasoning].reverse().find(r => (r.index ?? 0) <= cursor) || a.reasoning[a.reasoning.length - 1]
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

            {/* TAB 4: HEADLESS EXTERNAL AGENT API */}
            {tab === 'api' && (
              <div className="api-tab">
                <h4>Connected External Agents ({externalState.agents.length})</h4>
                {externalState.agents.length === 0 ? (
                  <p className="muted">No external agents connected yet. Register one via HTTP below to push live cursors, drawings, and paper trades onto this chart.</p>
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
            )}
          </div>
        </aside>
      </section>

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
