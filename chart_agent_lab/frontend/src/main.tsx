import React, { useEffect, useRef, useState } from 'react'
import { createChart, ColorType, IChartApi, ISeriesApi } from 'lightweight-charts'
import './styles.css'

type AgentResult = { metrics: Record<string, number>; stress_2x: Record<string, number>; drawings: { kind: string; values: Record<string, number | string>; agent: string }[]; reasoning: { message: string }[] }
type Replay = { candles: { open_time: number; open: number; high: number; low: number; close: number }[]; agents: Record<string, AgentResult>; source?: string; symbol?: string; interval?: string }

const API = import.meta.env.VITE_API_URL || 'http://localhost:8000'
const colors: Record<string, string> = { structure_smc: '#56ccf2', orderflow_momentum: '#bb6bd9', mean_reversion_vol: '#f2c94c', committee: '#ef6b73', buy_and_hold: '#43d19e' }

function App() {
  const chartRef = useRef<HTMLDivElement>(null)
  const [replay, setReplay] = useState<Replay | null>(null)
  const [selected, setSelected] = useState<Record<string, boolean>>({ structure_smc: true, orderflow_momentum: true, mean_reversion_vol: true, committee: true, buy_and_hold: true })
  const [running, setRunning] = useState(false)
  const [cursor, setCursor] = useState(0)
  const chart = useRef<IChartApi | null>(null)
  const series = useRef<ISeriesApi<'Candlestick'> | null>(null)

  const load = async () => { setRunning(true); const r = await fetch(`${API}/api/replay/sample?symbol=BTCUSDT&interval=5m&limit=240`); setReplay(await r.json()); setRunning(false) }
  useEffect(() => { load() }, [])
  useEffect(() => {
    if (!chartRef.current || !replay) return
    chart.current?.remove()
    const c = createChart(chartRef.current, { layout: { background: { type: ColorType.Solid, color: '#101622' }, textColor: '#98a2b3' }, grid: { vertLines: { color: '#1d2735' }, horzLines: { color: '#1d2735' } }, height: 420 })
    const s = c.addCandlestickSeries({ upColor: '#43d19e', downColor: '#ef6b73', borderVisible: false, wickUpColor: '#43d19e', wickDownColor: '#ef6b73' })
    s.setData(replay.candles.map((x, i) => ({ time: (x.open_time / 1000) as any, open: x.open, high: x.high, low: x.low, close: x.close })).slice(0, cursor + 1))
    chart.current = c; series.current = s
    const resize = () => c.applyOptions({ width: chartRef.current?.clientWidth || 800 })
    resize(); window.addEventListener('resize', resize); return () => window.removeEventListener('resize', resize)
  }, [replay, cursor])
  const step = () => setCursor(x => replay ? Math.min(x + 1, replay.candles.length - 1) : x)
  return <main>
    <header><div><span className="eyebrow">CHART AGENT LAB / PAPER ONLY</span><h1>Multi-agent market arena</h1><p>Replay first. Closed candles only. Every fill occurs on the next bar.</p></div><button onClick={load} disabled={running}>{running ? 'Loading…' : 'Reload replay'}</button></header>
    <section className="toolbar"><span className="pill">{replay?.symbol || 'BTCUSDT'} · {replay?.interval || '5m'}</span><button onClick={() => setCursor(0)}>Reset</button><button onClick={step}>Step 1 bar</button><span className="muted">Bar {cursor + 1} / {replay?.candles.length || 0} · {replay?.source || 'loading'}</span></section>
    <section className="grid"><div className="panel chart-panel"><div className="panel-title"><b>Shared chart</b><span>Replay mode</span></div><div ref={chartRef} className="chart" /></div><aside className="panel"><div className="panel-title"><b>Agent layers</b><span>Drawings + cursors</span></div>{Object.entries(selected).map(([name, on]) => <label className="agent-row" key={name}><input type="checkbox" checked={on} onChange={() => setSelected(s => ({ ...s, [name]: !s[name] }))}/><span className="dot" style={{background: colors[name]}}/><span>{name.replace(/_/g, ' ')}</span><small>{replay?.agents[name]?.drawings.length || 0} marks</small></label>)}<div className="reasoning">{replay && Object.entries(replay.agents).map(([name, a]) => selected[name] && <div key={name}><strong style={{color: colors[name]}}>{name}</strong><p>{a.reasoning[a.reasoning.length - 1]?.message}</p></div>)}</div></aside></section>
    <section className="panel leaderboard"><div className="panel-title"><b>Leaderboard</b><span>Net after fees vs 2× cost stress</span></div><table><thead><tr><th>Agent</th><th>Net return</th><th>Sharpe</th><th>2× Sharpe</th><th>MDD</th><th>Trades</th><th>Fee drag</th></tr></thead><tbody>{replay && Object.entries(replay.agents).map(([name, a]) => <tr key={name}><td><span className="dot" style={{background: colors[name]}}/> {name.replace(/_/g, ' ')}</td><td>{(a.metrics.net_return * 100).toFixed(2)}%</td><td>{a.metrics.net_sharpe.toFixed(2)}</td><td>{a.stress_2x.net_sharpe.toFixed(2)}</td><td>{(a.metrics.max_drawdown * 100).toFixed(2)}%</td><td>{a.metrics.trade_count}</td><td>${a.metrics.fee_drag.toFixed(2)}</td></tr>)}</tbody></table></section>
    <footer>Deterministic mock agents are enabled. LLM calls are opt-in through environment variables and never required for demos.</footer>
  </main>
}

import { createRoot } from 'react-dom/client'

createRoot(document.getElementById('root')!).render(<React.StrictMode><App /></React.StrictMode>)
