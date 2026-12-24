import React, { useEffect, useMemo, useState } from 'react'
import { apiUrl } from './apiConfig'
import { OllamaModel } from './types'

export type PacLayerKey =
  | 'structure'
  | 'order_blocks'
  | 'fvgs'
  | 'liquidity'
  | 'key_levels'
  | 'trade_box'

export type PacLayerToggles = Record<PacLayerKey, boolean>

export const DEFAULT_PAC_LAYERS: PacLayerToggles = {
  structure: true,
  order_blocks: true,
  fvgs: true,
  liquidity: true,
  key_levels: true,
  trade_box: true,
}

export type QuantDrawing = {
  layer: PacLayerKey
  type: 'structure_break' | 'swing_label' | 'zone' | 'level' | 'note' | 'trendline' | 'trade_box'
  label: string
  direction?: 'bullish' | 'bearish' | 'neutral'
  side?: 'long' | 'short'
  kind?: string
  t1?: number
  t2?: number
  time?: number
  price?: number
  p1?: number
  p2?: number
  low?: number
  high?: number
  entry?: number
  stop?: number
  target?: number
  rr?: number
  move_pct?: number
  color?: string
  dashed?: boolean
  mitigated?: boolean
  is_breaker?: boolean
  is_inverse?: boolean
  is_ote?: boolean
  volume_bias?: string
  fill_pct?: number
}

export type QuantProposal = {
  id: string
  symbol: string
  interval: string
  side: 'long' | 'short'
  qty: number
  notional_usd: number
  entry: number
  stop_loss: number
  take_profit: number
  rr_ratio: number
  net_rr: number
  risk_usd: number
  reward_usd: number
  move_pct: number
  confluence_score: number
  stop_dist_pct: number
  passed_gate: boolean
  gate_reasons: string[]
  thesis: string
  skill_id: string
  created_at_ms: number
  expires_at_ms: number
}

const PROMPT_CHIPS = [
  'Analyze my chart using ICT concepts and draw me a trade idea',
  'Find liquidity sweep + FVG setup',
  'Mark key S/R + breakout levels',
  'Explain current regime & why flat',
]

const BUILTIN_MODELS = [
  { id: 'auto', label: 'Auto (Recommended)', group: 'Built-in' },
  { id: 'algo-swarm-pac', label: 'Algo Swarm (PAC + v9 Skills)', group: 'Built-in' },
]

type Props = {
  symbol: string
  interval: string
  apiToken: string
  layers: PacLayerToggles
  onLayersChange: (next: PacLayerToggles) => void
  drawingsCount: number
  canUndo: boolean
  onUndo: () => void
  onClear: () => void
  onResult: (data: {
    drawings: QuantDrawing[]
    proposal: QuantProposal | null
    summary: string
    autoTrade?: { executed: boolean; reason?: string } | null
  }) => void
  activeProposal: QuantProposal | null
  onDismissProposal: () => void
  onApproveProposal: (proposal: QuantProposal) => Promise<void>
  autoTradeMode: boolean
  onAutoTradeModeChange: (enabled: boolean) => void
}

export const QuantPanel: React.FC<Props> = ({
  symbol,
  interval,
  apiToken,
  layers,
  onLayersChange,
  drawingsCount,
  canUndo,
  onUndo,
  onClear,
  onResult,
  activeProposal,
  onDismissProposal,
  onApproveProposal,
  autoTradeMode,
  onAutoTradeModeChange,
}) => {
  const [modelOpen, setModelOpen] = useState(false)
  const [modelSearch, setModelSearch] = useState('')
  const [selectedModel, setSelectedModel] = useState('auto')
  const [reasoning, setReasoning] = useState<'low' | 'medium' | 'high'>('medium')
  const [fast, setFast] = useState(false)
  const [prompt, setPrompt] = useState('')
  const [loading, setLoading] = useState(false)
  const [summary, setSummary] = useState('')
  const [llmNotice, setLlmNotice] = useState('')
  const [errorMsg, setErrorMsg] = useState('')
  const [ollamaModels, setOllamaModels] = useState<OllamaModel[]>([])
  const [layerMenuOpen, setLayerMenuOpen] = useState(false)
  const [editing, setEditing] = useState(false)
  const [editSl, setEditSl] = useState('')
  const [editTp, setEditTp] = useState('')
  const [editQty, setEditQty] = useState('')
  const [remainingSec, setRemainingSec] = useState(0)

  useEffect(() => {
    const headers: Record<string, string> = {}
    if (apiToken) headers.Authorization = `Bearer ${apiToken}`
    fetch(apiUrl('/api/settings/ollama-models'), { headers })
      .then(r => (r.ok ? r.json() : { models: [] }))
      .then(d => setOllamaModels(Array.isArray(d.models) ? d.models : []))
      .catch(() => setOllamaModels([]))
  }, [apiToken])

  useEffect(() => {
    if (!activeProposal) {
      setRemainingSec(0)
      setEditing(false)
      return
    }
    setEditSl(String(activeProposal.stop_loss))
    setEditTp(String(activeProposal.take_profit))
    setEditQty(String(activeProposal.qty))
    const tick = () => {
      const sec = Math.max(0, Math.ceil((activeProposal.expires_at_ms - Date.now()) / 1000))
      setRemainingSec(sec)
      if (sec <= 0) onDismissProposal()
    }
    tick()
    const timer = window.setInterval(tick, 1000)
    return () => window.clearInterval(timer)
  }, [activeProposal, onDismissProposal])

  const allModels = useMemo(() => {
    const ollama = ollamaModels.map(m => ({
      id: `ollama:${m.name}`,
      label: m.name,
      group: 'Local Ollama',
    }))
    return [...BUILTIN_MODELS, ...ollama]
  }, [ollamaModels])

  const filteredModels = useMemo(() => {
    const q = modelSearch.trim().toLowerCase()
    if (!q) return allModels
    return allModels.filter(m => m.label.toLowerCase().includes(q) || m.id.toLowerCase().includes(q))
  }, [allModels, modelSearch])

  const runAnalyze = async (promptText?: string) => {
    const text = (promptText ?? prompt).trim() || PROMPT_CHIPS[0]
    setPrompt(text)
    setLoading(true)
    setErrorMsg('')
    try {
      const headers: Record<string, string> = { 'Content-Type': 'application/json' }
      if (apiToken) headers.Authorization = `Bearer ${apiToken}`
      const res = await fetch(apiUrl('/api/quant/analyze'), {
        method: 'POST',
        headers,
        body: JSON.stringify({
          symbol,
          interval,
          prompt: text,
          model: selectedModel,
          reasoning_level: reasoning,
          fast,
          auto_execute: autoTradeMode,
        }),
      })
      const data = await res.json()
      if (!res.ok) {
        setErrorMsg(data.detail || `Quant analysis failed (${res.status})`)
        return
      }
      setSummary(data.summary || '')
      setLlmNotice(data.llm_notice || '')
      onResult({
        drawings: Array.isArray(data.drawings) ? data.drawings : [],
        proposal: data.proposal || null,
        summary: data.summary || '',
        autoTrade: data.auto_trade || null,
      })
    } catch {
      setErrorMsg('Unable to reach backend for Quant analysis.')
    } finally {
      setLoading(false)
    }
  }

  const toggleLayer = (key: PacLayerKey) => {
    onLayersChange({ ...layers, [key]: !layers[key] })
  }

  const formatCountdown = (s: number) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`

  return (
    <div className="quant-panel" data-testid="quant-panel">
      {/* Top toolbar: Model Picker, Reasoning, Fast, Mode, Overlay Toggles */}
      <div className="quant-toolbar">
        <div className="quant-model-wrap">
          <button
            type="button"
            className="quant-btn quant-model-btn"
            onClick={() => setModelOpen(o => !o)}
            data-testid="quant-model-picker"
          >
            <span className="quant-dot" />
            <span>{allModels.find(m => m.id === selectedModel)?.label || selectedModel}</span>
            <span className="quant-caret">▾</span>
          </button>
          {modelOpen && (
            <div className="quant-popover" data-testid="quant-model-dropdown">
              <input
                type="text"
                className="quant-search"
                placeholder="Search models..."
                value={modelSearch}
                onChange={e => setModelSearch(e.target.value)}
              />
              <div className="quant-model-list">
                {filteredModels.map(m => (
                  <button
                    key={m.id}
                    type="button"
                    className={`quant-model-item ${selectedModel === m.id ? 'active' : ''}`}
                    onClick={() => {
                      setSelectedModel(m.id)
                      setModelOpen(false)
                    }}
                  >
                    <span>{m.label}</span>
                    <small>{m.group}</small>
                  </button>
                ))}
                {modelSearch.trim() && !allModels.some(m => m.id === modelSearch.trim()) && (
                  <button
                    type="button"
                    className={`quant-model-item ${selectedModel === modelSearch.trim() ? 'active' : ''}`}
                    onClick={() => {
                      setSelectedModel(modelSearch.trim())
                      setModelOpen(false)
                    }}
                  >
                    <span>Use custom: {modelSearch.trim()}</span>
                    <small>Custom</small>
                  </button>
                )}
                {filteredModels.length === 0 && !modelSearch.trim() && (
                  <div className="quant-empty">No matching models</div>
                )}
              </div>
            </div>
          )}
        </div>

        <select
          aria-label="Reasoning level"
          className="quant-select"
          value={reasoning}
          onChange={e => setReasoning(e.target.value as 'low' | 'medium' | 'high')}
        >
          <option value="low">Low</option>
          <option value="medium">Medium</option>
          <option value="high">High</option>
        </select>

        <button
          type="button"
          className={`quant-btn ${fast ? 'active' : ''}`}
          onClick={() => setFast(f => !f)}
        >
          Fast
        </button>

        <button
          type="button"
          className={`quant-btn ${autoTradeMode ? 'active-warn' : ''}`}
          onClick={() => onAutoTradeModeChange(!autoTradeMode)}
          title="Toggle Confirm Card vs Live Auto-Trade Paper Mode"
        >
          {autoTradeMode ? 'Auto Paper: ON' : 'Confirm Card'}
        </button>

        <div className="quant-layer-wrap">
          <button
            type="button"
            className="quant-btn"
            onClick={() => setLayerMenuOpen(o => !o)}
          >
            PAC Layers ▾
          </button>
          {layerMenuOpen && (
            <div className="quant-popover quant-layer-menu">
              {([
                ['structure', 'Structure (BOS/CHoCH)'],
                ['order_blocks', 'Order Blocks & Breakers'],
                ['fvgs', 'FVGs & Inverse FVGs'],
                ['liquidity', 'Liquidity & Sweeps'],
                ['key_levels', 'PDH/PDL/Midnight/OTE'],
                ['trade_box', 'Risk/Reward Trade Box'],
              ] as const).map(([key, label]) => (
                <label key={key} className="quant-layer-item">
                  <input
                    type="checkbox"
                    checked={layers[key]}
                    onChange={() => toggleLayer(key)}
                  />
                  <span>{label}</span>
                </label>
              ))}
            </div>
          )}
        </div>

        <button type="button" className="quant-btn" disabled={!canUndo} onClick={onUndo}>
          Undo
        </button>
        <button type="button" className="quant-btn" disabled={drawingsCount === 0} onClick={onClear}>
          Clear ({drawingsCount})
        </button>
      </div>

      {/* Prompt chips */}
      <div className="quant-chips">
        {PROMPT_CHIPS.map(chip => (
          <button
            key={chip}
            type="button"
            className="quant-chip"
            disabled={loading}
            onClick={() => runAnalyze(chip)}
          >
            {chip}
          </button>
        ))}
      </div>

      {/* Input row */}
      <form
        className="quant-input-row"
        onSubmit={e => {
          e.preventDefault()
          runAnalyze()
        }}
      >
        <input
          type="text"
          className="quant-input"
          value={prompt}
          onChange={e => setPrompt(e.target.value)}
          placeholder={`Ask Quant to mark ${symbol} ${interval} structure or propose a paper trade...`}
        />
        <button type="submit" className="quant-send-btn" disabled={loading}>
          {loading ? 'Analyzing...' : 'Draw & Analyze'}
        </button>
      </form>

      {errorMsg && <div className="quant-error">{errorMsg}</div>}
      {summary && <div className="quant-summary">{summary}</div>}
      {llmNotice && <div className="quant-notice">{llmNotice}</div>}

      {/* Vela-style Confirm Card */}
      {activeProposal && (
        <div className={`confirm-card ${activeProposal.side}`} data-testid="quant-confirm-card">
          <div className="confirm-card-head">
            <span className={`confirm-badge ${activeProposal.side}`}>
              {activeProposal.side.toUpperCase()} · {activeProposal.symbol}
            </span>
            <span className="confirm-rr">R:R {activeProposal.rr_ratio.toFixed(2)}</span>
            <span className="confirm-timer">{formatCountdown(remainingSec)}</span>
          </div>
          <div className="confirm-grid">
            <div><small>Entry</small><strong>{activeProposal.entry.toFixed(2)}</strong></div>
            <div><small>Stop Loss</small><strong>{Number(editing ? editSl : activeProposal.stop_loss).toFixed(2)}</strong></div>
            <div><small>Take Profit</small><strong>{Number(editing ? editTp : activeProposal.take_profit).toFixed(2)}</strong></div>
            <div><small>Risk / Reward</small><strong>${activeProposal.risk_usd.toFixed(0)} / ${activeProposal.reward_usd.toFixed(0)}</strong></div>
          </div>
          <p className="confirm-thesis">{activeProposal.thesis}</p>
          {!activeProposal.passed_gate && activeProposal.gate_reasons.length > 0 && (
            <div className="confirm-gate-note">
              Gate note: {activeProposal.gate_reasons[0]}
            </div>
          )}
          {editing && (
            <div className="confirm-edit-row">
              <label>SL <input type="number" step="any" value={editSl} onChange={e => setEditSl(e.target.value)} /></label>
              <label>TP <input type="number" step="any" value={editTp} onChange={e => setEditTp(e.target.value)} /></label>
              <label>Qty <input type="number" step="any" value={editQty} onChange={e => setEditQty(e.target.value)} /></label>
            </div>
          )}
          <div className="confirm-actions">
            <button
              type="button"
              className="confirm-approve"
              disabled={!activeProposal.passed_gate}
              title={
                activeProposal.passed_gate
                  ? 'Place this paper order'
                  : `Blocked by risk/confluence gate: ${activeProposal.gate_reasons[0] || 'setup did not pass the gate'}`
              }
              onClick={async () => {
                if (!activeProposal.passed_gate) {
                  setErrorMsg(
                    `Blocked by risk/confluence gate: ${activeProposal.gate_reasons[0] || 'setup did not pass the gate'}`
                  )
                  return
                }
                setErrorMsg('')
                try {
                  await onApproveProposal({
                    ...activeProposal,
                    stop_loss: Number(editSl) || activeProposal.stop_loss,
                    take_profit: Number(editTp) || activeProposal.take_profit,
                    qty: Number(editQty) || activeProposal.qty,
                  })
                } catch (err) {
                  setErrorMsg(err instanceof Error ? err.message : 'Paper order rejected by backend.')
                }
              }}
            >
              {activeProposal.passed_gate ? 'Approve (Paper)' : 'Blocked by Gate'}
            </button>
            <button type="button" className="confirm-edit" onClick={() => setEditing(e => !e)}>
              {editing ? 'Done Edit' : 'Edit'}
            </button>
            <button type="button" className="confirm-reject" onClick={onDismissProposal}>
              Reject
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
