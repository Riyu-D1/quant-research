import React, { useState } from 'react'
import { OverlayFilter, SwarmAgentConfig, SwarmState } from './types'

type Props = {
  swarm: SwarmState | null
  overlayFilter: OverlayFilter
  selectedAgentName: string
  onOverlayFilterChange: (filter: OverlayFilter) => void
  onSelectAgent: (agentName: string) => void
  onLoadPreset: (presetId: string) => Promise<void>
  onLaunchCustom: (count: number, llmCount: number, modelOverride: string) => Promise<void>
  onToggleSwarmPause: (paused: boolean) => Promise<void>
  onAddAgent: (persona: string, engine: string, modelOverride: string) => Promise<void>
  onCloneAgent: (agentId: string) => Promise<void>
  onToggleAgentStatus: (agentId: string, nextStatus: string) => Promise<void>
  onRemoveAgent: (agentId: string) => Promise<void>
  busy: boolean
}

export const SwarmPanel: React.FC<Props> = ({
  swarm,
  overlayFilter,
  selectedAgentName,
  onOverlayFilterChange,
  onSelectAgent,
  onLoadPreset,
  onLaunchCustom,
  onToggleSwarmPause,
  onAddAgent,
  onCloneAgent,
  onToggleAgentStatus,
  onRemoveAgent,
  busy,
}) => {
  const [customCount, setCustomCount] = useState(6)
  const [customLlm, setCustomLlm] = useState(2)
  const [customModel, setCustomModel] = useState('')
  const [addPersona, setAddPersona] = useState('structure_smc')
  const [addEngine, setAddEngine] = useState('algo')
  const [showCustom, setShowCustom] = useState(false)

  if (!swarm) {
    return <div className="muted" style={{ padding: 12 }}>Loading swarm state...</div>
  }

  return (
    <div className="swarm-panel">
      <div className="swarm-section">
        <div className="swarm-header-row">
          <strong>Swarm Presets</strong>
          <button
            className="btn-xs"
            disabled={busy}
            onClick={() => onToggleSwarmPause(!swarm.paused)}
          >
            {swarm.paused ? 'Resume All' : 'Pause All'}
          </button>
        </div>

        <div className="preset-grid">
          {swarm.presets.map((p) => (
            <button
              key={p.id}
              className={`preset-btn ${swarm.active_preset === p.id ? 'active' : ''}`}
              disabled={busy}
              onClick={() => onLoadPreset(p.id)}
              title={p.description}
            >
              <span>{p.name}</span>
              <span className="muted">{p.agent_count}x</span>
            </button>
          ))}
          <button
            className={`preset-btn ${showCustom || swarm.active_preset === 'custom' ? 'active' : ''}`}
            disabled={busy}
            onClick={() => setShowCustom((v) => !v)}
          >
            <span>Custom Swarm...</span>
            <span className="muted">3–16</span>
          </button>
        </div>

        {showCustom && (
          <div className="custom-swarm-box">
            <div className="custom-row">
              <label>
                Agents ({customCount})
                <input
                  type="range"
                  min={3}
                  max={16}
                  value={customCount}
                  onChange={(e) => {
                    const next = Number(e.target.value)
                    setCustomCount(next)
                    if (customLlm > next) setCustomLlm(next)
                  }}
                />
              </label>
              <label>
                LLM ({customLlm})
                <input
                  type="range"
                  min={0}
                  max={customCount}
                  value={customLlm}
                  onChange={(e) => setCustomLlm(Number(e.target.value))}
                />
              </label>
            </div>
            <div className="custom-row">
              <input
                type="text"
                placeholder="Optional model override (e.g. gpt-4o-mini)"
                value={customModel}
                onChange={(e) => setCustomModel(e.target.value)}
              />
              <button
                className="primary btn-xs"
                disabled={busy}
                onClick={() => onLaunchCustom(customCount, customLlm, customModel)}
              >
                Launch Custom
              </button>
            </div>
          </div>
        )}
      </div>

      <div className="swarm-section">
        <div className="swarm-header-row">
          <strong>Chart Overlay Filter</strong>
          <span className="muted">{swarm.running_count}/{swarm.agent_count} active</span>
        </div>
        <div className="filter-pills">
          <button
            className={overlayFilter === 'top3' ? 'pill active' : 'pill'}
            onClick={() => onOverlayFilterChange('top3')}
          >
            Top 3 Performers
          </button>
          <button
            className={overlayFilter === 'all' ? 'pill active' : 'pill'}
            onClick={() => onOverlayFilterChange('all')}
          >
            Show All
          </button>
          <button
            className={overlayFilter === 'selected' ? 'pill active' : 'pill'}
            onClick={() => onOverlayFilterChange('selected')}
          >
            Selected Only
          </button>
        </div>
      </div>

      <div className="swarm-section">
        <div className="swarm-header-row">
          <strong>Add Agent</strong>
        </div>
        <div className="add-agent-row">
          <select value={addPersona} onChange={(e) => setAddPersona(e.target.value)}>
            <option value="structure_smc">SMC Structure</option>
            <option value="orderflow_momentum">Orderflow Momentum</option>
            <option value="mean_reversion_vol">Mean Reversion Vol</option>
          </select>
          <select value={addEngine} onChange={(e) => setAddEngine(e.target.value)}>
            <option value="algo">Algo</option>
            <option value="llm">LLM</option>
          </select>
          <button
            className="btn-xs primary"
            disabled={busy || swarm.agent_count >= 16}
            onClick={() => onAddAgent(addPersona, addEngine, customModel)}
          >
            + Add
          </button>
        </div>
      </div>

      <div className="swarm-roster">
        {swarm.agents.map((a: SwarmAgentConfig) => {
          const isSelected = selectedAgentName === a.name
          return (
            <div
              key={a.id}
              className={`roster-card ${isSelected ? 'selected' : ''} ${a.status === 'paused' ? 'paused' : ''}`}
              onClick={() => onSelectAgent(a.name)}
            >
              <div className="roster-top">
                <span className="roster-name">
                  <span className="dot" style={{ background: a.color }} />
                  <strong>{a.name}</strong>
                  <span className={`engine-tag ${a.engine}`}>{a.engine.toUpperCase()}</span>
                </span>
                <span className={a.last_pnl_pct >= 0 ? 'pos' : 'neg'}>
                  {(a.last_pnl_pct * 100).toFixed(2)}%
                </span>
              </div>
              <div className="roster-meta">
                <span>{a.persona}</span>
                <span>{a.last_pattern || a.last_action}</span>
                <span className={`guard-tag ${a.guard_state}`}>{a.guard_state}</span>
              </div>
              <div className="roster-actions" onClick={(e) => e.stopPropagation()}>
                <button
                  className="btn-xs"
                  disabled={busy}
                  onClick={() => onToggleAgentStatus(a.id, a.status === 'running' ? 'paused' : 'running')}
                >
                  {a.status === 'running' ? 'Pause' : 'Resume'}
                </button>
                <button
                  className="btn-xs"
                  disabled={busy || swarm.agent_count >= 16}
                  onClick={() => onCloneAgent(a.id)}
                >
                  Clone
                </button>
                <button
                  className="btn-xs danger"
                  disabled={busy || swarm.agent_count <= 1}
                  onClick={() => onRemoveAgent(a.id)}
                >
                  Remove
                </button>
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}
