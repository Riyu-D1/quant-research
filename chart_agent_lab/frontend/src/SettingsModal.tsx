import React, { useCallback, useEffect, useState } from 'react'
import { apiUrl, getSavedServerUrl, pingServerHealth, setSavedServerUrl } from './apiConfig'
import { AppSettings, OllamaModel } from './types'

type Props = {
  open: boolean
  apiToken: string
  onTokenChange: (token: string) => void
  onClose: () => void
  onSaved: (settings: AppSettings) => void
}

export const SettingsModal: React.FC<Props> = ({ open, apiToken, onTokenChange, onClose, onSaved }) => {
  const [llmBaseUrl, setLlmBaseUrl] = useState('')
  const [llmApiKey, setLlmApiKey] = useState('')
  const [llmApiKeySet, setLlmApiKeySet] = useState(false)
  const [llmModel, setLlmModel] = useState('')
  const [labApiToken, setLabApiToken] = useState('')
  const [labApiTokenSet, setLabApiTokenSet] = useState(false)
  const [concurrency, setConcurrency] = useState(4)
  const [feeBps, setFeeBps] = useState(10)
  const [slippageBps, setSlippageBps] = useState(5)
  const [dataDir, setDataDir] = useState('')
  const [saving, setSaving] = useState(false)
  const [testing, setTesting] = useState(false)
  const [statusMsg, setStatusMsg] = useState<{ ok: boolean; text: string } | null>(null)
  const [ollamaModels, setOllamaModels] = useState<OllamaModel[]>([])
  const [ollamaMsg, setOllamaMsg] = useState('')
  const [ollamaLoading, setOllamaLoading] = useState(false)
  const [serverUrl, setServerUrl] = useState(() => getSavedServerUrl())
  const [serverPing, setServerPing] = useState<{ ok: boolean; latencyMs: number; version?: string; error?: string } | null>(null)
  const [lanInfo, setLanInfo] = useState<{ lan_enabled: boolean; primary_url: string; lan_urls: string[] } | null>(null)

  const refreshOllama = useCallback(async () => {
    setOllamaLoading(true)
    try {
      const headers: Record<string, string> = {}
      if (apiToken) headers.Authorization = `Bearer ${apiToken}`
      const r = await fetch(apiUrl('/api/settings/ollama-models'), { headers })
      const data = await r.json()
      setOllamaModels(Array.isArray(data.models) ? data.models : [])
      setOllamaMsg(data.message || '')
    } catch {
      setOllamaModels([])
      setOllamaMsg('Unable to query local Ollama')
    } finally {
      setOllamaLoading(false)
    }
  }, [apiToken])

  useEffect(() => {
    if (!open) return
    setStatusMsg(null)
    setServerPing(null)
    refreshOllama()
    fetch(apiUrl('/api/system/lan-info'))
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => d && setLanInfo(d))
      .catch(() => setLanInfo(null))
    fetch(apiUrl('/api/settings'))
      .then((r) => r.json())
      .then((cfg: AppSettings) => {
        setLlmBaseUrl(cfg.llm_base_url || '')
        setLlmApiKey(cfg.llm_api_key_set ? cfg.llm_api_key_masked : '')
        setLlmApiKeySet(Boolean(cfg.llm_api_key_set))
        setLlmModel(cfg.llm_model || '')
        setLabApiToken(cfg.lab_api_token_set ? cfg.lab_api_token_masked : '')
        setLabApiTokenSet(Boolean(cfg.lab_api_token_set))
        setConcurrency(Number(cfg.swarm_concurrency || 4))
        setFeeBps(Number(cfg.default_fee_bps ?? 10))
        setSlippageBps(Number(cfg.default_slippage_bps ?? 5))
        setDataDir(cfg.data_dir || '')
      })
      .catch(() => setStatusMsg({ ok: false, text: 'Failed to load settings' }))
  }, [open])

  if (!open) return null

  const authHeaders = (): Record<string, string> => {
    const h: Record<string, string> = { 'Content-Type': 'application/json' }
    const activeToken =
      apiToken || (labApiToken && !labApiToken.includes('••••') ? labApiToken.trim() : '')
    if (activeToken) h.Authorization = `Bearer ${activeToken}`
    return h
  }

  const handleSave = async () => {
    setSaving(true)
    setStatusMsg(null)
    try {
      const res = await fetch(apiUrl('/api/settings'), {
        method: 'POST',
        headers: authHeaders(),
        body: JSON.stringify({
          llm_base_url: llmBaseUrl,
          llm_api_key: llmApiKey,
          llm_model: llmModel,
          lab_api_token: labApiToken,
          swarm_concurrency: concurrency,
          default_fee_bps: feeBps,
          default_slippage_bps: slippageBps,
        }),
      })
      const payload = await res.json()
      if (!res.ok) {
        setStatusMsg({ ok: false, text: payload.detail || `Failed to save settings (${res.status}).` })
        return
      }
      const saved: AppSettings = payload
      if (labApiToken && !labApiToken.includes('••••')) {
        onTokenChange(labApiToken.trim())
      }
      setLlmApiKey(saved.llm_api_key_set ? saved.llm_api_key_masked : '')
      setLlmApiKeySet(Boolean(saved.llm_api_key_set))
      setLabApiToken(saved.lab_api_token_set ? saved.lab_api_token_masked : '')
      setLabApiTokenSet(Boolean(saved.lab_api_token_set))
      setStatusMsg({ ok: true, text: 'Settings saved to persistent app-data directory.' })
      onSaved(saved)
    } catch {
      setStatusMsg({ ok: false, text: 'Failed to save settings.' })
    } finally {
      setSaving(false)
    }
  }

  const handleTestLlm = async () => {
    setTesting(true)
    setStatusMsg(null)
    try {
      const res = await fetch(apiUrl('/api/settings/test-llm'), {
        method: 'POST',
        headers: authHeaders(),
        body: JSON.stringify({
          llm_base_url: llmBaseUrl,
          llm_api_key: llmApiKey,
          llm_model: llmModel,
        }),
      })
      const out = await res.json()
      if (!res.ok) {
        setStatusMsg({ ok: false, text: out.detail || `Connection test rejected (${res.status}).` })
        return
      }
      if (out.ok) {
        setStatusMsg({
          ok: true,
          text: `Connected (${out.model}, ${out.latency_ms}ms): ${out.message || 'OK'}`,
        })
      } else {
        setStatusMsg({ ok: false, text: out.message || out.error || 'Connection test failed.' })
      }
    } catch {
      setStatusMsg({ ok: false, text: 'Network error testing LLM endpoint.' })
    } finally {
      setTesting(false)
    }
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="Settings">
        <div className="modal-header">
          <div>
            <h2>Settings &amp; Model Configuration</h2>
            <p className="muted">Paper-only local config · stored in {dataDir || 'app data dir'}</p>
          </div>
          <button className="btn-xs" onClick={onClose}>Close</button>
        </div>

        <div className="modal-body">
          <label className="field">
            <span>LLM Base URL (OpenAI, OpenRouter, Ollama, Groq, LM Studio)</span>
            <input
              type="text"
              placeholder="https://api.openai.com/v1 or http://127.0.0.1:11434/v1"
              value={llmBaseUrl}
              onChange={(e) => setLlmBaseUrl(e.target.value)}
            />
          </label>

          <label className="field">
            <span>LLM API Key {llmApiKeySet ? '(saved — masked)' : '(optional for local Ollama)'}</span>
            <input
              type="password"
              placeholder="sk-... (never shown in logs or responses)"
              value={llmApiKey}
              onChange={(e) => setLlmApiKey(e.target.value)}
            />
          </label>

          <label className="field">
            <span>Default LLM Model</span>
            <input
              type="text"
              placeholder="gpt-4o-mini / llama3.1 / qwen2.5:7b"
              value={llmModel}
              onChange={(e) => setLlmModel(e.target.value)}
            />
          </label>

          <div className="ollama-picker" data-testid="ollama-picker">
            <div className="ollama-head">
              <span>Local Ollama Auto-Discovery (<code>localhost:11434</code>)</span>
              <button type="button" className="btn-xs" onClick={refreshOllama} disabled={ollamaLoading}>
                {ollamaLoading ? 'Scanning...' : 'Refresh Ollama'}
              </button>
            </div>
            {ollamaModels.length > 0 ? (
              <div className="ollama-pills">
                {ollamaModels.map((m) => (
                  <button
                    key={m.name}
                    type="button"
                    className={`ollama-pill ${llmModel === m.name ? 'active' : ''}`}
                    onClick={() => {
                      setLlmBaseUrl('http://localhost:11434/v1')
                      setLlmModel(m.name)
                    }}
                  >
                    {m.name} {m.size_gb > 0 ? `(${m.size_gb}GB)` : ''}
                  </button>
                ))}
              </div>
            ) : (
              <div className="muted-tiny">{ollamaMsg || 'No local Ollama models detected.'}</div>
            )}
          </div>

          <label className="field">
            <span>Optional Headless API Token (LAB_API_TOKEN) {labApiTokenSet ? '(saved)' : ''}</span>
            <input
              type="password"
              placeholder="Bearer token for external headless agents"
              value={labApiToken}
              onChange={(e) => setLabApiToken(e.target.value)}
            />
          </label>

          <div className="field-grid">
            <label className="field">
              <span>Swarm Concurrency ({concurrency})</span>
              <input
                type="number"
                min={1}
                max={16}
                value={concurrency}
                onChange={(e) => setConcurrency(Number(e.target.value))}
              />
            </label>
            <label className="field">
              <span>Default Fee (bps)</span>
              <input
                type="number"
                min={0}
                max={100}
                value={feeBps}
                onChange={(e) => setFeeBps(Number(e.target.value))}
              />
            </label>
            <label className="field">
              <span>Default Slippage (bps)</span>
              <input
                type="number"
                min={0}
                max={100}
                value={slippageBps}
                onChange={(e) => setSlippageBps(Number(e.target.value))}
              />
            </label>
          </div>

          {/* v10 Server URL & Connection Test (for iPhone / LAN / Remote backend) */}
          <div className="settings-section-box">
            <div className="settings-section-title">Server URL &amp; iPhone Connection</div>
            <div className="field-row" style={{ alignItems: 'flex-end', gap: 8 }}>
              <label className="field" style={{ flex: 1 }}>
                <span>Backend Server URL (blank = same origin)</span>
                <input
                  type="text"
                  value={serverUrl}
                  placeholder="http://192.168.1.42:8765"
                  onChange={(e) => setServerUrl(e.target.value)}
                />
              </label>
              <button
                type="button"
                onClick={async () => {
                  const res = await pingServerHealth(serverUrl)
                  setServerPing(res)
                }}
              >
                Ping /api/health
              </button>
              <button
                type="button"
                onClick={() => {
                  setSavedServerUrl(serverUrl)
                  setStatusMsg({ ok: true, text: 'Server URL saved. Reloading data connection...' })
                }}
              >
                Apply URL
              </button>
            </div>
            {serverPing && (
              <div className={`settings-status ${serverPing.ok ? 'ok' : 'err'}`} style={{ marginTop: 6 }}>
                {serverPing.ok
                  ? `Connected · v${serverPing.version || '10.0.0'} · ${serverPing.latencyMs}ms`
                  : `Failed (${serverPing.error || 'unreachable'}) · ${serverPing.latencyMs}ms`}
              </div>
            )}
            {lanInfo && (
              <div className="lan-info-box">
                <div>
                  <strong>LAN / iPhone Access:</strong>{' '}
                  {lanInfo.lan_enabled ? 'Enabled (0.0.0.0)' : 'Local only (127.0.0.1 safe default)'}
                </div>
                <div className="lan-url-text">
                  Local Wi-Fi URL: <code>{lanInfo.primary_url}</code>
                </div>
                <small style={{ color: '#94a3b8' }}>
                  To allow iPhone access from the Mac app, enable &ldquo;Allow LAN / iPhone Access&rdquo; in the macOS menu bar or launch with <code>CHART_LAB_HOST=0.0.0.0</code>.
                </small>
              </div>
            )}
          </div>

          {statusMsg && (
            <div className={`settings-status ${statusMsg.ok ? 'ok' : 'err'}`}>
              {statusMsg.text}
            </div>
          )}
        </div>

        <div className="modal-footer">
          <button onClick={handleTestLlm} disabled={testing || saving}>
            {testing ? 'Testing...' : 'Test LLM Connection'}
          </button>
          <div style={{ display: 'flex', gap: 8 }}>
            <button onClick={onClose}>Cancel</button>
            <button className="primary" onClick={handleSave} disabled={saving}>
              {saving ? 'Saving...' : 'Save Settings'}
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
