export type Candle = {
  open_time: number
  open: number
  high: number
  low: number
  close: number
  volume: number
}

export type Drawing = {
  kind: 'level' | 'zone' | 'trendline' | 'fib' | 'measure' | 'note' | string
  values: Record<string, number | string>
  agent: string
  index: number
  time?: number
}

export type Trade = {
  side: 'long' | 'short'
  size_pct: number
  entry: number
  exit: number | null
  stop_loss: number | null
  take_profit: number | null
  reason: string
  fee: number
  pnl: number | null
  pnl_pct: number | null
  r_multiple: number | null
  opened_index: number
  closed_index: number | null
  opened_time: number
  closed_time: number | null
  patterns: string[]
  regime_label: string
}

export type CursorPoint = {
  index: number
  time: number
  price: number
  action: string
  pattern: string
}

export type ReasoningItem = {
  index?: number
  time?: number
  agent?: string
  action?: string
  patterns?: string[]
  recalled_count?: number
  message: string
}

export type EpisodeItem = {
  agent: string
  setup: string
  lesson: string
  pnl_pct: number
  r_multiple: number
  fee_drag: number
  patterns?: string[]
  regime_label?: string
}

export type PatternStat = {
  pattern: string
  trades: number
  wins: number
  losses: number
  win_rate: number
  posterior_win_rate: number
  avg_r: number
  ewma_r: number
  expectancy_pct: number
  fee_drag: number
}

export type LearningCurve = {
  total_closed: number
  early_expectancy_pct: number
  recent_expectancy_pct: number
  improvement_pct: number
  rolling_sharpe: { trade: number; bar_index: number; sharpe: number }[]
  cumulative_expectancy: { trade: number; bar_index: number; expectancy_pct: number }[]
  pattern_table: PatternStat[]
}

export type GuardEvent = {
  agent: string
  bar_index: number | null
  state: string
  size_multiplier: number
  drawdown: number
  losing_streak: number
  reason: string
}

export type GuardState = {
  state: string
  paused: boolean
  size_multiplier: number
  drawdown: number
  losing_streak: number
  reason: string | null
  events: GuardEvent[]
}

export type AgentMetrics = {
  net_return: number
  net_sharpe: number
  max_drawdown: number
  win_rate: number
  profit_factor: number | null
  trade_count: number
  fee_drag: number
}

export type CommitteeDecision = {
  bar_index: number
  time: number
  verdict: 'approve' | 'veto'
  reason: string
  side?: string
  proposer?: string
  consensus_count?: number
}

export type AgentResult = {
  metrics: AgentMetrics
  stress_2x: Partial<AgentMetrics>
  equity_curve: number[]
  trades: Trade[]
  drawings: Drawing[]
  cursors: CursorPoint[]
  reasoning: ReasoningItem[]
  memory: EpisodeItem[]
  learning: LearningCurve
  guard: GuardState
  decisions?: CommitteeDecision[]
  color?: string
  engine?: string
  persona?: string
  status?: string
}

export type SwarmAgentConfig = {
  id: string
  name: string
  persona: string
  engine: 'algo' | 'llm' | string
  model_override: string
  risk_scale: number
  status: 'running' | 'paused' | string
  color: string
  last_pattern: string
  last_action: string
  last_pnl_pct: number
  trade_count: number
  win_rate: number
  guard_state: string
  drawings_count: number
}

export type SwarmPreset = {
  id: string
  name: string
  description: string
  agent_count: number
}

export type SwarmConsensus = {
  direction: 'bullish' | 'bearish' | 'neutral' | string
  conviction_pct: number
  weighted_score: number
  participating: number
  total_active: number
  long_votes: number
  short_votes: number
  hold_votes: number
  top_patterns: string[]
  breakdown: {
    agent: string
    side: string
    weight: number
    expectancy_pct: number
    confidence: number
    patterns: string[]
  }[]
}

export type SwarmState = {
  active_preset: string
  paused: boolean
  concurrency: number
  agent_count: number
  running_count: number
  agents: SwarmAgentConfig[]
  consensus: SwarmConsensus
  presets: SwarmPreset[]
}

export type AppSettings = {
  llm_base_url: string
  llm_api_key_masked: string
  llm_api_key_set: boolean
  llm_model: string
  lab_api_token_masked: string
  lab_api_token_set: boolean
  swarm_concurrency: number
  default_fee_bps: number
  default_slippage_bps: number
  data_dir?: string
}

export type OverlayFilter = 'top3' | 'all' | 'selected'

export type ReplayData = {
  candles: Candle[]
  agents: Record<string, AgentResult>
  patterns_feed: { bar_index: number; time: number; price: number; tags: string[] }[]
  tool_calls: { bar_index: number; time: number; agent: string; tool: string; args: Record<string, unknown> }[]
  reflections: { agent: string; bar_index: number; lesson: string; pnl_pct: number; r_multiple: number }[]
  committee_decisions: CommitteeDecision[]
  guard_events: GuardEvent[]
  dataset_events: Record<string, unknown>[]
  swarm?: SwarmState
  consensus?: SwarmConsensus
  source?: string
  symbol?: string
  interval?: string
}

export type ExternalAgentState = {
  agents: { id: string; name: string; persona: string; color?: string; cursor?: { time?: number; price?: number; action?: string; pattern?: string } | null }[]
  drawings: { kind: string; agent?: string; agent_id?: string; [k: string]: unknown }[]
  trades: { side?: string; agent?: string; reason?: string; paper_only?: boolean }[]
}

export const AGENT_COLORS: Record<string, string> = {
  structure_smc: '#56ccf2',
  orderflow_momentum: '#bb6bd9',
  mean_reversion_vol: '#f2c94c',
  committee: '#ef6b73',
  buy_and_hold: '#43d19e',
}
