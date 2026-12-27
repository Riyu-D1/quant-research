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

export type LayoutMode = '1x1' | '1x2' | '2x2'

export type OrderflowLayers = {
  volumeProfile: boolean
  cvdPane: boolean
  footprintWalls: boolean
}

export type FootprintBucket = {
  price: number
  bid_vol: number
  ask_vol: number
  delta: number
  imbalance: 'buy_imbalance' | 'sell_imbalance' | null
}

export type OrderflowBar = {
  index: number
  open_time: number
  buy_vol: number
  sell_vol: number
  delta: number
  cvd: number
  poc_price: number
  stacked_buy_imbalances: number
  stacked_sell_imbalances: number
  cvd_divergence: 'bullish_divergence' | 'bearish_divergence' | null
  buckets: FootprintBucket[]
  source: string
}

export type VolumeProfileBin = {
  price: number
  volume: number
  buy_vol: number
  sell_vol: number
}

export type VolumeProfile = {
  poc: number
  vah: number
  val: number
  hvn: number[]
  lvn: number[]
  bins: VolumeProfileBin[]
  total_volume: number
}

export type OrderbookWall = {
  side: 'bid' | 'ask'
  price: number
  qty: number
  strength: number
  distance_bps: number
}

export type OrderbookWalls = {
  source: string
  is_real: boolean
  mid_price: number
  spread_bps: number
  bid_liquidity: number
  ask_liquidity: number
  imbalance_ratio: number
  bid_ask_ratio: number
  bid_walls: OrderbookWall[]
  ask_walls: OrderbookWall[]
  nearest_bid_wall: OrderbookWall | null
  nearest_ask_wall: OrderbookWall | null
}

export type OrderflowData = {
  source: string
  is_real: boolean
  bars: OrderflowBar[]
  volume_profile: VolumeProfile
  orderbook?: OrderbookWalls
  latest: {
    source: string
    is_real: boolean
    delta: number
    cvd: number
    cvd_divergence: string | null
    candle_poc: number
    stacked_buy_imbalances: number
    stacked_sell_imbalances: number
    session_poc: number
    session_vah: number
    session_val: number
  }
  telemetry?: {
    trade_count: number
    depth_updates: number
    latency_ms: number
    last_event_ms: number
  }
}

export type TournamentRow = {
  id: string
  name: string
  kind: 'swarm_preset' | 'individual_agent' | 'local_model' | 'baseline' | 'rule_strategy' | 'v9_skills'
  preset_id: string
  oos_net_return: number
  net_sharpe_1x: number
  stress_sharpe_2x: number
  max_drawdown: number
  win_rate: number
  profit_factor: number | null
  fee_drag: number
  trade_count: number
  deflated_sharpe: number
  badge: 'PASS' | 'BORDERLINE' | 'KILL'
  badge_reason: string
}

export type TournamentTrade = {
  agent: string
  side: 'long' | 'short' | string
  entry: number
  exit: number | null
  stop_loss: number | null
  take_profit: number | null
  size_pct: number
  pnl: number
  pnl_pct: number
  r_multiple: number | null
  fee: number
  reason: string
  opened_index: number
  closed_index: number | null
  patterns: string[]
  regime_label: string
}

export type TournamentResult = {
  run_id?: string
  symbol: string
  interval: string
  source: string
  total_bars: number
  fee_bps: number
  slippage_bps: number
  n_configs_tested: number
  splits: {
    fold: number
    train_bars: number
    purge_bars: number
    test_bars: number
    train_range: [number, number]
    test_range: [number, number]
  }[]
  leaderboard: TournamentRow[]
  oos_trades?: TournamentTrade[]
  summary: {
    pass_count: number
    borderline_count: number
    kill_count: number
    profitable_oos_trajectories: number
  }
}

export type OllamaModel = {
  name: string
  size_gb: number
  modified_at: string
}

export type GlobalRiskStatus = {
  paper_only: boolean
  emergency_paused: boolean
  pause_reason: string
  limits: {
    max_daily_drawdown_pct: number
    max_concurrent_positions: number
    max_trade_risk_pct: number
  }
  open_count: number
  open_positions: {
    position_id: string
    agent: string
    symbol: string
    side: string
    entry_price: number
    size_pct: number
  }[]
  closed_count: number
  daily_realized_pnl: number
  daily_drawdown_pct: number
  initial_equity: number
}

export type MCPStatus = {
  protocol_version: string
  server: { name: string; version: string }
  tool_count: number
  active_sessions: {
    session_id: string
    client_name: string
    connected_at: number
    calls: number
  }[]
  recent_calls: {
    ts: number
    tool: string
    agent: string
    session_id: string
  }[]
}

export type AutopsySnapshot = {
  agent: string
  decision_index: number
  opened_index: number
  closed_index: number
  window_start: number
  window_end: number
  trade: {
    side: string
    entry: number
    exit: number
    stop_loss: number | null
    take_profit: number | null
    size_pct: number
    pnl: number
    pnl_pct: number
    r_multiple: number | null
    fee_drag: number
    reason: string
    regime_label: string
  }
  patterns: string[]
  structure: Record<string, unknown>
  htf: Record<string, unknown>
  indicators: Record<string, number | null>
  orderflow: {
    source: string
    is_real: boolean
    delta: number
    cvd: number
    cvd_divergence: string | null
    candle_poc: number
    stacked_buy_imbalances: number
    stacked_sell_imbalances: number
    session_poc: number
    session_vah: number
    session_val: number
  }
  drawings: Drawing[]
  retrieved_memories: EpisodeItem[]
  committee_decision: CommitteeDecision | null
}

export type ReplayData = {
  candles: Candle[]
  agents: Record<string, AgentResult>
  patterns_feed: { bar_index: number; time: number; price: number; tags: string[] }[]
  tool_calls: { bar_index: number; time: number; agent: string; tool: string; args: Record<string, unknown> }[]
  reflections: { agent: string; bar_index: number; lesson: string; pnl_pct: number; r_multiple: number }[]
  committee_decisions: CommitteeDecision[]
  guard_events: GuardEvent[]
  dataset_events: Record<string, unknown>[]
  orderflow?: OrderflowData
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

export type MarketProfile = {
  symbol: string
  name: string
  asset_class: 'crypto' | 'equity' | 'fx_metals' | string
  group_label: string
  feed_provider: string
  fee_bps: number
  slippage_bps: number
  session_schedule: string
  supports_live_ws: boolean
  session_status?: { is_open: boolean; label: string; session_bucket_utc: string }
}

export type SandboxPlot = {
  name: string
  pane: 'overlay' | 'subpane' | string
  color: string
  data: { time: number; value: number }[]
}

export type SandboxTemplate = {
  id: string
  name: string
  description: string
  code: string
}

export type SandboxBacktestResult = {
  name: string
  paper_only: boolean
  badge: 'PASS' | 'BORDERLINE' | 'KILL' | string
  net_sharpe_1x: number
  net_sharpe_2x: number
  deflated_sharpe: number
  oos_net_return_1x: number
  oos_net_return_2x: number
  max_drawdown: number
  trades_count: number
  win_rate: number
  buy_and_hold_return: number
  buy_and_hold_curve: { time: number; equity: number }[]
  equity_curve: { time: number; equity: number }[]
  trades: Trade[]
  plots: SandboxPlot[]
  fee_bps: number
  slippage_bps: number
}

export type EdgeBucket = {
  label: string
  trades: number
  wins: number
  win_rate: number
  net_pnl: number
  expectancy: number
  profit_factor: number | null
  fees: number
}

export type SessionRegimeRow = {
  session: string
  regime: string
  bucket_key: string
  trades: number
  wins: number
  win_rate: number
  total_pnl: number
  expectancy: number
  profit_factor: number
}

export type EdgeAnalytics = {
  overall: EdgeBucket
  max_drawdown_pct: number
  underwater: { time: number; equity: number; drawdown_pct: number }[]
  session_heatmap: EdgeBucket[]
  pattern_attribution: EdgeBucket[]
  regime_attribution: EdgeBucket[]
  session_regime_breakdown?: SessionRegimeRow[]
}

export type HTFZone = {
  kind: string
  tf: string
  label: string
  price: number
  low: number
  high: number
  bias: 'bullish' | 'bearish' | string
  color: string
  time: number
}

export type MTFContext = {
  exec_interval: string
  bar_index: number
  bar_time: number
  alignment_score: number
  confluence_label: string
  timeframes: Record<string, {
    timeframe: string
    closed_bars: number
    trend: string
    trend_score: number
    last_close: number | null
  }>
  zones: HTFZone[]
}

export type RegimeTag = {
  session: string
  regime: string
  bucket_key: string
  adx: number
  plus_di: number
  minus_di: number
  atr_pct: number
  trailing_return_pct: number
}

export type BrokerPosition = {
  symbol: string
  side: 'long' | 'short'
  qty: number
  entry_price: number
  mark_price: number
  unrealized_pnl: number
  unrealized_pnl_pct: number
  stop_loss: number | null
  take_profit: number | null
  trailing_stop_pct: number | null
  opened_at: number
  session: string
  regime: string
}

export type BrokerOrder = {
  id: string
  symbol: string
  side: 'long' | 'short'
  order_type: 'market' | 'limit' | 'stop_limit' | 'bracket'
  qty: number
  limit_price: number | null
  stop_price: number | null
  take_profit: number | null
  stop_loss: number | null
  trailing_stop_pct: number | null
  status: string
  created_at: number
}

export type BrokerClosedTrade = {
  id: string
  symbol: string
  side: string
  qty: number
  entry_price: number
  exit_price: number
  gross_pnl: number
  fees: number
  net_pnl: number
  reason: string
  opened_at: number
  closed_at: number
  session: string
  regime: string
}

export type ProBrokerSnapshot = {
  paper_only: boolean
  initial_equity: number
  cash: number
  equity: number
  realized_pnl: number
  unrealized_pnl: number
  peak_equity?: number
  drawdown_pct?: number
  max_drawdown_pct?: number
  daily_realized_pnl?: number
  closed_trade_count?: number
  win_rate?: number
  open_positions?: number
  maker_fee_bps: number
  taker_fee_bps: number
  slippage_bps: number
  positions: BrokerPosition[]
  working_orders: BrokerOrder[]
  closed_trades: BrokerClosedTrade[]
  equity_curve?: { ts: number; equity: number; cash: number; unrealized_pnl: number; realized_pnl: number }[]
}

export type ReplaySummary = {
  focus_agent: string
  replay_pnl_usd: number
  replay_pnl_pct: number
  win_rate: number
  max_drawdown_pct: number
  trades_taken: number
  buy_and_hold_pct: number
  alpha_vs_bh_pct: number
  bars_replayed: number
}

export type AlertRule = {
  id: string
  kind: 'price_cross' | 'pattern' | 'consensus' | string
  symbol: string
  config: Record<string, unknown>
  enabled: boolean
  cooldown_sec: number
  created_at: number
}

export type AlertEvent = {
  id: string
  rule_id: string
  symbol: string
  kind: string
  title: string
  message: string
  bar_time: number
  triggered_at: number
}

