import Foundation

// MARK: - Defensive JSON Helper

/// Lossless `Sendable` container for arbitrary backend metadata (`structure`, extra fields).
enum JSONValue: Codable, Sendable, Equatable {
    case string(String)
    case number(Double)
    case bool(Bool)
    case array([JSONValue])
    case object([String: JSONValue])
    case null

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let b = try? container.decode(Bool.self) {
            self = .bool(b)
        } else if let n = try? container.decode(Double.self) {
            self = .number(n)
        } else if let s = try? container.decode(String.self) {
            self = .string(s)
        } else if let arr = try? container.decode([JSONValue].self) {
            self = .array(arr)
        } else if let obj = try? container.decode([String: JSONValue].self) {
            self = .object(obj)
        } else {
            self = .null
        }
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .string(let s): try container.encode(s)
        case .number(let n): try container.encode(n)
        case .bool(let b): try container.encode(b)
        case .array(let a): try container.encode(a)
        case .object(let o): try container.encode(o)
        case .null: try container.encodeNil()
        }
    }

    var stringValue: String? {
        if case .string(let s) = self { return s }
        return nil
    }

    var doubleValue: Double? {
        if case .number(let n) = self { return n }
        return nil
    }

    var objectValue: [String: JSONValue]? {
        if case .object(let o) = self { return o }
        return nil
    }
}

// MARK: - Health

struct HealthResponse: Codable, Sendable {
    var status: String?
    var version: String?
    var paperOnly: Bool?
    var swarmAgents: Int?
    var mcpTools: Int?
    var emergencyPaused: Bool?
    var alertRules: Int?
    var pricePollerRunning: Bool?
    var autopilotEnabled: Bool?
    var serverTsMs: Int64?

    enum CodingKeys: String, CodingKey {
        case status
        case version
        case paperOnly = "paper_only"
        case swarmAgents = "swarm_agents"
        case mcpTools = "mcp_tools"
        case emergencyPaused = "emergency_paused"
        case alertRules = "alert_rules"
        case pricePollerRunning = "price_poller_running"
        case autopilotEnabled = "autopilot_enabled"
        case serverTsMs = "server_ts_ms"
    }
}

// MARK: - Candles

struct Candle: Codable, Sendable, Identifiable, Equatable {
    var openTime: Int64
    var open: Double
    var high: Double
    var low: Double
    var close: Double
    var volume: Double

    var id: Int64 { openTime }
    var isBullish: Bool { close >= open }

    enum CodingKeys: String, CodingKey {
        case openTime = "open_time"
        case open, high, low, close, volume
    }

    init(openTime: Int64, open: Double, high: Double, low: Double, close: Double, volume: Double) {
        self.openTime = openTime
        self.open = open
        self.high = high
        self.low = low
        self.close = close
        self.volume = volume
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.openTime = (try? c.decode(Int64.self, forKey: .openTime))
            ?? Int64((try? c.decode(Double.self, forKey: .openTime)) ?? 0)
        self.open = (try? c.decode(Double.self, forKey: .open)) ?? 0
        self.high = (try? c.decode(Double.self, forKey: .high)) ?? 0
        self.low = (try? c.decode(Double.self, forKey: .low)) ?? 0
        self.close = (try? c.decode(Double.self, forKey: .close)) ?? 0
        self.volume = (try? c.decode(Double.self, forKey: .volume)) ?? 0
    }
}

struct CandlesResponse: Codable, Sendable {
    var symbol: String?
    var interval: String?
    var source: String?
    var candles: [Candle]?
}

// MARK: - LuxAlgo PAC / SMC Drawings & Structure

struct ChartDrawing: Codable, Sendable, Identifiable, Equatable {
    var layer: String?
    var type: String?
    var label: String?
    var direction: String?
    var kind: String?
    var color: String?
    var dashed: Bool?

    var t1: Int64?
    var t2: Int64?
    var time: Int64?

    var price: Double?
    var p1: Double?
    var p2: Double?
    var low: Double?
    var high: Double?

    var entry: Double?
    var stop: Double?
    var target: Double?
    var rr: Double?
    var movePct: Double?
    var side: String?

    var mitigated: Bool?
    var isBreaker: Bool?
    var isInverse: Bool?
    var isOte: Bool?
    var fillPct: Double?

    var id: String {
        "\(layer ?? "")-\(type ?? "")-\(label ?? "")-\(t1 ?? time ?? 0)-\(price ?? low ?? entry ?? 0)"
    }

    enum CodingKeys: String, CodingKey {
        case layer, type, label, direction, kind, color, dashed
        case t1, t2, time
        case price, p1, p2, low, high
        case entry, stop, target, rr, side
        case movePct = "move_pct"
        case mitigated
        case isBreaker = "is_breaker"
        case isInverse = "is_inverse"
        case isOte = "is_ote"
        case fillPct = "fill_pct"
    }
}

struct PACStructureResponse: Codable, Sendable {
    var symbol: String?
    var interval: String?
    var source: String?
    var barTime: Int64?
    var price: Double?
    var structure: [String: JSONValue]?
    var drawings: [ChartDrawing]?

    enum CodingKeys: String, CodingKey {
        case symbol, interval, source, price, structure, drawings
        case barTime = "bar_time"
    }

    var trend: String {
        structure?["trend"]?.stringValue ?? "neutral"
    }

    var premiumDiscountZone: String {
        structure?["premium_discount"]?.objectValue?["zone"]?.stringValue ?? "equilibrium"
    }
}

// MARK: - Quant Analyze (Vela-style)

struct QuantAnalyzeRequest: Codable, Sendable {
    var symbol: String
    var interval: String
    var prompt: String
    var model: String
    var reasoningLevel: String
    var fast: Bool
    var autoExecute: Bool
    var limit: Int
    var source: String

    enum CodingKeys: String, CodingKey {
        case symbol, interval, prompt, model, fast, limit, source
        case reasoningLevel = "reasoning_level"
        case autoExecute = "auto_execute"
    }
}

struct QuantProposal: Codable, Sendable, Identifiable, Equatable {
    var id: String
    var symbol: String?
    var interval: String?
    var side: String?
    var qty: Double?
    var notionalUsd: Double?
    var entry: Double?
    var stopLoss: Double?
    var takeProfit: Double?
    var rrRatio: Double?
    var netRr: Double?
    var riskUsd: Double?
    var rewardUsd: Double?
    var movePct: Double?
    var confluenceScore: Double?
    var stopDistPct: Double?
    var passedGate: Bool?
    var gateReasons: [String]?
    var thesis: String?
    var skillId: String?
    var createdAtMs: Int64?
    var expiresAtMs: Int64?

    enum CodingKeys: String, CodingKey {
        case id, symbol, interval, side, qty, entry, thesis
        case notionalUsd = "notional_usd"
        case stopLoss = "stop_loss"
        case takeProfit = "take_profit"
        case rrRatio = "rr_ratio"
        case netRr = "net_rr"
        case riskUsd = "risk_usd"
        case rewardUsd = "reward_usd"
        case movePct = "move_pct"
        case confluenceScore = "confluence_score"
        case stopDistPct = "stop_dist_pct"
        case passedGate = "passed_gate"
        case gateReasons = "gate_reasons"
        case skillId = "skill_id"
        case createdAtMs = "created_at_ms"
        case expiresAtMs = "expires_at_ms"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.id = (try? c.decode(String.self, forKey: .id)) ?? UUID().uuidString
        self.symbol = try? c.decode(String.self, forKey: .symbol)
        self.interval = try? c.decode(String.self, forKey: .interval)
        self.side = try? c.decode(String.self, forKey: .side)
        self.qty = try? c.decode(Double.self, forKey: .qty)
        self.notionalUsd = try? c.decode(Double.self, forKey: .notionalUsd)
        self.entry = try? c.decode(Double.self, forKey: .entry)
        self.stopLoss = try? c.decode(Double.self, forKey: .stopLoss)
        self.takeProfit = try? c.decode(Double.self, forKey: .takeProfit)
        self.rrRatio = try? c.decode(Double.self, forKey: .rrRatio)
        self.netRr = try? c.decode(Double.self, forKey: .netRr)
        self.riskUsd = try? c.decode(Double.self, forKey: .riskUsd)
        self.rewardUsd = try? c.decode(Double.self, forKey: .rewardUsd)
        self.movePct = try? c.decode(Double.self, forKey: .movePct)
        self.confluenceScore = try? c.decode(Double.self, forKey: .confluenceScore)
        self.stopDistPct = try? c.decode(Double.self, forKey: .stopDistPct)
        self.passedGate = try? c.decode(Bool.self, forKey: .passedGate)
        self.gateReasons = try? c.decode([String].self, forKey: .gateReasons)
        self.thesis = try? c.decode(String.self, forKey: .thesis)
        self.skillId = try? c.decode(String.self, forKey: .skillId)
        self.createdAtMs = try? c.decode(Int64.self, forKey: .createdAtMs)
        self.expiresAtMs = try? c.decode(Int64.self, forKey: .expiresAtMs)
    }
}

struct AutoTradeResult: Codable, Sendable, Equatable {
    var executed: Bool?
    var reason: String?
}

struct QuantAnalyzeResponse: Codable, Sendable {
    var symbol: String?
    var interval: String?
    var source: String?
    var prompt: String?
    var focus: String?
    var model: String?
    var reasoningLevel: String?
    var fast: Bool?
    var summary: String?
    var drawings: [ChartDrawing]?
    var structure: [String: JSONValue]?
    var proposal: QuantProposal?
    var llmUsed: Bool?
    var llmNotice: String?
    var llmCommentary: String?
    var autoTrade: AutoTradeResult?
    var paperOnly: Bool?

    enum CodingKeys: String, CodingKey {
        case symbol, interval, source, prompt, focus, model, fast, summary, drawings, structure, proposal
        case reasoningLevel = "reasoning_level"
        case llmUsed = "llm_used"
        case llmNotice = "llm_notice"
        case llmCommentary = "llm_commentary"
        case autoTrade = "auto_trade"
        case paperOnly = "paper_only"
    }
}

// MARK: - Paper Broker

struct BrokerPosition: Codable, Sendable, Identifiable, Equatable {
    var symbol: String
    var side: String
    var qty: Double
    var entryPrice: Double
    var markPrice: Double
    var unrealizedPnl: Double
    var unrealizedPnlPct: Double
    var stopLoss: Double?
    var takeProfit: Double?
    var trailingStopPct: Double?
    var openedAt: Int64?

    var id: String { symbol }

    enum CodingKeys: String, CodingKey {
        case symbol, side, qty
        case entryPrice = "entry_price"
        case markPrice = "mark_price"
        case unrealizedPnl = "unrealized_pnl"
        case unrealizedPnlPct = "unrealized_pnl_pct"
        case stopLoss = "stop_loss"
        case takeProfit = "take_profit"
        case trailingStopPct = "trailing_stop_pct"
        case openedAt = "opened_at"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.symbol = (try? c.decode(String.self, forKey: .symbol)) ?? "UNKNOWN"
        self.side = (try? c.decode(String.self, forKey: .side)) ?? "long"
        self.qty = (try? c.decode(Double.self, forKey: .qty)) ?? 0
        self.entryPrice = (try? c.decode(Double.self, forKey: .entryPrice)) ?? 0
        self.markPrice = (try? c.decode(Double.self, forKey: .markPrice)) ?? self.entryPrice
        self.unrealizedPnl = (try? c.decode(Double.self, forKey: .unrealizedPnl)) ?? 0
        self.unrealizedPnlPct = (try? c.decode(Double.self, forKey: .unrealizedPnlPct)) ?? 0
        self.stopLoss = try? c.decode(Double.self, forKey: .stopLoss)
        self.takeProfit = try? c.decode(Double.self, forKey: .takeProfit)
        self.trailingStopPct = try? c.decode(Double.self, forKey: .trailingStopPct)
        self.openedAt = try? c.decode(Int64.self, forKey: .openedAt)
    }
}

struct BrokerOrder: Codable, Sendable, Identifiable, Equatable {
    var orderId: String
    var symbol: String
    var side: String
    var orderType: String
    var qty: Double
    var limitPrice: Double?
    var stopPrice: Double?
    var stopLoss: Double?
    var takeProfit: Double?
    var status: String?
    var notes: String?
    var createdAt: Int64?

    var id: String { orderId }

    enum CodingKeys: String, CodingKey {
        case orderId = "order_id"
        case id
        case symbol, side, qty, status, notes
        case orderType = "order_type"
        case limitPrice = "limit_price"
        case stopPrice = "stop_price"
        case stopLoss = "stop_loss"
        case takeProfit = "take_profit"
        case createdAt = "created_at"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.orderId = (try? c.decode(String.self, forKey: .orderId))
            ?? (try? c.decode(String.self, forKey: .id))
            ?? UUID().uuidString
        self.symbol = (try? c.decode(String.self, forKey: .symbol)) ?? "UNKNOWN"
        self.side = (try? c.decode(String.self, forKey: .side)) ?? "long"
        self.orderType = (try? c.decode(String.self, forKey: .orderType)) ?? "limit"
        self.qty = (try? c.decode(Double.self, forKey: .qty)) ?? 0
        self.limitPrice = try? c.decode(Double.self, forKey: .limitPrice)
        self.stopPrice = try? c.decode(Double.self, forKey: .stopPrice)
        self.stopLoss = try? c.decode(Double.self, forKey: .stopLoss)
        self.takeProfit = try? c.decode(Double.self, forKey: .takeProfit)
        self.status = try? c.decode(String.self, forKey: .status)
        self.notes = try? c.decode(String.self, forKey: .notes)
        self.createdAt = try? c.decode(Int64.self, forKey: .createdAt)
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(orderId, forKey: .orderId)
        try c.encode(symbol, forKey: .symbol)
        try c.encode(side, forKey: .side)
        try c.encode(orderType, forKey: .orderType)
        try c.encode(qty, forKey: .qty)
        try c.encodeIfPresent(limitPrice, forKey: .limitPrice)
        try c.encodeIfPresent(stopPrice, forKey: .stopPrice)
        try c.encodeIfPresent(stopLoss, forKey: .stopLoss)
        try c.encodeIfPresent(takeProfit, forKey: .takeProfit)
        try c.encodeIfPresent(status, forKey: .status)
        try c.encodeIfPresent(notes, forKey: .notes)
        try c.encodeIfPresent(createdAt, forKey: .createdAt)
    }
}

struct BrokerClosedTrade: Codable, Sendable, Identifiable, Equatable {
    var symbol: String?
    var side: String?
    var qty: Double?
    var entryPrice: Double?
    var exitPrice: Double?
    var netPnl: Double?
    var reason: String?
    var closedAt: Int64?

    var id: String { "\(symbol ?? "")-\(closedAt ?? 0)-\(netPnl ?? 0)" }

    enum CodingKeys: String, CodingKey {
        case symbol, side, qty, reason
        case entryPrice = "entry_price"
        case exitPrice = "exit_price"
        case netPnl = "net_pnl"
        case closedAt = "closed_at"
    }
}

struct BrokerSnapshot: Codable, Sendable {
    var paperOnly: Bool?
    var initialEquity: Double?
    var cash: Double?
    var equity: Double?
    var realizedPnl: Double?
    var unrealizedPnl: Double?
    var peakEquity: Double?
    var drawdownPct: Double?
    var maxDrawdownPct: Double?
    var dailyRealizedPnl: Double?
    var closedTradeCount: Int?
    var winRate: Double?
    var openPositions: Int?
    var positions: [BrokerPosition]?
    var workingOrders: [BrokerOrder]?
    var closedTrades: [BrokerClosedTrade]?

    enum CodingKeys: String, CodingKey {
        case cash, equity, positions
        case paperOnly = "paper_only"
        case initialEquity = "initial_equity"
        case realizedPnl = "realized_pnl"
        case unrealizedPnl = "unrealized_pnl"
        case peakEquity = "peak_equity"
        case drawdownPct = "drawdown_pct"
        case maxDrawdownPct = "max_drawdown_pct"
        case dailyRealizedPnl = "daily_realized_pnl"
        case closedTradeCount = "closed_trade_count"
        case winRate = "win_rate"
        case openPositions = "open_positions"
        case workingOrders = "working_orders"
        case closedTrades = "closed_trades"
    }
}

struct PlaceOrderRequest: Codable, Sendable {
    var symbol: String
    var side: String
    var orderType: String
    var qty: Double
    var price: Double?
    var stopLoss: Double?
    var takeProfit: Double?
    var strategy: String?
    var reduceOnly: Bool

    enum CodingKeys: String, CodingKey {
        case symbol, side, qty, price, strategy
        case orderType = "order_type"
        case stopLoss = "stop_loss"
        case takeProfit = "take_profit"
        case reduceOnly = "reduce_only"
    }
}

struct UpdatePositionLevelsRequest: Codable, Sendable {
    var stopLoss: Double?
    var takeProfit: Double?
    var entryPrice: Double?

    enum CodingKeys: String, CodingKey {
        case stopLoss = "stop_loss"
        case takeProfit = "take_profit"
        case entryPrice = "entry_price"
    }
}

struct PositionMutationResponse: Codable, Sendable {
    var position: BrokerPosition?
    var snapshot: BrokerSnapshot?
}

struct RiskStatusResponse: Codable, Sendable {
    var emergencyPaused: Bool?
    var reason: String?

    enum CodingKeys: String, CodingKey {
        case emergencyPaused = "emergency_paused"
        case reason
    }
}

// MARK: - Swarm, Skills, Protections

struct SwarmPreset: Codable, Sendable, Identifiable, Equatable {
    var id: String
    var name: String
    var description: String?
    var agentCount: Int?

    enum CodingKeys: String, CodingKey {
        case id, name, description
        case agentCount = "agent_count"
        case count
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.id = (try? c.decode(String.self, forKey: .id)) ?? UUID().uuidString
        self.name = (try? c.decode(String.self, forKey: .name)) ?? self.id
        self.description = try? c.decode(String.self, forKey: .description)
        self.agentCount = (try? c.decode(Int.self, forKey: .agentCount))
            ?? (try? c.decode(Int.self, forKey: .count))
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(id, forKey: .id)
        try c.encode(name, forKey: .name)
        try c.encodeIfPresent(description, forKey: .description)
        try c.encodeIfPresent(agentCount, forKey: .agentCount)
    }
}

struct SwarmPresetsResponse: Codable, Sendable {
    var presets: [SwarmPreset]?
}

struct SwarmAgent: Codable, Sendable, Identifiable, Equatable {
    var id: String
    var name: String
    var role: String?
    var persona: String?
    var status: String?
    var weight: Double?
    var lastVote: String?

    enum CodingKeys: String, CodingKey {
        case id, name, role, persona, status, weight
        case lastVote = "last_vote"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.id = (try? c.decode(String.self, forKey: .id)) ?? UUID().uuidString
        self.name = (try? c.decode(String.self, forKey: .name)) ?? "Agent"
        self.role = try? c.decode(String.self, forKey: .role)
        self.persona = try? c.decode(String.self, forKey: .persona)
        self.status = try? c.decode(String.self, forKey: .status)
        self.weight = try? c.decode(Double.self, forKey: .weight)
        self.lastVote = try? c.decode(String.self, forKey: .lastVote)
    }
}

struct SwarmStateResponse: Codable, Sendable {
    var presetId: String?
    var paused: Bool?
    var totalAgents: Int?
    var activeAgents: Int?
    var agents: [SwarmAgent]?
    var presets: [SwarmPreset]?

    enum CodingKeys: String, CodingKey {
        case paused, agents, presets
        case presetId = "preset_id"
        case totalAgents = "total_agents"
        case activeAgents = "active_agents"
    }
}

struct SkillPack: Codable, Sendable, Identifiable, Equatable {
    var id: String
    var name: String
    var description: String?
    var category: String?
    var enabled: Bool
    var pruned: Bool
    var pruneReason: String?
    var liveTrades: Int?
    var liveWinRate: Double?
    var oosSharpe2x: Double?

    enum CodingKeys: String, CodingKey {
        case id
        case skillId = "skill_id"
        case name, description, category, enabled, pruned
        case pruneReason = "prune_reason"
        case liveTrades = "live_trades"
        case liveWinRate = "live_win_rate"
        case oosSharpe2x = "oos_sharpe_2x"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.id = (try? c.decode(String.self, forKey: .id))
            ?? (try? c.decode(String.self, forKey: .skillId))
            ?? UUID().uuidString
        self.name = (try? c.decode(String.self, forKey: .name)) ?? self.id
        self.description = try? c.decode(String.self, forKey: .description)
        self.category = try? c.decode(String.self, forKey: .category)
        self.enabled = (try? c.decode(Bool.self, forKey: .enabled)) ?? true
        self.pruned = (try? c.decode(Bool.self, forKey: .pruned)) ?? false
        self.pruneReason = try? c.decode(String.self, forKey: .pruneReason)
        self.liveTrades = try? c.decode(Int.self, forKey: .liveTrades)
        self.liveWinRate = try? c.decode(Double.self, forKey: .liveWinRate)
        self.oosSharpe2x = try? c.decode(Double.self, forKey: .oosSharpe2x)
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(id, forKey: .id)
        try c.encode(name, forKey: .name)
        try c.encodeIfPresent(description, forKey: .description)
        try c.encodeIfPresent(category, forKey: .category)
        try c.encode(enabled, forKey: .enabled)
        try c.encode(pruned, forKey: .pruned)
        try c.encodeIfPresent(pruneReason, forKey: .pruneReason)
        try c.encodeIfPresent(liveTrades, forKey: .liveTrades)
        try c.encodeIfPresent(liveWinRate, forKey: .liveWinRate)
        try c.encodeIfPresent(oosSharpe2x, forKey: .oosSharpe2x)
    }
}

struct SkillsResponse: Codable, Sendable {
    var skills: [SkillPack]?
    var prunedAgents: [String]?
    var paperOnly: Bool?

    enum CodingKeys: String, CodingKey {
        case skills
        case prunedAgents = "pruned_agents"
        case paperOnly = "paper_only"
    }
}

struct ProtectionLock: Codable, Sendable, Identifiable, Equatable {
    var scope: String
    var reason: String?
    var remainingSec: Int?

    var id: String { "\(scope)-\(reason ?? "")" }

    enum CodingKeys: String, CodingKey {
        case scope, reason
        case remainingSec = "remaining_sec"
    }
}

struct ProtectionsStatus: Codable, Sendable {
    var blocked: Bool?
    var activeLocks: [ProtectionLock]?
    var config: [String: JSONValue]?

    enum CodingKeys: String, CodingKey {
        case blocked, config
        case activeLocks = "active_locks"
    }
}

// MARK: - Live WebSocket Events

struct LiveWSMessage: Codable, Sendable {
    var event: String?
    var source: String?
    var symbol: String?
    var interval: String?
    var isClosed: Bool?
    var latencyMs: Double?
    var candles: [Candle]?
    var candle: Candle?
    var price: Double?

    enum CodingKeys: String, CodingKey {
        case event, source, symbol, interval, candles, candle, price
        case isClosed = "is_closed"
        case latencyMs = "latency_ms"
    }
}

enum LiveStreamEvent: Sendable {
    case connected(candles: [Candle], source: String?, latencyMs: Double?)
    case liveCandle(candle: Candle, isClosed: Bool, latencyMs: Double?)
    case disconnected(reason: String)
}
