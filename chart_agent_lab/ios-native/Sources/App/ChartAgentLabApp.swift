import Observation
import SwiftUI

enum AppTab: Hashable, Sendable {
    case chart
    case quant
    case orders
    case swarm
    case settings
}

@MainActor
@Observable
final class AppStore {
    static let symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "AAPL", "SPY", "XAUUSD"]
    static let intervals = ["1m", "5m", "15m", "1h", "4h", "1d"]

    // Navigation & Connection
    var selectedTab: AppTab = .chart
    var config: LabBackendConfig = LabBackendConfig.loadFromDefaults()
    var connectionOnline: Bool = false
    var serverVersion: String?
    var lastLatencyMs: Int?
    var wsConnected: Bool = false
    var emergencyPaused: Bool = false

    // Chart State
    var symbol: String = "BTCUSDT"
    var interval: String = "5m"
    var candles: [Candle] = []
    var candleSource: String = "auto"
    var pacStructure: PACStructureResponse?
    var pacDrawings: [ChartDrawing] = []
    var overlayDrawings: [ChartDrawing] = []
    var drawingHistory: [[ChartDrawing]] = []
    var showPAC: Bool = true
    var chartLoading: Bool = false

    // Quant State
    var quantModel: String = "auto"
    var reasoningLevel: String = "medium"
    var fastMode: Bool = false
    var autoTradePaper: Bool = false
    var quantPrompt: String = ""
    var quantLoading: Bool = false
    var quantResponse: QuantAnalyzeResponse?
    var quantError: String?
    private var lastAutoTradeAt: [String: Date] = [:]

    // Broker State
    var broker: BrokerSnapshot?
    var brokerLoading: Bool = false

    // Swarm, Skills & Protections
    var swarmState: SwarmStateResponse?
    var swarmPresets: [SwarmPreset] = []
    var skills: [SkillPack] = []
    var protections: ProtectionsStatus?

    // UI Feedback
    var toastMessage: String?
    var toastIsError: Bool = false
    private var toastTask: Task<Void, Never>?

    let api = LabAPIClient()
    private var wsTask: Task<Void, Never>?

    var activePosition: BrokerPosition? {
        broker?.positions?.first(where: { $0.symbol.uppercased() == symbol.uppercased() })
    }

    var latestPrice: Double? {
        candles.last?.close ?? activePosition?.markPrice ?? pacStructure?.price
    }

    var displayedDrawings: [ChartDrawing] {
        var combined: [ChartDrawing] = []
        if showPAC {
            combined.append(contentsOf: pacDrawings)
        }
        combined.append(contentsOf: overlayDrawings)
        return combined
    }

    // MARK: - Lifecycle

    func bootstrap() async {
        await testConnection(silent: true)
        await refreshChartData()
        await refreshBroker()
        await refreshSwarmAndSkills()
        restartLiveStream()
    }

    func saveConfigAndReconnect(baseURL: String, bearerToken: String) async {
        config = LabBackendConfig(baseURL: baseURL, bearerToken: bearerToken)
        config.saveToDefaults()
        await testConnection(silent: false)
        await refreshChartData()
        await refreshBroker()
        await refreshSwarmAndSkills()
        restartLiveStream()
    }

    func selectMarket(symbol newSymbol: String? = nil, interval newInterval: String? = nil) async {
        if let newSymbol, newSymbol != symbol {
            symbol = newSymbol
            overlayDrawings = []
            drawingHistory = []
            quantResponse = nil
        }
        if let newInterval, newInterval != interval {
            interval = newInterval
            overlayDrawings = []
            drawingHistory = []
        }
        LabHaptics.selection()
        await refreshChartData()
        restartLiveStream()
    }

    // MARK: - Health

    func testConnection(silent: Bool = false) async {
        do {
            let (health, latency) = try await api.health(config: config)
            connectionOnline = (health.status == "ok")
            serverVersion = health.version
            lastLatencyMs = latency
            emergencyPaused = health.emergencyPaused ?? false
            if !silent {
                showToast("Connected · v\(health.version ?? "10") · \(latency) ms", isError: false)
                LabHaptics.notify(.success)
            }
        } catch {
            connectionOnline = false
            lastLatencyMs = nil
            if !silent {
                showToast(error.localizedDescription, isError: true)
                LabHaptics.notify(.error)
            }
        }
    }

    // MARK: - Chart & PAC

    func refreshChartData() async {
        chartLoading = true
        defer { chartLoading = false }
        let sym = symbol
        let iv = interval
        async let cReq = api.candles(config: config, symbol: sym, interval: iv, limit: 200)
        async let pReq = api.pacStructure(config: config, symbol: sym, interval: iv, limit: 200, source: "auto")
        do {
            let (cResp, pResp) = try await (cReq, pReq)
            if sym == symbol && iv == interval {
                candles = cResp.candles ?? []
                candleSource = cResp.source ?? "auto"
                pacStructure = pResp
                pacDrawings = pResp.drawings ?? []
                connectionOnline = true
            }
        } catch {
            showToast("Chart load failed: \(error.localizedDescription)", isError: true)
        }
    }

    func undoDrawing() {
        guard let previous = drawingHistory.popLast() else {
            if !overlayDrawings.isEmpty {
                overlayDrawings = []
                LabHaptics.impact(.light)
            }
            return
        }
        overlayDrawings = previous
        LabHaptics.impact(.light)
    }

    func applyQuantDrawingsToChart(_ drawings: [ChartDrawing]) {
        guard !drawings.isEmpty else { return }
        drawingHistory.append(overlayDrawings)
        overlayDrawings = drawings
        selectedTab = .chart
        LabHaptics.impact(.medium)
    }

    // MARK: - WebSocket Live Stream

    func restartLiveStream() {
        wsTask?.cancel()
        let sym = symbol
        let iv = interval
        let cfg = config
        let client = api

        wsTask = Task { @MainActor [weak self] in
            guard let self else { return }
            let stream = client.streamLive(config: cfg, symbol: sym, interval: iv)
            for await event in stream {
                if Task.isCancelled { break }
                switch event {
                case .connected(let hist, let src, _):
                    self.wsConnected = true
                    self.connectionOnline = true
                    if !hist.isEmpty {
                        self.candles = hist
                    }
                    if let src {
                        self.candleSource = src
                    }
                case .liveCandle(let candle, let isClosed, _):
                    self.wsConnected = true
                    self.upsertCandle(candle)
                    if isClosed {
                        await self.handleClosedCandle()
                    }
                case .disconnected:
                    self.wsConnected = false
                }
            }
            self.wsConnected = false
        }
    }

    private func upsertCandle(_ candle: Candle) {
        if let lastIndex = candles.indices.last {
            if candles[lastIndex].openTime == candle.openTime {
                candles[lastIndex] = candle
            } else if candle.openTime > candles[lastIndex].openTime {
                candles.append(candle)
                if candles.count > 260 {
                    candles.removeFirst(candles.count - 260)
                }
            }
        } else {
            candles = [candle]
        }
    }

    private func handleClosedCandle() async {
        // Refresh PAC structure and paper broker marks on closed bar
        if let pac = try? await api.pacStructure(config: config, symbol: symbol, interval: interval, limit: 200, source: "auto") {
            pacStructure = pac
            pacDrawings = pac.drawings ?? []
        }
        await refreshBroker()

        // Opt-in paper-only Auto-Trade (15s per-symbol throttle client-side; backend also enforces 10s + risk gates)
        guard autoTradePaper else { return }
        if let last = lastAutoTradeAt[symbol], Date().timeIntervalSince(last) < 15 {
            return
        }
        lastAutoTradeAt[symbol] = Date()
        await runQuantAnalyze(
            prompt: "Live closed-candle scan: evaluate 5-factor confluence and risk gates.",
            autoExecute: true,
            silentIfSkipped: true
        )
    }

    // MARK: - Quant Analyze

    func runQuantAnalyze(prompt: String? = nil, autoExecute: Bool = false, silentIfSkipped: Bool = false) async {
        let trimmed = (prompt ?? quantPrompt).trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        quantLoading = true
        quantError = nil
        defer { quantLoading = false }

        let req = QuantAnalyzeRequest(
            symbol: symbol,
            interval: interval,
            prompt: trimmed,
            model: quantModel,
            reasoningLevel: reasoningLevel,
            fast: autoExecute ? true : fastMode,
            autoExecute: autoExecute,
            limit: 200,
            source: "auto"
        )
        do {
            let resp = try await api.analyzeQuant(config: config, request: req)
            quantResponse = resp
            if let drawings = resp.drawings, !drawings.isEmpty {
                drawingHistory.append(overlayDrawings)
                overlayDrawings = drawings
            }
            if autoExecute {
                if resp.autoTrade?.executed == true {
                    showToast("Auto-Trade paper order placed on \(symbol)", isError: false)
                    LabHaptics.notify(.success)
                    await refreshBroker()
                } else if !silentIfSkipped, let reason = resp.autoTrade?.reason {
                    showToast("Auto-Trade skipped: \(reason)", isError: false)
                }
            } else {
                LabHaptics.impact(.light)
            }
        } catch {
            quantError = error.localizedDescription
            if !silentIfSkipped {
                showToast(error.localizedDescription, isError: true)
            }
        }
    }

    func confirmQuantProposal(_ proposal: QuantProposal) async -> Bool {
        guard proposal.passedGate == true else {
            quantError = "Blocked by confluence/risk gate — review reasons before placing."
            LabHaptics.notify(.warning)
            return false
        }
        guard let qty = proposal.qty, qty > 0 else {
            quantError = "Proposal has zero calculated quantity."
            return false
        }
        let req = PlaceOrderRequest(
            symbol: proposal.symbol ?? symbol,
            side: proposal.side ?? "long",
            orderType: "market",
            qty: qty,
            price: proposal.entry,
            stopLoss: proposal.stopLoss,
            takeProfit: proposal.takeProfit,
            strategy: "quant_confirm:ios",
            reduceOnly: false
        )
        do {
            try await api.placeOrder(config: config, request: req)
            showToast("Paper \(req.side.uppercased()) \(req.symbol) submitted", isError: false)
            LabHaptics.notify(.success)
            await refreshBroker()
            return true
        } catch {
            quantError = error.localizedDescription
            showToast(error.localizedDescription, isError: true)
            LabHaptics.notify(.error)
            return false
        }
    }

    // MARK: - Paper Broker Actions

    func refreshBroker() async {
        brokerLoading = true
        defer { brokerLoading = false }
        do {
            async let bReq = api.brokerState(config: config)
            async let rReq = api.riskStatus(config: config)
            let (bSnap, rStat) = try await (bReq, rReq)
            broker = bSnap
            emergencyPaused = rStat.emergencyPaused ?? emergencyPaused
        } catch {
            // Keep stale snapshot visible; don't spam toasts during WS ticks
        }
    }

    func placeQuickOrder(side: String, qty: Double, stopLoss: Double?, takeProfit: Double?) async {
        let req = PlaceOrderRequest(
            symbol: symbol,
            side: side,
            orderType: (stopLoss != nil || takeProfit != nil) ? "bracket" : "market",
            qty: qty,
            price: latestPrice,
            stopLoss: stopLoss,
            takeProfit: takeProfit,
            strategy: "ios_quick_ticket",
            reduceOnly: false
        )
        do {
            try await api.placeOrder(config: config, request: req)
            showToast("Paper \(side.uppercased()) \(symbol) sent", isError: false)
            LabHaptics.notify(.success)
            await refreshBroker()
        } catch {
            showToast(error.localizedDescription, isError: true)
            LabHaptics.notify(.error)
        }
    }

    func updatePositionLevels(symbol sym: String, stopLoss: Double?, takeProfit: Double?) async {
        do {
            let res = try await api.updatePositionLevels(
                config: config,
                symbol: sym,
                stopLoss: stopLoss,
                takeProfit: takeProfit
            )
            if let snap = res.snapshot {
                broker = snap
            } else {
                await refreshBroker()
            }
            LabHaptics.impact(.medium)
            if let stopLoss {
                showToast("Updated \(sym) SL → \(LabFormat.price(stopLoss))", isError: false)
            } else if let takeProfit {
                showToast("Updated \(sym) TP → \(LabFormat.price(takeProfit))", isError: false)
            }
        } catch {
            showToast(error.localizedDescription, isError: true)
            LabHaptics.notify(.error)
        }
    }

    func closePosition(symbol sym: String) async {
        do {
            try await api.closePosition(config: config, symbol: sym)
            showToast("Closed paper \(sym)", isError: false)
            LabHaptics.notify(.success)
            await refreshBroker()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    func reversePosition(symbol sym: String) async {
        do {
            try await api.reversePosition(config: config, symbol: sym)
            showToast("Reversed paper \(sym)", isError: false)
            LabHaptics.notify(.success)
            await refreshBroker()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    func cancelOrder(orderId: String) async {
        do {
            try await api.cancelOrder(config: config, orderId: orderId)
            showToast("Cancelled order", isError: false)
            LabHaptics.impact(.light)
            await refreshBroker()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    func flattenAll() async {
        do {
            try await api.killSwitch(config: config, flatten: true)
            emergencyPaused = true
            showToast("Emergency pause active · all paper positions flattened", isError: false)
            LabHaptics.notify(.warning)
            await refreshBroker()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    func resumeTrading() async {
        do {
            try await api.resumeTrading(config: config)
            emergencyPaused = false
            showToast("Paper trading resumed", isError: false)
            LabHaptics.notify(.success)
            await refreshBroker()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    // MARK: - Swarm, Skills & Protections

    func refreshSwarmAndSkills() async {
        do {
            async let st = api.swarmState(config: config)
            async let pr = api.swarmPresets(config: config)
            async let sk = api.listSkills(config: config)
            async let pt = api.protections(config: config)
            let (stateResp, presetsResp, skillsResp, protResp) = try await (st, pr, sk, pt)
            swarmState = stateResp
            swarmPresets = presetsResp.presets ?? stateResp.presets ?? []
            skills = skillsResp.skills ?? []
            protections = protResp
        } catch {
            // Keep existing cached view state
        }
    }

    func selectSwarmPreset(_ presetId: String) async {
        do {
            swarmState = try await api.setSwarmPreset(config: config, presetId: presetId)
            showToast("Swarm preset updated", isError: false)
            LabHaptics.selection()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    func toggleSwarmPaused(_ paused: Bool) async {
        do {
            swarmState = try await api.setSwarmPaused(config: config, paused: paused)
            LabHaptics.impact(.light)
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    func toggleSkill(_ skill: SkillPack, enabled: Bool) async {
        do {
            let res = try await api.toggleSkill(config: config, skillId: skill.id, enabled: enabled)
            if let list = res.skills {
                skills = list
            }
            LabHaptics.selection()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    func resetProtections() async {
        do {
            protections = try await api.resetProtections(config: config)
            showToast("Protection locks reset", isError: false)
            LabHaptics.notify(.success)
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    // MARK: - Toast

    func showToast(_ message: String, isError: Bool) {
        toastTask?.cancel()
        toastMessage = message
        toastIsError = isError
        toastTask = Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: 3_200_000_000)
            guard !Task.isCancelled else { return }
            self?.toastMessage = nil
        }
    }
}

// MARK: - Root App Entry

@main
struct ChartAgentLabApp: App {
    @State private var store = AppStore()

    var body: some Scene {
        WindowGroup {
            RootTabView(store: store)
                .preferredColorScheme(.dark)
                .tint(LabColors.bullish)
                .task {
                    await store.bootstrap()
                }
        }
    }
}

struct RootTabView: View {
    @Bindable var store: AppStore

    var body: some View {
        ZStack(alignment: .top) {
            TabView(selection: $store.selectedTab) {
                ChartTabView(store: store)
                    .tabItem {
                        Label("Chart", systemImage: "chart.xyaxis.line")
                    }
                    .tag(AppTab.chart)

                QuantTabView(store: store)
                    .tabItem {
                        Label("Quant", systemImage: "sparkles")
                    }
                    .tag(AppTab.quant)

                OrdersTabView(store: store)
                    .tabItem {
                        Label("Orders", systemImage: "list.bullet.rectangle.portrait")
                    }
                    .tag(AppTab.orders)

                SwarmTabView(store: store)
                    .tabItem {
                        Label("Swarm", systemImage: "hexagon.fill")
                    }
                    .tag(AppTab.swarm)

                SettingsTabView(store: store)
                    .tabItem {
                        Label("Settings", systemImage: "slider.horizontal.3")
                    }
                    .tag(AppTab.settings)
            }

            if let toast = store.toastMessage {
                ToastBanner(message: toast, isError: store.toastIsError)
                    .padding(.top, 8)
                    .padding(.horizontal, 16)
                    .transition(.move(edge: .top).combined(with: .opacity))
                    .zIndex(50)
            }
        }
        .animation(.spring(duration: 0.28), value: store.toastMessage)
    }
}

private struct ToastBanner: View {
    let message: String
    let isError: Bool

    var body: some View {
        HStack(spacing: 8) {
            Image(systemName: isError ? "exclamationmark.triangle.fill" : "checkmark.circle.fill")
                .foregroundStyle(isError ? LabColors.bearish : LabColors.bullish)
            Text(message)
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(LabColors.textPrimary)
                .lineLimit(2)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
        .liquidGlassCapsule(interactive: false, tint: isError ? LabColors.bearish : LabColors.bullish)
    }
}
