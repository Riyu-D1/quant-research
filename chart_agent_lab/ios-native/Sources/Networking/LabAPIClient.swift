import Foundation

enum LabAPIError: LocalizedError, Sendable {
    case invalidURL(String)
    case httpError(status: Int, detail: String)
    case network(String)
    case decoding(String)

    var errorDescription: String? {
        switch self {
        case .invalidURL(let raw):
            return "Invalid backend URL: \(raw)"
        case .httpError(let status, let detail):
            return "HTTP \(status): \(detail)"
        case .network(let msg):
            return msg
        case .decoding(let msg):
            return "Response decode error: \(msg)"
        }
    }
}

struct LabBackendConfig: Sendable, Equatable {
    var baseURL: String
    var bearerToken: String

    static let defaultBaseURL = "http://192.168.1.100:8765"
    static let baseURLKey = "chart_agent_lab.backend_url"
    static let tokenKey = "chart_agent_lab.bearer_token"

    var normalizedBaseURL: String {
        var trimmed = baseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        while trimmed.hasSuffix("/") {
            trimmed.removeLast()
        }
        return trimmed.isEmpty ? Self.defaultBaseURL : trimmed
    }

    var webSocketBaseURL: String {
        let http = normalizedBaseURL
        if http.lowercased().hasPrefix("https://") {
            return "wss://" + http.dropFirst("https://".count)
        } else if http.lowercased().hasPrefix("http://") {
            return "ws://" + http.dropFirst("http://".count)
        }
        return "ws://" + http
    }

    static func loadFromDefaults() -> LabBackendConfig {
        let defaults = UserDefaults.standard
        let url = defaults.string(forKey: baseURLKey) ?? defaultBaseURL
        let token = defaults.string(forKey: tokenKey) ?? ""
        return LabBackendConfig(baseURL: url, bearerToken: token)
    }

    func saveToDefaults() {
        let defaults = UserDefaults.standard
        defaults.set(normalizedBaseURL, forKey: Self.baseURLKey)
        defaults.set(bearerToken, forKey: Self.tokenKey)
    }
}

/// Pure Foundation async/await client for Chart Agent Lab v10.0.0 (paper-trading only).
final class LabAPIClient: Sendable {
    private let session: URLSession
    private let decoder: JSONDecoder
    private let encoder: JSONEncoder

    init() {
        let cfg = URLSessionConfiguration.default
        cfg.timeoutIntervalForRequest = 15
        cfg.timeoutIntervalForResource = 30
        cfg.waitsForConnectivity = false
        self.session = URLSession(configuration: cfg)
        self.decoder = JSONDecoder()
        self.encoder = JSONEncoder()
    }

    private func makeURL(config: LabBackendConfig, path: String, query: [URLQueryItem] = []) throws -> URL {
        let base = config.normalizedBaseURL
        guard var components = URLComponents(string: base + path) else {
            throw LabAPIError.invalidURL(base + path)
        }
        if !query.isEmpty {
            components.queryItems = query
        }
        guard let url = components.url else {
            throw LabAPIError.invalidURL(base + path)
        }
        return url
    }

    private func makeRequest(
        config: LabBackendConfig,
        path: String,
        method: String = "GET",
        query: [URLQueryItem] = [],
        bodyData: Data? = nil
    ) throws -> URLRequest {
        let url = try makeURL(config: config, path: path, query: query)
        var req = URLRequest(url: url)
        req.httpMethod = method
        req.setValue("application/json", forHTTPHeaderField: "Accept")
        if let bodyData {
            req.httpBody = bodyData
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        let token = config.bearerToken.trimmingCharacters(in: .whitespacesAndNewlines)
        if !token.isEmpty {
            req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        return req
    }

    private func extractDetail(from data: Data) -> String {
        if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let detail = obj["detail"] as? String, !detail.isEmpty {
            return detail
        }
        let text = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return text.isEmpty ? "Unexpected server response" : String(text.prefix(240))
    }

    private func perform<T: Decodable & Sendable>(
        config: LabBackendConfig,
        path: String,
        method: String = "GET",
        query: [URLQueryItem] = [],
        bodyData: Data? = nil
    ) async throws -> T {
        let req = try makeRequest(config: config, path: path, method: method, query: query, bodyData: bodyData)
        let (data, response): (Data, URLResponse)
        do {
            (data, response) = try await session.data(for: req)
        } catch {
            throw LabAPIError.network(error.localizedDescription)
        }
        guard let http = response as? HTTPURLResponse else {
            throw LabAPIError.network("Non-HTTP response received")
        }
        guard (200...299).contains(http.statusCode) else {
            throw LabAPIError.httpError(status: http.statusCode, detail: extractDetail(from: data))
        }
        do {
            return try decoder.decode(T.self, from: data)
        } catch {
            throw LabAPIError.decoding(error.localizedDescription)
        }
    }

    private func performVoid(
        config: LabBackendConfig,
        path: String,
        method: String = "POST",
        bodyData: Data? = nil
    ) async throws {
        let req = try makeRequest(config: config, path: path, method: method, bodyData: bodyData)
        let (data, response): (Data, URLResponse)
        do {
            (data, response) = try await session.data(for: req)
        } catch {
            throw LabAPIError.network(error.localizedDescription)
        }
        guard let http = response as? HTTPURLResponse else {
            throw LabAPIError.network("Non-HTTP response received")
        }
        guard (200...299).contains(http.statusCode) else {
            throw LabAPIError.httpError(status: http.statusCode, detail: extractDetail(from: data))
        }
    }

    // MARK: - Health & Market Data

    func health(config: LabBackendConfig) async throws -> (HealthResponse, Int) {
        let start = Date()
        let resp: HealthResponse = try await perform(config: config, path: "/api/health")
        let latencyMs = Int(Date().timeIntervalSince(start) * 1000)
        return (resp, max(0, latencyMs))
    }

    func candles(
        config: LabBackendConfig,
        symbol: String,
        interval: String,
        limit: Int = 200
    ) async throws -> CandlesResponse {
        try await perform(
            config: config,
            path: "/api/candles",
            query: [
                URLQueryItem(name: "symbol", value: symbol),
                URLQueryItem(name: "interval", value: interval),
                URLQueryItem(name: "limit", value: String(limit)),
            ]
        )
    }

    func pacStructure(
        config: LabBackendConfig,
        symbol: String,
        interval: String,
        limit: Int = 200,
        source: String = "auto"
    ) async throws -> PACStructureResponse {
        try await perform(
            config: config,
            path: "/api/pac/structure",
            query: [
                URLQueryItem(name: "symbol", value: symbol),
                URLQueryItem(name: "interval", value: interval),
                URLQueryItem(name: "limit", value: String(limit)),
                URLQueryItem(name: "source", value: source),
            ]
        )
    }

    // MARK: - Quant Analyze (Vela-style)

    func analyzeQuant(
        config: LabBackendConfig,
        request: QuantAnalyzeRequest
    ) async throws -> QuantAnalyzeResponse {
        let body = try encoder.encode(request)
        return try await perform(config: config, path: "/api/quant/analyze", method: "POST", bodyData: body)
    }

    // MARK: - Paper Broker & Risk

    func brokerState(config: LabBackendConfig) async throws -> BrokerSnapshot {
        try await perform(config: config, path: "/api/broker/state")
    }

    func placeOrder(config: LabBackendConfig, request: PlaceOrderRequest) async throws {
        let body = try encoder.encode(request)
        try await performVoid(config: config, path: "/api/broker/orders", method: "POST", bodyData: body)
    }

    func cancelOrder(config: LabBackendConfig, orderId: String) async throws {
        let safe = orderId.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? orderId
        try await performVoid(config: config, path: "/api/broker/orders/\(safe)", method: "DELETE")
    }

    func updatePositionLevels(
        config: LabBackendConfig,
        symbol: String,
        stopLoss: Double? = nil,
        takeProfit: Double? = nil,
        entryPrice: Double? = nil
    ) async throws -> PositionMutationResponse {
        let safe = symbol.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? symbol
        let body = try encoder.encode(
            UpdatePositionLevelsRequest(stopLoss: stopLoss, takeProfit: takeProfit, entryPrice: entryPrice)
        )
        return try await perform(
            config: config,
            path: "/api/broker/positions/\(safe)",
            method: "PATCH",
            bodyData: body
        )
    }

    func closePosition(config: LabBackendConfig, symbol: String, fraction: Double = 1.0) async throws {
        let safe = symbol.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? symbol
        let body = try JSONSerialization.data(withJSONObject: ["fraction": fraction])
        try await performVoid(config: config, path: "/api/broker/positions/\(safe)/close", method: "POST", bodyData: body)
    }

    func reversePosition(config: LabBackendConfig, symbol: String) async throws {
        let safe = symbol.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? symbol
        try await performVoid(config: config, path: "/api/broker/positions/\(safe)/reverse", method: "POST", bodyData: Data("{}".utf8))
    }

    func killSwitch(config: LabBackendConfig, flatten: Bool = true) async throws {
        let body = try JSONSerialization.data(withJSONObject: [
            "flatten": flatten,
            "reason": "iOS manual emergency flatten",
        ])
        try await performVoid(config: config, path: "/api/risk/kill-switch", method: "POST", bodyData: body)
    }

    func resumeTrading(config: LabBackendConfig) async throws {
        try await performVoid(config: config, path: "/api/risk/resume", method: "POST", bodyData: Data("{}".utf8))
    }

    func riskStatus(config: LabBackendConfig) async throws -> RiskStatusResponse {
        try await perform(config: config, path: "/api/risk/status")
    }

    // MARK: - Swarm, Skills, Protections

    func swarmState(config: LabBackendConfig) async throws -> SwarmStateResponse {
        try await perform(config: config, path: "/api/swarm/state")
    }

    func swarmPresets(config: LabBackendConfig) async throws -> SwarmPresetsResponse {
        try await perform(config: config, path: "/api/swarm/presets")
    }

    func setSwarmPreset(config: LabBackendConfig, presetId: String) async throws -> SwarmStateResponse {
        let body = try JSONSerialization.data(withJSONObject: ["preset_id": presetId])
        return try await perform(config: config, path: "/api/swarm/preset", method: "POST", bodyData: body)
    }

    func setSwarmPaused(config: LabBackendConfig, paused: Bool) async throws -> SwarmStateResponse {
        let body = try JSONSerialization.data(withJSONObject: ["paused": paused])
        return try await perform(config: config, path: "/api/swarm/pause", method: "POST", bodyData: body)
    }

    func listSkills(config: LabBackendConfig) async throws -> SkillsResponse {
        try await perform(config: config, path: "/api/skills")
    }

    func toggleSkill(config: LabBackendConfig, skillId: String, enabled: Bool) async throws -> SkillsResponse {
        let safe = skillId.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? skillId
        let body = try JSONSerialization.data(withJSONObject: ["enabled": enabled])
        return try await perform(config: config, path: "/api/skills/\(safe)/toggle", method: "POST", bodyData: body)
    }

    func protections(config: LabBackendConfig) async throws -> ProtectionsStatus {
        try await perform(config: config, path: "/api/protections")
    }

    func resetProtections(config: LabBackendConfig) async throws -> ProtectionsStatus {
        try await perform(config: config, path: "/api/protections/reset", method: "POST", bodyData: Data("{}".utf8))
    }

    // MARK: - /ws/live Streamer with Auto-Reconnect

    func streamLive(
        config: LabBackendConfig,
        symbol: String,
        interval: String
    ) -> AsyncStream<LiveStreamEvent> {
        let wsBase = config.webSocketBaseURL
        let token = config.bearerToken.trimmingCharacters(in: .whitespacesAndNewlines)
        let decoder = self.decoder

        return AsyncStream { continuation in
            let task = Task.detached(priority: .utility) {
                let wsSession = URLSession(configuration: .default)
                var retryDelayNs: UInt64 = 1_500_000_000

                while !Task.isCancelled {
                    guard var comps = URLComponents(string: "\(wsBase)/ws/live") else {
                        continuation.yield(.disconnected(reason: "Invalid WebSocket URL"))
                        break
                    }
                    var items = [
                        URLQueryItem(name: "symbol", value: symbol),
                        URLQueryItem(name: "interval", value: interval),
                    ]
                    if !token.isEmpty {
                        items.append(URLQueryItem(name: "token", value: token))
                    }
                    comps.queryItems = items
                    guard let url = comps.url else {
                        continuation.yield(.disconnected(reason: "Malformed WebSocket URL"))
                        break
                    }

                    var request = URLRequest(url: url)
                    if !token.isEmpty {
                        request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
                    }

                    let wsTask = wsSession.webSocketTask(with: request)
                    wsTask.resume()
                    var receivedAny = false

                    while !Task.isCancelled {
                        do {
                            let message = try await wsTask.receive()
                            receivedAny = true
                            retryDelayNs = 1_500_000_000

                            let data: Data?
                            switch message {
                            case .string(let s): data = s.data(using: .utf8)
                            case .data(let d): data = d
                            @unknown default: data = nil
                            }
                            guard let data,
                                  let decoded = try? decoder.decode(LiveWSMessage.self, from: data) else {
                                continue
                            }
                            if decoded.event == "connected", let hist = decoded.candles, !hist.isEmpty {
                                continuation.yield(.connected(candles: hist, source: decoded.source, latencyMs: decoded.latencyMs))
                            } else if let c = decoded.candle {
                                let closed = decoded.event == "closed_candle" || (decoded.isClosed ?? false)
                                continuation.yield(.liveCandle(candle: c, isClosed: closed, latencyMs: decoded.latencyMs))
                            }
                        } catch {
                            wsTask.cancel(with: .goingAway, reason: nil)
                            if !Task.isCancelled {
                                continuation.yield(.disconnected(reason: error.localizedDescription))
                            }
                            break
                        }
                    }

                    if Task.isCancelled {
                        wsTask.cancel(with: .goingAway, reason: nil)
                        break
                    }
                    try? await Task.sleep(nanoseconds: retryDelayNs)
                    if !receivedAny {
                        retryDelayNs = min(retryDelayNs * 2, 12_000_000_000)
                    }
                }
                wsSession.finishTasksAndInvalidate()
                continuation.finish()
            }

            continuation.onTermination = { _ in
                task.cancel()
            }
        }
    }
}
