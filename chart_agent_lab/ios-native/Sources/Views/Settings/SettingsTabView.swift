import SwiftUI

struct SettingsTabView: View {
    @Bindable var store: AppStore

    @State private var urlDraft: String = ""
    @State private var tokenDraft: String = ""
    @State private var testing: Bool = false

    var body: some View {
        NavigationStack {
            ZStack {
                LabOLEDCanvas(accent: store.connectionOnline ? LabColors.bullish : LabColors.amber)

                ScrollView {
                    VStack(spacing: 14) {
                        statusCard
                        connectionCard
                        safetyCard
                    }
                    .padding(.horizontal, 14)
                    .padding(.bottom, 28)
                }
            }
            .navigationTitle("Settings")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    PaperOnlyBadge(compact: true)
                }
            }
            .onAppear {
                urlDraft = store.config.baseURL
                tokenDraft = store.config.bearerToken
            }
        }
    }

    private var statusCard: some View {
        HStack(spacing: 12) {
            Circle()
                .fill(store.connectionOnline ? LabColors.bullish : LabColors.bearish)
                .frame(width: 12, height: 12)
                .shadow(color: (store.connectionOnline ? LabColors.bullish : LabColors.bearish).opacity(0.6), radius: 6)

            VStack(alignment: .leading, spacing: 2) {
                Text(store.connectionOnline ? "Backend Connected" : "Backend Unreachable")
                    .font(.system(size: 15, weight: .bold))
                Text(
                    store.connectionOnline
                        ? "v\(store.serverVersion ?? "10.0.0") · WS \(store.wsConnected ? "Live" : "Idle")"
                        : "Check your Mac server URL & Wi-Fi"
                )
                .font(.system(size: 12))
                .foregroundStyle(LabColors.textMuted)
            }

            Spacer()

            if let ms = store.lastLatencyMs {
                Text("\(ms) ms")
                    .tabularMono(size: 12.5, weight: .bold)
                    .foregroundStyle(LabColors.quant)
            }
        }
        .padding(14)
        .liquidGlassCard(cornerRadius: 18, tint: store.connectionOnline ? LabColors.bullish : LabColors.bearish)
    }

    private var connectionCard: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Mac LAN Backend")
                .font(.system(size: 14, weight: .bold))

            VStack(alignment: .leading, spacing: 6) {
                Text("Server URL")
                    .font(.system(size: 11, weight: .bold))
                    .foregroundStyle(LabColors.textMuted)
                TextField("http://192.168.1.x:8765", text: $urlDraft)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .keyboardType(.URL)
                    .tabularMono(size: 13, weight: .medium)
                    .padding(10)
                    .background(Color.white.opacity(0.06), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            }

            VStack(alignment: .leading, spacing: 6) {
                Text("Bearer Token (optional)")
                    .font(.system(size: 11, weight: .bold))
                    .foregroundStyle(LabColors.textMuted)
                SecureField("Leave empty if auth disabled", text: $tokenDraft)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .tabularMono(size: 13, weight: .medium)
                    .padding(10)
                    .background(Color.white.opacity(0.06), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            }

            HStack(spacing: 10) {
                Button {
                    Task {
                        testing = true
                        await store.saveConfigAndReconnect(baseURL: urlDraft, bearerToken: tokenDraft)
                        testing = false
                    }
                } label: {
                    HStack {
                        Spacer()
                        if testing {
                            ProgressView().tint(.white)
                        } else {
                            Label("Save & Test Connection", systemImage: "antenna.radiowaves.left.and.right")
                                .font(.system(size: 13.5, weight: .bold))
                        }
                        Spacer()
                    }
                    .padding(.vertical, 4)
                }
                .adaptiveGlassButton(prominent: true, tint: LabColors.bullish)
                .disabled(testing || urlDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        }
        .padding(14)
        .liquidGlassCard(cornerRadius: 18)
    }

    private var safetyCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Chart Agent Lab Native iOS")
                    .font(.system(size: 14, weight: .bold))
                Spacer()
                Text("v10.0.0")
                    .tabularMono(size: 11.5, weight: .bold)
                    .foregroundStyle(LabColors.quant)
            }
            Text("Built 100% natively in Swift 6 & SwiftUI with iOS 26 Liquid Glass (automatic material fallback on iOS 18–25). Zero WKWebView, zero Capacitor, zero third-party packages.")
                .font(.system(size: 12))
                .foregroundStyle(LabColors.textSecondary)
            Divider().background(LabColors.hairLine)
            HStack(spacing: 8) {
                Image(systemName: "shield.checkmark.fill")
                    .foregroundStyle(LabColors.amber)
                Text("Paper-trading research ONLY. No real broker credentials or live orders are supported.")
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(LabColors.amber)
            }
        }
        .padding(14)
        .liquidGlassCard(cornerRadius: 18)
    }
}
