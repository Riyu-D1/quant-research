import SwiftUI

struct ChartTabView: View {
    @Bindable var store: AppStore
    @State private var ticketSide: String?

    var body: some View {
        ZStack {
            LabOLEDCanvas(accent: (store.candles.last?.isBullish ?? true) ? LabColors.bullish : LabColors.bearish)

            // Full-bleed native Canvas chart
            if store.candles.isEmpty {
                emptyState
            } else {
                CandlestickCanvasView(
                    candles: store.candles,
                    drawings: store.displayedDrawings,
                    showPAC: store.showPAC,
                    activePosition: store.activePosition,
                    onUpdateStopLoss: { sl in
                        Task { await store.updatePositionLevels(symbol: store.symbol, stopLoss: sl, takeProfit: nil) }
                    },
                    onUpdateTakeProfit: { tp in
                        Task { await store.updatePositionLevels(symbol: store.symbol, stopLoss: nil, takeProfit: tp) }
                    }
                )
                .padding(.top, 74)
                .padding(.bottom, 84)
            }

            // Floating Liquid Glass Top Pill + Bottom Action Dock
            VStack {
                topBar
                    .padding(.horizontal, 12)
                    .padding(.top, 6)

                Spacer()

                bottomDock
                    .padding(.horizontal, 12)
                    .padding(.bottom, 12)
            }
        }
        .sheet(item: Binding(
            get: { ticketSide.map { TicketSideItem(side: $0) } },
            set: { ticketSide = $0?.side }
        )) { item in
            QuickTicketSheet(store: store, initialSide: item.side)
                .presentationDetents([.medium])
                .presentationDragIndicator(.visible)
        }
    }

    // MARK: - Floating Top Liquid Glass Bar

    private var topBar: some View {
        AdaptiveGlassContainer(spacing: 8) {
            HStack(spacing: 8) {
                // Symbol Picker
                Menu {
                    ForEach(AppStore.symbols, id: \.self) { sym in
                        Button {
                            Task { await store.selectMarket(symbol: sym) }
                        } label: {
                            HStack {
                                Text(sym)
                                if sym == store.symbol {
                                    Image(systemName: "checkmark")
                                }
                            }
                        }
                    }
                } label: {
                    HStack(spacing: 5) {
                        Circle()
                            .fill(store.wsConnected ? LabColors.bullish : LabColors.textMuted)
                            .frame(width: 7, height: 7)
                        Text(store.symbol)
                            .font(.system(size: 14, weight: .bold))
                            .foregroundStyle(LabColors.textPrimary)
                        Image(systemName: "chevron.down")
                            .font(.system(size: 10, weight: .bold))
                            .foregroundStyle(LabColors.textMuted)
                    }
                }

                Divider()
                    .frame(height: 18)
                    .background(LabColors.hairLine)

                // Timeframe Picker
                Menu {
                    ForEach(AppStore.intervals, id: \.self) { iv in
                        Button {
                            Task { await store.selectMarket(interval: iv) }
                        } label: {
                            HStack {
                                Text(iv)
                                if iv == store.interval {
                                    Image(systemName: "checkmark")
                                }
                            }
                        }
                    }
                } label: {
                    HStack(spacing: 3) {
                        Text(store.interval)
                            .tabularMono(size: 12, weight: .bold)
                            .foregroundStyle(LabColors.quant)
                        Image(systemName: "chevron.down")
                            .font(.system(size: 9, weight: .bold))
                            .foregroundStyle(LabColors.textMuted)
                    }
                }

                Spacer()

                if let price = store.latestPrice {
                    Text(LabFormat.price(price))
                        .tabularMono(size: 13, weight: .bold)
                        .foregroundStyle((store.candles.last?.isBullish ?? true) ? LabColors.bullish : LabColors.bearish)
                }

                PaperOnlyBadge(compact: true)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 9)
            .liquidGlassCapsule(interactive: true)
        }
    }

    // MARK: - Floating Bottom Liquid Glass Dock

    private var bottomDock: some View {
        AdaptiveGlassContainer(spacing: 10) {
            HStack(spacing: 8) {
                Button {
                    withAnimation(.spring(duration: 0.25)) {
                        store.showPAC.toggle()
                    }
                    LabHaptics.selection()
                } label: {
                    Label("PAC", systemImage: store.showPAC ? "eye.fill" : "eye.slash")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(store.showPAC ? LabColors.quant : LabColors.textSecondary)
                }
                .adaptiveGlassButton(prominent: false, tint: store.showPAC ? LabColors.quant : nil)

                Button {
                    store.undoDrawing()
                } label: {
                    Image(systemName: "arrow.uturn.backward")
                        .font(.system(size: 13, weight: .semibold))
                }
                .adaptiveGlassButton(prominent: false)
                .disabled(store.overlayDrawings.isEmpty && store.drawingHistory.isEmpty)

                Button {
                    Task { await store.refreshChartData() }
                } label: {
                    if store.chartLoading {
                        ProgressView().scaleEffect(0.75)
                    } else {
                        Image(systemName: "arrow.clockwise")
                            .font(.system(size: 13, weight: .semibold))
                    }
                }
                .adaptiveGlassButton(prominent: false)

                Spacer()

                Button {
                    ticketSide = "long"
                    LabHaptics.impact(.light)
                } label: {
                    Text("Long")
                        .font(.system(size: 13, weight: .bold))
                        .padding(.horizontal, 8)
                }
                .adaptiveGlassButton(prominent: true, tint: LabColors.bullish)

                Button {
                    ticketSide = "short"
                    LabHaptics.impact(.light)
                } label: {
                    Text("Short")
                        .font(.system(size: 13, weight: .bold))
                        .padding(.horizontal, 8)
                }
                .adaptiveGlassButton(prominent: true, tint: LabColors.bearish)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .liquidGlassCapsule(interactive: true)
        }
    }

    private var emptyState: some View {
        VStack(spacing: 14) {
            Image(systemName: "chart.xyaxis.line")
                .font(.system(size: 40, weight: .light))
                .foregroundStyle(LabColors.quant.opacity(0.7))
            Text(store.connectionOnline ? "Loading \(store.symbol) \(store.interval)..." : "Connect to Mac Backend")
                .font(.system(size: 16, weight: .semibold))
                .foregroundStyle(LabColors.textPrimary)
            Text("Set your Mac LAN URL in Settings (e.g. http://192.168.1.x:8765) to stream live paper-trading candles and LuxAlgo PAC overlays.")
                .font(.system(size: 13))
                .foregroundStyle(LabColors.textMuted)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 36)
            HStack(spacing: 10) {
                Button("Open Settings") {
                    store.selectedTab = .settings
                }
                .adaptiveGlassButton(prominent: true, tint: LabColors.quant)
                Button("Retry") {
                    Task { await store.refreshChartData() }
                }
                .adaptiveGlassButton(prominent: false)
            }
        }
    }
}

private struct TicketSideItem: Identifiable {
    let side: String
    var id: String { side }
}

private struct QuickTicketSheet: View {
    @Bindable var store: AppStore
    let initialSide: String
    @Environment(\.dismiss) private var dismiss

    @State private var side: String
    @State private var qtyText: String = "0.05"
    @State private var slText: String = ""
    @State private var tpText: String = ""
    @State private var submitting: Bool = false

    init(store: AppStore, initialSide: String) {
        self.store = store
        self.initialSide = initialSide
        _side = State(initialValue: initialSide)
    }

    var body: some View {
        NavigationStack {
            ZStack {
                LabOLEDCanvas(accent: side == "long" ? LabColors.bullish : LabColors.bearish)

                VStack(spacing: 14) {
                    HStack {
                        Text("\(store.symbol) Paper Ticket")
                            .font(.system(size: 17, weight: .bold))
                        Spacer()
                        PaperOnlyBadge()
                    }

                    Picker("Side", selection: $side) {
                        Text("Long").tag("long")
                        Text("Short").tag("short")
                    }
                    .pickerStyle(.segmented)

                    VStack(spacing: 10) {
                        fieldRow("Quantity", text: $qtyText, placeholder: "0.05")
                        fieldRow("Stop Loss (optional)", text: $slText, placeholder: suggestedSL)
                        fieldRow("Take Profit (optional)", text: $tpText, placeholder: suggestedTP)
                    }
                    .padding(14)
                    .liquidGlassCard(cornerRadius: 16)

                    Button {
                        Task {
                            guard let qty = Double(qtyText), qty > 0 else { return }
                            submitting = true
                            await store.placeQuickOrder(
                                side: side,
                                qty: qty,
                                stopLoss: Double(slText),
                                takeProfit: Double(tpText)
                            )
                            submitting = false
                            dismiss()
                        }
                    } label: {
                        HStack {
                            Spacer()
                            if submitting {
                                ProgressView()
                            } else {
                                Text("Place Paper \(side.uppercased())")
                                    .font(.system(size: 15, weight: .bold))
                            }
                            Spacer()
                        }
                        .padding(.vertical, 6)
                    }
                    .adaptiveGlassButton(prominent: true, tint: side == "long" ? LabColors.bullish : LabColors.bearish)
                    .disabled(submitting || (Double(qtyText) ?? 0) <= 0)

                    Spacer()
                }
                .padding(16)
            }
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Close") { dismiss() }
                }
            }
        }
    }

    private var suggestedSL: String {
        guard let p = store.latestPrice else { return "—" }
        return LabFormat.price(side == "long" ? p * 0.99 : p * 1.01)
    }

    private var suggestedTP: String {
        guard let p = store.latestPrice else { return "—" }
        return LabFormat.price(side == "long" ? p * 1.02 : p * 0.98)
    }

    private func fieldRow(_ label: String, text: Binding<String>, placeholder: String) -> some View {
        HStack {
            Text(label)
                .font(.system(size: 13, weight: .medium))
                .foregroundStyle(LabColors.textSecondary)
            Spacer()
            TextField(placeholder, text: text)
                .keyboardType(.decimalPad)
                .multilineTextAlignment(.trailing)
                .tabularMono(size: 14, weight: .semibold)
                .frame(width: 120)
        }
    }
}
