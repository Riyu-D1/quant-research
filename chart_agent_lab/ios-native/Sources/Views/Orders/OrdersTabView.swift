import SwiftUI

struct OrdersTabView: View {
    @Bindable var store: AppStore
    @State private var confirmFlatten = false

    var body: some View {
        NavigationStack {
            ZStack {
                LabOLEDCanvas(accent: (store.broker?.unrealizedPnl ?? 0) >= 0 ? LabColors.bullish : LabColors.bearish)

                ScrollView {
                    VStack(spacing: 14) {
                        equityGrid
                        riskControlsCard
                        positionsSection
                        workingOrdersSection
                    }
                    .padding(.horizontal, 14)
                    .padding(.bottom, 28)
                }
                .refreshable {
                    await store.refreshBroker()
                }
            }
            .navigationTitle("Paper Orders")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    PaperOnlyBadge(compact: true)
                }
            }
            .confirmationDialog(
                "Emergency Flatten All Paper Positions?",
                isPresented: $confirmFlatten,
                titleVisibility: .visible
            ) {
                Button("Flatten All & Pause Trading", role: .destructive) {
                    Task { await store.flattenAll() }
                }
                Button("Cancel", role: .cancel) {}
            }
        }
    }

    // MARK: - Equity Summary

    private var equityGrid: some View {
        let eq = store.broker?.equity
        let cash = store.broker?.cash
        let unreal = store.broker?.unrealizedPnl ?? 0
        let real = store.broker?.realizedPnl ?? 0
        let dd = store.broker?.drawdownPct ?? 0
        let day = store.broker?.dailyRealizedPnl ?? 0

        return LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 10) {
            statCard("EQUITY", LabFormat.currency(eq), LabColors.textPrimary, tint: LabColors.quant)
            statCard("CASH", LabFormat.currency(cash), LabColors.textPrimary)
            statCard("UNREALIZED P&L", LabFormat.currency(unreal, signed: true), unreal >= 0 ? LabColors.bullish : LabColors.bearish)
            statCard("REALIZED P&L", LabFormat.currency(real, signed: true), real >= 0 ? LabColors.bullish : LabColors.bearish)
            statCard("DRAWDOWN", String(format: "%.2f%%", dd), dd > 0 ? LabColors.bearish : LabColors.bullish)
            statCard("DAY REALIZED", LabFormat.currency(day, signed: true), day >= 0 ? LabColors.bullish : LabColors.bearish)
        }
    }

    private func statCard(_ title: String, _ value: String, _ valueColor: Color, tint: Color? = nil) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title)
                .font(.system(size: 10, weight: .bold))
                .tracking(0.5)
                .foregroundStyle(LabColors.textMuted)
            Text(value)
                .tabularMono(size: 17, weight: .bold)
                .foregroundStyle(valueColor)
                .minimumScaleFactor(0.75)
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(14)
        .liquidGlassCard(cornerRadius: 16, tint: tint)
    }

    // MARK: - Emergency Risk Controls

    private var riskControlsCard: some View {
        HStack(spacing: 10) {
            if store.emergencyPaused {
                VStack(alignment: .leading, spacing: 2) {
                    Text("TRADING PAUSED")
                        .font(.system(size: 11, weight: .black))
                        .foregroundStyle(LabColors.amber)
                    Text("Kill switch active")
                        .font(.system(size: 11))
                        .foregroundStyle(LabColors.textMuted)
                }
                Spacer()
                Button {
                    Task { await store.resumeTrading() }
                } label: {
                    Label("Resume Trading", systemImage: "play.fill")
                        .font(.system(size: 12.5, weight: .bold))
                }
                .adaptiveGlassButton(prominent: true, tint: LabColors.bullish)
            } else {
                VStack(alignment: .leading, spacing: 2) {
                    Text("RISK GUARD ARMED")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundStyle(LabColors.bullish)
                    Text("Paper execution only")
                        .font(.system(size: 11))
                        .foregroundStyle(LabColors.textMuted)
                }
                Spacer()
                Button {
                    confirmFlatten = true
                } label: {
                    Label("Flatten All", systemImage: "octagon.fill")
                        .font(.system(size: 12.5, weight: .bold))
                }
                .adaptiveGlassButton(prominent: true, tint: LabColors.bearish)
            }
        }
        .padding(14)
        .liquidGlassCard(cornerRadius: 16, tint: store.emergencyPaused ? LabColors.amber : nil)
    }

    // MARK: - Open Positions

    private var positionsSection: some View {
        let positions = store.broker?.positions ?? []
        return VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Open Positions (\(positions.count))")
                    .font(.system(size: 14, weight: .bold))
                Spacer()
            }

            if positions.isEmpty {
                Text("No open paper positions.")
                    .font(.system(size: 13))
                    .foregroundStyle(LabColors.textMuted)
                    .frame(maxWidth: .infinity)
                    .padding(20)
                    .liquidGlassCard(cornerRadius: 16)
            } else {
                ForEach(positions) { pos in
                    positionCard(pos)
                }
            }
        }
    }

    private func positionCard(_ pos: BrokerPosition) -> some View {
        let isLong = pos.side.lowercased() == "long"
        let pnlPos = pos.unrealizedPnl >= 0

        return VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text(pos.side.uppercased())
                    .font(.system(size: 10, weight: .black))
                    .foregroundStyle(.white)
                    .padding(.horizontal, 7)
                    .padding(.vertical, 3)
                    .background(isLong ? LabColors.bullish : LabColors.bearish, in: Capsule())

                Text(pos.symbol)
                    .font(.system(size: 15, weight: .bold))
                Spacer()
                VStack(alignment: .trailing, spacing: 1) {
                    Text(LabFormat.currency(pos.unrealizedPnl, signed: true))
                        .tabularMono(size: 13.5, weight: .bold)
                        .foregroundStyle(pnlPos ? LabColors.bullish : LabColors.bearish)
                    Text(LabFormat.percent(pos.unrealizedPnlPct))
                        .tabularMono(size: 10.5, weight: .semibold)
                        .foregroundStyle(pnlPos ? LabColors.bullish : LabColors.bearish)
                }
            }

            HStack(spacing: 12) {
                kv("QTY", LabFormat.qty(pos.qty))
                kv("ENTRY", LabFormat.price(pos.entryPrice))
                kv("MARK", LabFormat.price(pos.markPrice))
            }

            HStack(spacing: 12) {
                kv("SL", LabFormat.price(pos.stopLoss), color: LabColors.bearish)
                kv("TP", LabFormat.price(pos.takeProfit), color: LabColors.bullish)
                Spacer()
            }

            HStack(spacing: 8) {
                Button {
                    Task { await store.reversePosition(symbol: pos.symbol) }
                } label: {
                    Label("Reverse", systemImage: "arrow.left.arrow.right")
                        .font(.system(size: 12, weight: .bold))
                        .frame(maxWidth: .infinity)
                }
                .adaptiveGlassButton(prominent: false, tint: LabColors.quant)

                Button {
                    Task { await store.closePosition(symbol: pos.symbol) }
                } label: {
                    Label("Close", systemImage: "xmark")
                        .font(.system(size: 12, weight: .bold))
                        .frame(maxWidth: .infinity)
                }
                .adaptiveGlassButton(prominent: true, tint: LabColors.bearish)
            }
        }
        .padding(14)
        .liquidGlassCard(cornerRadius: 16)
    }

    // MARK: - Working Orders

    private var workingOrdersSection: some View {
        let orders = store.broker?.workingOrders ?? []
        return VStack(alignment: .leading, spacing: 10) {
            Text("Working Orders (\(orders.count))")
                .font(.system(size: 14, weight: .bold))

            if orders.isEmpty {
                Text("No working paper orders.")
                    .font(.system(size: 13))
                    .foregroundStyle(LabColors.textMuted)
                    .frame(maxWidth: .infinity)
                    .padding(18)
                    .liquidGlassCard(cornerRadius: 16)
            } else {
                ForEach(orders) { ord in
                    HStack {
                        VStack(alignment: .leading, spacing: 3) {
                            HStack(spacing: 6) {
                                Text(ord.side.uppercased())
                                    .font(.system(size: 10, weight: .black))
                                    .foregroundStyle(ord.side.lowercased() == "long" ? LabColors.bullish : LabColors.bearish)
                                Text("\(ord.symbol) · \(ord.orderType.uppercased())")
                                    .font(.system(size: 13.5, weight: .bold))
                            }
                            Text("Qty \(LabFormat.qty(ord.qty)) · Price \(LabFormat.price(ord.limitPrice ?? ord.stopPrice))")
                                .tabularMono(size: 11, weight: .medium)
                                .foregroundStyle(LabColors.textMuted)
                        }
                        Spacer()
                        Button("Cancel") {
                            Task { await store.cancelOrder(orderId: ord.orderId) }
                        }
                        .font(.system(size: 12, weight: .bold))
                        .adaptiveGlassButton(prominent: false, tint: LabColors.bearish)
                    }
                    .padding(12)
                    .liquidGlassCard(cornerRadius: 14)
                }
            }
        }
    }

    private func kv(_ label: String, _ value: String, color: Color = LabColors.textPrimary) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(label)
                .font(.system(size: 9, weight: .bold))
                .foregroundStyle(LabColors.textMuted)
            Text(value)
                .tabularMono(size: 11.5, weight: .semibold)
                .foregroundStyle(color)
        }
    }
}
