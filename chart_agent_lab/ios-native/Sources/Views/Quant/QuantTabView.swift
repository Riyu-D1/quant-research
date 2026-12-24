import SwiftUI

struct QuantTabView: View {
    @Bindable var store: AppStore

    private let modelOptions: [(id: String, label: String)] = [
        ("auto", "Auto"),
        ("algo-swarm-pac", "Algo PAC"),
        ("ollama:llama3.2", "Ollama"),
        ("openai:gpt-4o-mini", "OpenAI"),
    ]

    private let reasoningOptions = ["low", "medium", "high"]

    private let promptChips: [String] = [
        "Analyze chart using ICT concepts and draw a trade idea",
        "Find key support/resistance clusters and liquidity sweeps",
        "Check breakout structure and volume confirmation",
        "Assess current regime, squeeze & VWAP context",
    ]

    var body: some View {
        NavigationStack {
            ZStack {
                LabOLEDCanvas(accent: LabColors.quant)

                ScrollView {
                    VStack(spacing: 14) {
                        headerCard
                        controlsCard
                        chipsRow
                        promptInputBar

                        if let err = store.quantError {
                            HStack(spacing: 8) {
                                Image(systemName: "exclamationmark.triangle.fill")
                                    .foregroundStyle(LabColors.bearish)
                                Text(err)
                                    .font(.system(size: 12, weight: .medium))
                                    .foregroundStyle(LabColors.textPrimary)
                                Spacer()
                            }
                            .padding(12)
                            .liquidGlassCard(cornerRadius: 14, tint: LabColors.bearish)
                        }

                        if store.quantLoading {
                            HStack(spacing: 10) {
                                ProgressView().tint(LabColors.quant)
                                Text("Analyzing \(store.symbol) \(store.interval) PAC structure...")
                                    .font(.system(size: 13, weight: .medium))
                                    .foregroundStyle(LabColors.textSecondary)
                                Spacer()
                            }
                            .padding(14)
                            .liquidGlassCard(cornerRadius: 16, tint: LabColors.quant)
                        }

                        if let resp = store.quantResponse {
                            summaryCard(resp)

                            if let prop = resp.proposal {
                                proposalCard(prop, drawings: resp.drawings ?? [])
                            }
                        }
                    }
                    .padding(.horizontal, 14)
                    .padding(.bottom, 28)
                }
            }
            .navigationTitle("Quant AI")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    PaperOnlyBadge(compact: true)
                }
            }
        }
    }

    // MARK: - Cards

    private var headerCard: some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text("\(store.symbol) · \(store.interval)")
                    .font(.system(size: 17, weight: .bold))
                    .foregroundStyle(LabColors.textPrimary)
                Text("Vela-style PAC structure + 5-factor confluence")
                    .font(.system(size: 12))
                    .foregroundStyle(LabColors.textMuted)
            }
            Spacer()
            if let price = store.latestPrice {
                Text(LabFormat.price(price))
                    .tabularMono(size: 15, weight: .bold)
                    .foregroundStyle(LabColors.quant)
            }
        }
        .padding(14)
        .liquidGlassCard(cornerRadius: 18, tint: LabColors.quant)
    }

    private var controlsCard: some View {
        VStack(spacing: 12) {
            // Model Picker
            HStack {
                Text("Model")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(LabColors.textSecondary)
                Spacer()
                Menu {
                    ForEach(modelOptions, id: \.id) { opt in
                        Button {
                            store.quantModel = opt.id
                            LabHaptics.selection()
                        } label: {
                            HStack {
                                Text(opt.label)
                                if store.quantModel == opt.id {
                                    Image(systemName: "checkmark")
                                }
                            }
                        }
                    }
                } label: {
                    HStack(spacing: 4) {
                        Text(modelOptions.first(where: { $0.id == store.quantModel })?.label ?? store.quantModel)
                            .font(.system(size: 12, weight: .bold))
                            .foregroundStyle(LabColors.quant)
                        Image(systemName: "chevron.down")
                            .font(.system(size: 9, weight: .bold))
                            .foregroundStyle(LabColors.textMuted)
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(LabColors.quant.opacity(0.14), in: Capsule())
                }
            }

            // Reasoning depth
            HStack {
                Text("Reasoning")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(LabColors.textSecondary)
                Spacer()
                Picker("Reasoning", selection: $store.reasoningLevel) {
                    ForEach(reasoningOptions, id: \.self) { level in
                        Text(level.capitalized).tag(level)
                    }
                }
                .pickerStyle(.segmented)
                .frame(width: 210)
            }

            Divider().background(LabColors.hairLine)

            // Fast + Paper-only Auto-Trade toggles
            HStack(spacing: 16) {
                Toggle("Fast", isOn: $store.fastMode)
                    .font(.system(size: 12, weight: .semibold))
                    .tint(LabColors.quant)
                Toggle("Auto-Trade (Paper)", isOn: $store.autoTradePaper)
                    .font(.system(size: 12, weight: .semibold))
                    .tint(LabColors.amber)
            }
        }
        .padding(14)
        .liquidGlassCard(cornerRadius: 18)
    }

    private var chipsRow: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                ForEach(promptChips, id: \.self) { chip in
                    Button {
                        store.quantPrompt = chip
                        Task { await store.runQuantAnalyze(prompt: chip) }
                    } label: {
                        Text(chip)
                            .font(.system(size: 11.5, weight: .semibold))
                            .foregroundStyle(LabColors.textPrimary)
                            .padding(.horizontal, 12)
                            .padding(.vertical, 8)
                    }
                    .liquidGlassCapsule(interactive: true)
                }
            }
        }
    }

    private var promptInputBar: some View {
        HStack(spacing: 8) {
            TextField("Ask Quant to analyze \(store.symbol)...", text: $store.quantPrompt, axis: .vertical)
                .font(.system(size: 13))
                .lineLimit(1...3)
                .textInputAutocapitalization(.sentences)
                .padding(.horizontal, 12)
                .padding(.vertical, 9)

            Button {
                Task { await store.runQuantAnalyze() }
            } label: {
                Image(systemName: "arrow.up.circle.fill")
                    .font(.system(size: 26))
                    .foregroundStyle(
                        store.quantPrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                            ? LabColors.textMuted
                            : LabColors.quant
                    )
            }
            .disabled(store.quantLoading || store.quantPrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            .padding(.trailing, 8)
        }
        .liquidGlassCard(cornerRadius: 18, interactive: true)
    }

    private func summaryCard(_ resp: QuantAnalyzeResponse) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label((resp.focus ?? "smc").uppercased(), systemImage: "scope")
                    .font(.system(size: 10, weight: .bold))
                    .foregroundStyle(LabColors.quant)
                Spacer()
                Text(resp.model ?? "Algo PAC")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(LabColors.textMuted)
            }

            if let summary = resp.summary, !summary.isEmpty {
                Text(summary)
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(LabColors.textPrimary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            if let commentary = resp.llmCommentary, !commentary.isEmpty {
                Text(commentary)
                    .font(.system(size: 12.5))
                    .foregroundStyle(LabColors.textSecondary)
                    .padding(10)
                    .background(LabColors.quant.opacity(0.08), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            }

            if let notice = resp.llmNotice, !notice.isEmpty, resp.llmUsed != true {
                HStack(spacing: 6) {
                    Image(systemName: "info.circle.fill")
                        .font(.system(size: 11))
                        .foregroundStyle(LabColors.amber)
                    Text(notice)
                        .font(.system(size: 11))
                        .foregroundStyle(LabColors.amber)
                }
            }

            if let drawings = resp.drawings, !drawings.isEmpty {
                Button {
                    store.applyQuantDrawingsToChart(drawings)
                } label: {
                    Label("View \(drawings.count) Drawings on Chart", systemImage: "chart.xyaxis.line")
                        .font(.system(size: 12.5, weight: .bold))
                        .frame(maxWidth: .infinity)
                }
                .adaptiveGlassButton(prominent: false, tint: LabColors.quant)
            }
        }
        .padding(14)
        .liquidGlassCard(cornerRadius: 18)
    }

    private func proposalCard(_ prop: QuantProposal, drawings: [ChartDrawing]) -> some View {
        let isLong = (prop.side ?? "long").lowercased() == "long"
        let sideColor = isLong ? LabColors.bullish : LabColors.bearish
        let passed = prop.passedGate == true

        return VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text((prop.side ?? "long").uppercased())
                    .font(.system(size: 11, weight: .black))
                    .foregroundStyle(.white)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(sideColor, in: Capsule())

                Text(prop.symbol ?? store.symbol)
                    .font(.system(size: 15, weight: .bold))
                Spacer()
                Text(passed ? "GATE PASSED" : "GATE BLOCKED")
                    .font(.system(size: 10, weight: .bold))
                    .foregroundStyle(passed ? LabColors.bullish : LabColors.amber)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background((passed ? LabColors.bullish : LabColors.amber).opacity(0.16), in: Capsule())
            }

            HStack(spacing: 10) {
                metricBox("ENTRY", LabFormat.price(prop.entry), LabColors.quant)
                metricBox("STOP", LabFormat.price(prop.stopLoss), LabColors.bearish)
                metricBox("TARGET", LabFormat.price(prop.takeProfit), LabColors.bullish)
            }

            HStack(spacing: 10) {
                metricBox("NET R:R", String(format: "%.2f", prop.netRr ?? prop.rrRatio ?? 0), LabColors.textPrimary)
                metricBox("QTY", LabFormat.qty(prop.qty), LabColors.textPrimary)
                metricBox("SCORE", String(format: "%.0f", prop.confluenceScore ?? 0), LabColors.quant)
            }

            if let thesis = prop.thesis, !thesis.isEmpty {
                Text(thesis)
                    .font(.system(size: 12))
                    .foregroundStyle(LabColors.textSecondary)
            }

            if let reasons = prop.gateReasons, !reasons.isEmpty, !passed {
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(reasons, id: \.self) { r in
                        HStack(alignment: .top, spacing: 5) {
                            Text("•").foregroundStyle(LabColors.amber)
                            Text(r).font(.system(size: 11)).foregroundStyle(LabColors.amber)
                        }
                    }
                }
            }

            HStack(spacing: 10) {
                Button {
                    store.applyQuantDrawingsToChart(drawings)
                } label: {
                    Label("Chart", systemImage: "eye")
                        .font(.system(size: 12.5, weight: .bold))
                }
                .adaptiveGlassButton(prominent: false, tint: LabColors.quant)

                Button {
                    Task { _ = await store.confirmQuantProposal(prop) }
                } label: {
                    Text(passed ? "Confirm Paper Order" : "Blocked by Gate")
                        .font(.system(size: 13, weight: .bold))
                        .frame(maxWidth: .infinity)
                }
                .adaptiveGlassButton(prominent: true, tint: passed ? sideColor : LabColors.textMuted)
                .disabled(!passed)
            }
        }
        .padding(14)
        .liquidGlassCard(cornerRadius: 18, tint: sideColor)
    }

    private func metricBox(_ label: String, _ value: String, _ color: Color) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label)
                .font(.system(size: 9, weight: .bold))
                .foregroundStyle(LabColors.textMuted)
            Text(value)
                .tabularMono(size: 12.5, weight: .bold)
                .foregroundStyle(color)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(8)
        .background(Color.white.opacity(0.04), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
    }
}
