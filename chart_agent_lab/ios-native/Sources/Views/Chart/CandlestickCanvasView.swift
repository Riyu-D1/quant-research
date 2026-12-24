import SwiftUI

struct CandlestickCanvasView: View {
    let candles: [Candle]
    let drawings: [ChartDrawing]
    let showPAC: Bool
    let activePosition: BrokerPosition?
    let onUpdateStopLoss: (Double) -> Void
    let onUpdateTakeProfit: (Double) -> Void

    // Viewport state (number of visible candles & right-edge scroll offset)
    @State private var visibleCount: Double = 72
    @State private var scrollOffset: Double = 0
    @State private var dragStartScroll: Double?
    @State private var magnifyStartCount: Double?

    // Crosshair HUD
    @State private var crosshairLocation: CGPoint?
    @State private var crosshairActive: Bool = false

    // Draggable SL/TP handles
    @State private var draggingSLPrice: Double?
    @State private var draggingTPPrice: Double?

    private let rightAxisWidth: CGFloat = 68
    private let volumeRatio: CGFloat = 0.17

    var body: some View {
        GeometryReader { geo in
            let chartWidth = max(40, geo.size.width - rightAxisWidth)
            let totalHeight = max(120, geo.size.height)
            let priceHeight = totalHeight * (1.0 - volumeRatio) - 10
            let volumeTop = priceHeight + 12
            let volumeHeight = max(24, totalHeight - volumeTop - 6)

            let slice = visibleSlice()
            let bounds = priceBounds(slice: slice)
            let maxVol = max(slice.map(\.volume).max() ?? 1.0, 1e-9)

            ZStack(alignment: .topLeading) {
                Canvas { ctx, size in
                    drawGrid(ctx: &ctx, chartWidth: chartWidth, priceHeight: priceHeight, bounds: bounds)

                    if showPAC {
                        drawPremiumDiscount(ctx: &ctx, slice: slice, chartWidth: chartWidth, priceHeight: priceHeight, bounds: bounds)
                    }

                    drawPACOverlays(ctx: &ctx, slice: slice, chartWidth: chartWidth, priceHeight: priceHeight, bounds: bounds)
                    drawVolume(ctx: &ctx, slice: slice, chartWidth: chartWidth, volumeTop: volumeTop, volumeHeight: volumeHeight, maxVol: maxVol)
                    drawCandles(ctx: &ctx, slice: slice, chartWidth: chartWidth, priceHeight: priceHeight, bounds: bounds)
                    drawLivePriceLine(ctx: &ctx, chartWidth: chartWidth, totalWidth: size.width, priceHeight: priceHeight, bounds: bounds)
                    drawPositionLevels(ctx: &ctx, chartWidth: chartWidth, totalWidth: size.width, priceHeight: priceHeight, bounds: bounds)
                    drawPriceAxis(ctx: &ctx, chartWidth: chartWidth, priceHeight: priceHeight, bounds: bounds)

                    if crosshairActive, let loc = crosshairLocation {
                        drawCrosshair(ctx: &ctx, loc: loc, slice: slice, chartWidth: chartWidth, totalWidth: size.width, priceHeight: priceHeight, totalHeight: totalHeight, bounds: bounds)
                    }
                }
                .contentShape(Rectangle())
                .gesture(panGesture(chartWidth: chartWidth, count: slice.count))
                .simultaneousGesture(magnifyGesture())
                .simultaneousGesture(crosshairGesture(chartWidth: chartWidth, priceHeight: priceHeight))

                // Draggable SL/TP handles layered over right side for active paper position
                if let pos = activePosition {
                    let displaySL = draggingSLPrice ?? pos.stopLoss
                    let displayTP = draggingTPPrice ?? pos.takeProfit

                    if let sl = displaySL {
                        let y = yForPrice(sl, height: priceHeight, bounds: bounds)
                        if y >= 0 && y <= priceHeight {
                            draggableHandle(
                                title: "SL \(LabFormat.price(sl))",
                                color: LabColors.bearish,
                                y: y,
                                chartWidth: chartWidth
                            )
                            .gesture(
                                DragGesture(minimumDistance: 2)
                                    .onChanged { value in
                                        let clampedY = max(4, min(priceHeight - 4, value.location.y))
                                        let nextPrice = priceForY(clampedY, height: priceHeight, bounds: bounds)
                                        if draggingSLPrice == nil {
                                            LabHaptics.impact(.light)
                                        }
                                        draggingSLPrice = nextPrice
                                    }
                                    .onEnded { value in
                                        let clampedY = max(4, min(priceHeight - 4, value.location.y))
                                        let finalPrice = priceForY(clampedY, height: priceHeight, bounds: bounds)
                                        draggingSLPrice = nil
                                        onUpdateStopLoss(finalPrice)
                                    }
                            )
                        }
                    }

                    if let tp = displayTP {
                        let y = yForPrice(tp, height: priceHeight, bounds: bounds)
                        if y >= 0 && y <= priceHeight {
                            draggableHandle(
                                title: "TP \(LabFormat.price(tp))",
                                color: LabColors.bullish,
                                y: y,
                                chartWidth: chartWidth
                            )
                            .gesture(
                                DragGesture(minimumDistance: 2)
                                    .onChanged { value in
                                        let clampedY = max(4, min(priceHeight - 4, value.location.y))
                                        let nextPrice = priceForY(clampedY, height: priceHeight, bounds: bounds)
                                        if draggingTPPrice == nil {
                                            LabHaptics.impact(.light)
                                        }
                                        draggingTPPrice = nextPrice
                                    }
                                    .onEnded { value in
                                        let clampedY = max(4, min(priceHeight - 4, value.location.y))
                                        let finalPrice = priceForY(clampedY, height: priceHeight, bounds: bounds)
                                        draggingTPPrice = nil
                                        onUpdateTakeProfit(finalPrice)
                                    }
                            )
                        }
                    }
                }

                // Floating Crosshair HUD Pill
                if crosshairActive, let loc = crosshairLocation, !slice.isEmpty {
                    let step = chartWidth / CGFloat(max(slice.count, 1))
                    let idx = max(0, min(slice.count - 1, Int(loc.x / max(step, 0.001))))
                    let c = slice[idx]
                    CrosshairHUD(candle: c)
                        .padding(.top, 88)
                        .padding(.leading, 12)
                        .allowsHitTesting(false)
                }
            }
        }
        .animation(.easeOut(duration: 0.16), value: drawings.count)
    }

    // MARK: - Subviews

    private func draggableHandle(title: String, color: Color, y: CGFloat, chartWidth: CGFloat) -> some View {
        HStack(spacing: 4) {
            Image(systemName: "line.3.horizontal")
                .font(.system(size: 8, weight: .bold))
            Text(title)
                .tabularMono(size: 10, weight: .bold)
        }
        .foregroundStyle(Color.white)
        .padding(.horizontal, 8)
        .padding(.vertical, 4)
        .background(color.opacity(0.92), in: Capsule())
        .shadow(color: color.opacity(0.45), radius: 6, x: 0, y: 2)
        .position(x: max(54, chartWidth - 62), y: y)
    }

    // MARK: - Gestures

    private func panGesture(chartWidth: CGFloat, count: Int) -> some Gesture {
        DragGesture(minimumDistance: 6)
            .onChanged { value in
                guard !crosshairActive else { return }
                let start = dragStartScroll ?? scrollOffset
                dragStartScroll = start
                let barWidth = chartWidth / CGFloat(max(count, 1))
                let deltaBars = Double(value.translation.width / max(barWidth, 1))
                let maxScroll = Double(max(0, candles.count - Int(visibleCount)))
                scrollOffset = max(0, min(maxScroll, start + deltaBars))
            }
            .onEnded { _ in
                dragStartScroll = nil
            }
    }

    private func magnifyGesture() -> some Gesture {
        MagnifyGesture()
            .onChanged { value in
                let start = magnifyStartCount ?? visibleCount
                magnifyStartCount = start
                let next = start / Double(max(value.magnification, 0.25))
                visibleCount = max(20, min(Double(max(candles.count, 40)), next))
                let maxScroll = Double(max(0, candles.count - Int(visibleCount)))
                scrollOffset = min(scrollOffset, maxScroll)
            }
            .onEnded { _ in
                magnifyStartCount = nil
            }
    }

    private func crosshairGesture(chartWidth: CGFloat, priceHeight: CGFloat) -> some Gesture {
        LongPressGesture(minimumDuration: 0.28)
            .sequenced(before: DragGesture(minimumDistance: 0))
            .onChanged { value in
                switch value {
                case .first(true):
                    crosshairActive = true
                    LabHaptics.impact(.light)
                case .second(true, let drag):
                    if let drag {
                        crosshairActive = true
                        let x = max(0, min(chartWidth, drag.location.x))
                        let y = max(0, min(priceHeight, drag.location.y))
                        crosshairLocation = CGPoint(x: x, y: y)
                    }
                default:
                    break
                }
            }
            .onEnded { _ in
                crosshairActive = false
                crosshairLocation = nil
            }
    }

    // MARK: - Window & Coordinate Helpers

    private func visibleSlice() -> [Candle] {
        guard !candles.isEmpty else { return [] }
        let count = max(1, min(candles.count, Int(visibleCount.rounded())))
        let maxOffset = max(0, candles.count - count)
        let offset = max(0, min(maxOffset, Int(scrollOffset.rounded())))
        let end = candles.count - offset
        let start = max(0, end - count)
        return Array(candles[start..<end])
    }

    private func priceBounds(slice: [Candle]) -> (minP: Double, maxP: Double) {
        var lo = slice.map(\.low).min() ?? 0
        var hi = slice.map(\.high).max() ?? 1

        if let pos = activePosition {
            lo = min(lo, pos.entryPrice)
            hi = max(hi, pos.entryPrice)
            if let sl = draggingSLPrice ?? pos.stopLoss {
                lo = min(lo, sl)
                hi = max(hi, sl)
            }
            if let tp = draggingTPPrice ?? pos.takeProfit {
                lo = min(lo, tp)
                hi = max(hi, tp)
            }
        }
        for d in drawings where d.type == "trade_box" {
            if let e = d.entry { lo = min(lo, e); hi = max(hi, e) }
            if let s = d.stop { lo = min(lo, s); hi = max(hi, s) }
            if let t = d.target { lo = min(lo, t); hi = max(hi, t) }
        }
        if hi <= lo {
            return (lo - 1, hi + 1)
        }
        let pad = (hi - lo) * 0.11
        return (lo - pad, hi + pad)
    }

    private func yForPrice(_ price: Double, height: CGFloat, bounds: (minP: Double, maxP: Double)) -> CGFloat {
        let range = max(bounds.maxP - bounds.minP, 1e-9)
        let norm = (price - bounds.minP) / range
        return height * (1.0 - CGFloat(norm))
    }

    private func priceForY(_ y: CGFloat, height: CGFloat, bounds: (minP: Double, maxP: Double)) -> Double {
        let range = max(bounds.maxP - bounds.minP, 1e-9)
        let norm = 1.0 - Double(y / max(height, 1))
        return bounds.minP + norm * range
    }

    private func xForTime(_ time: Int64?, slice: [Candle], chartWidth: CGFloat) -> CGFloat? {
        guard let time, !slice.isEmpty else { return nil }
        let step = chartWidth / CGFloat(max(slice.count, 1))
        if let idx = slice.firstIndex(where: { $0.openTime >= time }) {
            return (CGFloat(idx) + 0.5) * step
        }
        return chartWidth - step * 0.5
    }

    // MARK: - Drawing Routines

    private func drawGrid(ctx: inout GraphicsContext, chartWidth: CGFloat, priceHeight: CGFloat, bounds: (minP: Double, maxP: Double)) {
        let rows = 5
        for i in 0...rows {
            let y = priceHeight * CGFloat(i) / CGFloat(rows)
            var p = Path()
            p.move(to: CGPoint(x: 0, y: y))
            p.addLine(to: CGPoint(x: chartWidth, y: y))
            ctx.stroke(p, with: .color(LabColors.gridLine), lineWidth: 0.7)
        }
        let cols = 5
        for i in 1..<cols {
            let x = chartWidth * CGFloat(i) / CGFloat(cols)
            var p = Path()
            p.move(to: CGPoint(x: x, y: 0))
            p.addLine(to: CGPoint(x: x, y: priceHeight))
            ctx.stroke(p, with: .color(LabColors.gridLine), lineWidth: 0.5)
        }
    }

    private func drawPremiumDiscount(ctx: inout GraphicsContext, slice: [Candle], chartWidth: CGFloat, priceHeight: CGFloat, bounds: (minP: Double, maxP: Double)) {
        guard let eq = drawings.first(where: { $0.label == "EQ 50%" })?.price,
              let hi = slice.map(\.high).max(),
              let lo = slice.map(\.low).min() else { return }
        let yTop = yForPrice(hi, height: priceHeight, bounds: bounds)
        let yEq = yForPrice(eq, height: priceHeight, bounds: bounds)
        let yBot = yForPrice(lo, height: priceHeight, bounds: bounds)
        if yEq > yTop {
            ctx.fill(Path(CGRect(x: 0, y: yTop, width: chartWidth, height: yEq - yTop)), with: .color(LabColors.bearish.opacity(0.045)))
        }
        if yBot > yEq {
            ctx.fill(Path(CGRect(x: 0, y: yEq, width: chartWidth, height: yBot - yEq)), with: .color(LabColors.bullish.opacity(0.045)))
        }
    }

    private func drawPACOverlays(ctx: inout GraphicsContext, slice: [Candle], chartWidth: CGFloat, priceHeight: CGFloat, bounds: (minP: Double, maxP: Double)) {
        for d in drawings {
            let isBull = d.direction == "bullish" || d.side == "long"
            let baseColor: Color = {
                if let hex = d.color { return LabColors.color(fromHex: hex, fallback: LabColors.quant) }
                if d.isOte == true { return LabColors.violet }
                if d.layer == "order_blocks" { return isBull ? LabColors.bullish : LabColors.bearish }
                if d.layer == "fvgs" { return isBull ? LabColors.quant : LabColors.amber }
                if d.layer == "liquidity" { return LabColors.amber }
                return isBull ? LabColors.bullish : LabColors.bearish
            }()

            switch d.type {
            case "zone":
                guard let low = d.low, let high = d.high else { continue }
                let x1 = max(0, xForTime(d.t1, slice: slice, chartWidth: chartWidth) ?? chartWidth * 0.45)
                let x2 = chartWidth
                let y1 = yForPrice(max(low, high), height: priceHeight, bounds: bounds)
                let y2 = yForPrice(min(low, high), height: priceHeight, bounds: bounds)
                let rect = CGRect(x: x1, y: y1, width: max(20, x2 - x1), height: max(3, y2 - y1))
                let fillOpacity = d.isOte == true ? 0.14 : (d.layer == "order_blocks" ? 0.16 : 0.12)
                ctx.fill(Path(rect), with: .color(baseColor.opacity(fillOpacity)))
                ctx.stroke(Path(rect), with: .color(baseColor.opacity(0.55)), lineWidth: d.isBreaker == true ? 1.1 : 0.7)
                if let label = d.label {
                    ctx.draw(
                        Text(label).font(.system(size: 8.5, weight: .bold)).foregroundColor(baseColor.opacity(0.95)),
                        at: CGPoint(x: rect.minX + 4, y: rect.minY + 7),
                        anchor: .leading
                    )
                }

            case "structure_break":
                guard let price = d.price else { continue }
                let x1 = max(0, xForTime(d.t1, slice: slice, chartWidth: chartWidth) ?? chartWidth * 0.35)
                let x2 = min(chartWidth, xForTime(d.t2, slice: slice, chartWidth: chartWidth) ?? chartWidth)
                let y = yForPrice(price, height: priceHeight, bounds: bounds)
                var path = Path()
                path.move(to: CGPoint(x: x1, y: y))
                path.addLine(to: CGPoint(x: max(x1 + 12, x2), y: y))
                ctx.stroke(path, with: .color(baseColor.opacity(0.88)), style: StrokeStyle(lineWidth: 1.1, dash: [4, 3]))
                if let label = d.label {
                    ctx.draw(
                        Text(label).font(.system(size: 8.5, weight: .heavy)).foregroundColor(baseColor),
                        at: CGPoint(x: (x1 + max(x1 + 12, x2)) * 0.5, y: y - 7),
                        anchor: .center
                    )
                }

            case "level":
                guard let price = d.price else { continue }
                let y = yForPrice(price, height: priceHeight, bounds: bounds)
                var path = Path()
                path.move(to: CGPoint(x: 0, y: y))
                path.addLine(to: CGPoint(x: chartWidth, y: y))
                let style = d.dashed == true
                    ? StrokeStyle(lineWidth: 0.9, dash: [5, 4])
                    : StrokeStyle(lineWidth: 0.85)
                ctx.stroke(path, with: .color(baseColor.opacity(0.58)), style: style)
                if let label = d.label {
                    ctx.draw(
                        Text(label).font(.system(size: 8.5, weight: .semibold)).foregroundColor(baseColor.opacity(0.92)),
                        at: CGPoint(x: 8, y: y - 7),
                        anchor: .leading
                    )
                }

            case "trendline":
                guard let p1 = d.p1, let p2 = d.p2 else { continue }
                let x1 = xForTime(d.t1, slice: slice, chartWidth: chartWidth) ?? 0
                let x2 = xForTime(d.t2, slice: slice, chartWidth: chartWidth) ?? chartWidth
                let y1 = yForPrice(p1, height: priceHeight, bounds: bounds)
                let y2 = yForPrice(p2, height: priceHeight, bounds: bounds)
                var path = Path()
                path.move(to: CGPoint(x: x1, y: y1))
                path.addLine(to: CGPoint(x: x2, y: y2))
                ctx.stroke(path, with: .color(LabColors.quant.opacity(0.75)), lineWidth: 1.2)

            case "trade_box":
                guard let entry = d.entry, let stop = d.stop, let target = d.target else { continue }
                let x1 = max(chartWidth * 0.55, xForTime(d.t1, slice: slice, chartWidth: chartWidth) ?? chartWidth * 0.62)
                let w = max(48, chartWidth - x1 - 4)
                let yE = yForPrice(entry, height: priceHeight, bounds: bounds)
                let yS = yForPrice(stop, height: priceHeight, bounds: bounds)
                let yT = yForPrice(target, height: priceHeight, bounds: bounds)

                let rewardRect = CGRect(x: x1, y: min(yE, yT), width: w, height: max(2, abs(yT - yE)))
                let riskRect = CGRect(x: x1, y: min(yE, yS), width: w, height: max(2, abs(yS - yE)))
                ctx.fill(Path(rewardRect), with: .color(LabColors.bullish.opacity(0.18)))
                ctx.stroke(Path(rewardRect), with: .color(LabColors.bullish.opacity(0.65)), lineWidth: 0.9)
                ctx.fill(Path(riskRect), with: .color(LabColors.bearish.opacity(0.18)))
                ctx.stroke(Path(riskRect), with: .color(LabColors.bearish.opacity(0.65)), lineWidth: 0.9)

                var entryLine = Path()
                entryLine.move(to: CGPoint(x: x1, y: yE))
                entryLine.addLine(to: CGPoint(x: x1 + w, y: yE))
                ctx.stroke(entryLine, with: .color(LabColors.quant), lineWidth: 1.2)

                let tag = d.label ?? "R:R \(String(format: "%.2f", d.rr ?? 0))"
                ctx.draw(
                    Text(tag).font(.system(size: 9, weight: .bold)).foregroundColor(.white),
                    at: CGPoint(x: x1 + 6, y: yE - 9),
                    anchor: .leading
                )

            case "note":
                guard let price = d.price, let label = d.label else { continue }
                let x = xForTime(d.time, slice: slice, chartWidth: chartWidth) ?? chartWidth - 28
                let y = yForPrice(price, height: priceHeight, bounds: bounds)
                ctx.draw(
                    Text(label).font(.system(size: 8.5, weight: .bold)).foregroundColor(baseColor),
                    at: CGPoint(x: x, y: y + (isBull ? 10 : -10)),
                    anchor: .center
                )

            default:
                break
            }
        }
    }

    private func drawVolume(ctx: inout GraphicsContext, slice: [Candle], chartWidth: CGFloat, volumeTop: CGFloat, volumeHeight: CGFloat, maxVol: Double) {
        guard !slice.isEmpty else { return }
        let step = chartWidth / CGFloat(slice.count)
        let barW = max(1.5, step * 0.68)
        for (i, c) in slice.enumerated() {
            let h = CGFloat(c.volume / maxVol) * volumeHeight
            let x = CGFloat(i) * step + (step - barW) * 0.5
            let rect = CGRect(x: x, y: volumeTop + volumeHeight - h, width: barW, height: max(1, h))
            let color = c.isBullish ? LabColors.bullish.opacity(0.32) : LabColors.bearish.opacity(0.32)
            ctx.fill(Path(rect), with: .color(color))
        }
    }

    private func drawCandles(ctx: inout GraphicsContext, slice: [Candle], chartWidth: CGFloat, priceHeight: CGFloat, bounds: (minP: Double, maxP: Double)) {
        guard !slice.isEmpty else { return }
        let step = chartWidth / CGFloat(slice.count)
        let bodyW = max(2.0, min(14.0, step * 0.68))

        for (i, c) in slice.enumerated() {
            let cx = (CGFloat(i) + 0.5) * step
            let color = c.isBullish ? LabColors.bullish : LabColors.bearish

            let yHigh = yForPrice(c.high, height: priceHeight, bounds: bounds)
            let yLow = yForPrice(c.low, height: priceHeight, bounds: bounds)
            var wick = Path()
            wick.move(to: CGPoint(x: cx, y: yHigh))
            wick.addLine(to: CGPoint(x: cx, y: yLow))
            ctx.stroke(wick, with: .color(color.opacity(0.95)), lineWidth: max(1.0, min(1.8, bodyW * 0.18)))

            let yOpen = yForPrice(c.open, height: priceHeight, bounds: bounds)
            let yClose = yForPrice(c.close, height: priceHeight, bounds: bounds)
            let top = min(yOpen, yClose)
            let h = max(1.5, abs(yClose - yOpen))
            let rect = CGRect(x: cx - bodyW * 0.5, y: top, width: bodyW, height: h)
            ctx.fill(Path(roundedRect: rect, cornerRadius: bodyW >= 5 ? 1.2 : 0), with: .color(color))
        }
    }

    private func drawLivePriceLine(ctx: inout GraphicsContext, chartWidth: CGFloat, totalWidth: CGFloat, priceHeight: CGFloat, bounds: (minP: Double, maxP: Double)) {
        guard let last = candles.last else { return }
        let y = yForPrice(last.close, height: priceHeight, bounds: bounds)
        let color = last.isBullish ? LabColors.bullish : LabColors.bearish

        var p = Path()
        p.move(to: CGPoint(x: 0, y: y))
        p.addLine(to: CGPoint(x: chartWidth, y: y))
        ctx.stroke(p, with: .color(color.opacity(0.72)), style: StrokeStyle(lineWidth: 1.0, dash: [3, 3]))

        let pill = CGRect(x: chartWidth + 4, y: y - 10, width: totalWidth - chartWidth - 8, height: 20)
        ctx.fill(Path(roundedRect: pill, cornerRadius: 5), with: .color(color))
        ctx.draw(
            Text(LabFormat.price(last.close))
                .font(.system(size: 9.5, weight: .bold, design: .monospaced))
                .foregroundColor(.white),
            at: CGPoint(x: pill.midX, y: pill.midY),
            anchor: .center
        )
    }

    private func drawPositionLevels(ctx: inout GraphicsContext, chartWidth: CGFloat, totalWidth: CGFloat, priceHeight: CGFloat, bounds: (minP: Double, maxP: Double)) {
        guard let pos = activePosition else { return }

        let yEntry = yForPrice(pos.entryPrice, height: priceHeight, bounds: bounds)
        var eLine = Path()
        eLine.move(to: CGPoint(x: 0, y: yEntry))
        eLine.addLine(to: CGPoint(x: chartWidth, y: yEntry))
        ctx.stroke(eLine, with: .color(LabColors.quant), lineWidth: 1.2)
        ctx.draw(
            Text("ENTRY \(LabFormat.price(pos.entryPrice))")
                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                .foregroundColor(LabColors.quant),
            at: CGPoint(x: 8, y: yEntry - 7),
            anchor: .leading
        )

        if let sl = draggingSLPrice ?? pos.stopLoss {
            let y = yForPrice(sl, height: priceHeight, bounds: bounds)
            var line = Path()
            line.move(to: CGPoint(x: 0, y: y))
            line.addLine(to: CGPoint(x: chartWidth, y: y))
            ctx.stroke(line, with: .color(LabColors.bearish), style: StrokeStyle(lineWidth: 1.3, dash: [5, 3]))
        }

        if let tp = draggingTPPrice ?? pos.takeProfit {
            let y = yForPrice(tp, height: priceHeight, bounds: bounds)
            var line = Path()
            line.move(to: CGPoint(x: 0, y: y))
            line.addLine(to: CGPoint(x: chartWidth, y: y))
            ctx.stroke(line, with: .color(LabColors.bullish), style: StrokeStyle(lineWidth: 1.3, dash: [5, 3]))
        }
    }

    private func drawPriceAxis(ctx: inout GraphicsContext, chartWidth: CGFloat, priceHeight: CGFloat, bounds: (minP: Double, maxP: Double)) {
        let rows = 5
        for i in 0...rows {
            let frac = CGFloat(i) / CGFloat(rows)
            let y = priceHeight * frac
            let price = priceForY(y, height: priceHeight, bounds: bounds)
            ctx.draw(
                Text(LabFormat.price(price))
                    .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                    .foregroundColor(LabColors.textMuted),
                at: CGPoint(x: chartWidth + 7, y: y),
                anchor: .leading
            )
        }
    }

    private func drawCrosshair(
        ctx: inout GraphicsContext,
        loc: CGPoint,
        slice: [Candle],
        chartWidth: CGFloat,
        totalWidth: CGFloat,
        priceHeight: CGFloat,
        totalHeight: CGFloat,
        bounds: (minP: Double, maxP: Double)
    ) {
        var vLine = Path()
        vLine.move(to: CGPoint(x: loc.x, y: 0))
        vLine.addLine(to: CGPoint(x: loc.x, y: totalHeight))
        ctx.stroke(vLine, with: .color(Color.white.opacity(0.35)), style: StrokeStyle(lineWidth: 0.8, dash: [4, 4]))

        var hLine = Path()
        hLine.move(to: CGPoint(x: 0, y: loc.y))
        hLine.addLine(to: CGPoint(x: chartWidth, y: loc.y))
        ctx.stroke(hLine, with: .color(Color.white.opacity(0.35)), style: StrokeStyle(lineWidth: 0.8, dash: [4, 4]))

        let p = priceForY(loc.y, height: priceHeight, bounds: bounds)
        let pill = CGRect(x: chartWidth + 4, y: loc.y - 10, width: totalWidth - chartWidth - 8, height: 20)
        ctx.fill(Path(roundedRect: pill, cornerRadius: 5), with: .color(Color.white.opacity(0.22)))
        ctx.draw(
            Text(LabFormat.price(p))
                .font(.system(size: 9, weight: .semibold, design: .monospaced))
                .foregroundColor(.white),
            at: CGPoint(x: pill.midX, y: pill.midY),
            anchor: .center
        )
    }
}

private struct CrosshairHUD: View {
    let candle: Candle

    var body: some View {
        HStack(spacing: 10) {
            Text(LabFormat.shortTime(epoch: candle.openTime))
                .tabularMono(size: 10, weight: .semibold)
                .foregroundStyle(LabColors.textSecondary)
            pair("O", candle.open)
            pair("H", candle.high)
            pair("L", candle.low)
            pair("C", candle.close, color: candle.isBullish ? LabColors.bullish : LabColors.bearish)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .liquidGlassCapsule(interactive: false)
    }

    private func pair(_ key: String, _ value: Double, color: Color = LabColors.textPrimary) -> some View {
        HStack(spacing: 2) {
            Text(key)
                .font(.system(size: 9, weight: .bold))
                .foregroundStyle(LabColors.textMuted)
            Text(LabFormat.price(value))
                .tabularMono(size: 10, weight: .semibold)
                .foregroundStyle(color)
        }
    }
}
