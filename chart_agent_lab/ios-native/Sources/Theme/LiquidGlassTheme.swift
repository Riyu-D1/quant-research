import SwiftUI
#if canImport(UIKit)
import UIKit
#endif

// MARK: - OLED Dark + Liquid Glass Design System

enum LabColors {
    static let canvas = Color(red: 7 / 255, green: 11 / 255, blue: 18 / 255)          // #070B12
    static let surfaceElevated = Color(red: 13 / 255, green: 20 / 255, blue: 33 / 255)
    static let gridLine = Color.white.opacity(0.06)
    static let hairLine = Color.white.opacity(0.11)

    static let bullish = Color(red: 16 / 255, green: 185 / 255, blue: 129 / 255)     // #10B981
    static let bearish = Color(red: 244 / 255, green: 63 / 255, blue: 94 / 255)      // #F43F5E
    static let quant = Color(red: 34 / 255, green: 211 / 255, blue: 238 / 255)       // #22D3EE
    static let amber = Color(red: 245 / 255, green: 158 / 255, blue: 11 / 255)       // #F59E0B
    static let violet = Color(red: 167 / 255, green: 139 / 255, blue: 250 / 255)     // #A78BFA

    static let textPrimary = Color.white
    static let textSecondary = Color.white.opacity(0.72)
    static let textMuted = Color.white.opacity(0.48)

    static func color(fromHex hex: String?, fallback: Color = quant) -> Color {
        guard let raw = hex?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else {
            return fallback
        }
        let cleaned = raw.hasPrefix("#") ? String(raw.dropFirst()) : raw
        guard cleaned.count == 6, let value = UInt64(cleaned, radix: 16) else {
            return fallback
        }
        let r = Double((value >> 16) & 0xFF) / 255.0
        let g = Double((value >> 8) & 0xFF) / 255.0
        let b = Double(value & 0xFF) / 255.0
        return Color(red: r, green: g, blue: b)
    }
}

// MARK: - Ambient OLED Backdrop

struct LabOLEDCanvas: View {
    var accent: Color = LabColors.bullish

    var body: some View {
        ZStack {
            LabColors.canvas.ignoresSafeArea()
            RadialGradient(
                colors: [accent.opacity(0.14), .clear],
                center: .topTrailing,
                startRadius: 20,
                endRadius: 420
            )
            .ignoresSafeArea()
            RadialGradient(
                colors: [LabColors.quant.opacity(0.08), .clear],
                center: .bottomLeading,
                startRadius: 20,
                endRadius: 380
            )
            .ignoresSafeArea()
        }
    }
}

// MARK: - iOS 26 Liquid Glass Modifiers (with iOS 18-25 Material Fallback)

struct LiquidGlassCardModifier: ViewModifier {
    var cornerRadius: CGFloat
    var interactive: Bool
    var tint: Color?

    func body(content: Content) -> some View {
        let shape = RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
        if #available(iOS 26.0, *) {
            if let tint {
                content
                    .glassEffect(
                        interactive
                            ? .regular.tint(tint.opacity(0.22)).interactive()
                            : .regular.tint(tint.opacity(0.18)),
                        in: shape
                    )
            } else {
                content
                    .glassEffect(
                        interactive ? .regular.interactive() : .regular,
                        in: shape
                    )
            }
        } else {
            content
                .background {
                    shape
                        .fill(.ultraThinMaterial)
                        .overlay {
                            if let tint {
                                shape.fill(tint.opacity(0.10))
                            }
                        }
                }
                .overlay {
                    shape.strokeBorder(LabColors.hairLine, lineWidth: 0.75)
                }
        }
    }
}

struct LiquidGlassCapsuleModifier: ViewModifier {
    var interactive: Bool
    var tint: Color?

    func body(content: Content) -> some View {
        if #available(iOS 26.0, *) {
            if let tint {
                content
                    .glassEffect(
                        interactive
                            ? .regular.tint(tint.opacity(0.24)).interactive()
                            : .regular.tint(tint.opacity(0.20)),
                        in: Capsule()
                    )
            } else {
                content
                    .glassEffect(
                        interactive ? .regular.interactive() : .regular,
                        in: Capsule()
                    )
            }
        } else {
            content
                .background {
                    Capsule()
                        .fill(.ultraThinMaterial)
                        .overlay {
                            if let tint {
                                Capsule().fill(tint.opacity(0.12))
                            }
                        }
                }
                .overlay {
                    Capsule().strokeBorder(LabColors.hairLine, lineWidth: 0.75)
                }
        }
    }
}

struct AdaptiveGlassContainer<Content: View>: View {
    var spacing: CGFloat = 10
    @ViewBuilder var content: () -> Content

    var body: some View {
        if #available(iOS 26.0, *) {
            GlassEffectContainer(spacing: spacing) {
                content()
            }
        } else {
            content()
        }
    }
}

extension View {
    func liquidGlassCard(
        cornerRadius: CGFloat = 18,
        interactive: Bool = false,
        tint: Color? = nil
    ) -> some View {
        modifier(LiquidGlassCardModifier(cornerRadius: cornerRadius, interactive: interactive, tint: tint))
    }

    func liquidGlassCapsule(
        interactive: Bool = true,
        tint: Color? = nil
    ) -> some View {
        modifier(LiquidGlassCapsuleModifier(interactive: interactive, tint: tint))
    }

    @ViewBuilder
    func adaptiveGlassButton(prominent: Bool = false, tint: Color? = nil) -> some View {
        if #available(iOS 26.0, *) {
            if prominent {
                if let tint {
                    self.buttonStyle(.glassProminent).tint(tint)
                } else {
                    self.buttonStyle(.glassProminent)
                }
            } else {
                if let tint {
                    self.buttonStyle(.glass).tint(tint)
                } else {
                    self.buttonStyle(.glass)
                }
            }
        } else {
            if prominent {
                self.buttonStyle(.borderedProminent).tint(tint ?? LabColors.bullish)
            } else {
                self.buttonStyle(.bordered).tint(tint ?? LabColors.quant)
            }
        }
    }

    func tabularMono(size: CGFloat, weight: Font.Weight = .medium) -> some View {
        self
            .font(.system(size: size, weight: weight, design: .monospaced))
            .monospacedDigit()
    }
}

// MARK: - Formatting Helpers

enum LabFormat {
    static func price(_ value: Double?) -> String {
        guard let value, value.isFinite else { return "—" }
        let absVal = abs(value)
        if absVal >= 10_000 {
            return String(format: "%.2f", value)
        } else if absVal >= 100 {
            return String(format: "%.2f", value)
        } else if absVal >= 1 {
            return String(format: "%.3f", value)
        } else {
            return String(format: "%.5f", value)
        }
    }

    static func currency(_ value: Double?, signed: Bool = false) -> String {
        guard let value, value.isFinite else { return "—" }
        let sign = signed ? (value >= 0 ? "+" : "-") : (value < 0 ? "-" : "")
        let formatter = NumberFormatter()
        formatter.numberStyle = .decimal
        formatter.minimumFractionDigits = 2
        formatter.maximumFractionDigits = 2
        let num = formatter.string(from: NSNumber(value: abs(value))) ?? String(format: "%.2f", abs(value))
        return "\(sign)$\(num)"
    }

    static func percent(_ value: Double?, signed: Bool = true) -> String {
        guard let value, value.isFinite else { return "—" }
        if signed {
            return String(format: "%+.2f%%", value)
        }
        return String(format: "%.2f%%", value)
    }

    static func qty(_ value: Double?) -> String {
        guard let value, value.isFinite else { return "—" }
        if abs(value) >= 1 {
            return String(format: "%.4f", value)
        }
        return String(format: "%.6f", value)
    }

    static func shortTime(epoch: Int64) -> String {
        let seconds = epoch > 10_000_000_000 ? Double(epoch) / 1000.0 : Double(epoch)
        let date = Date(timeIntervalSince1970: seconds)
        let f = DateFormatter()
        f.dateFormat = "MM/dd HH:mm"
        return f.string(from: date)
    }
}

// MARK: - Haptics

@MainActor
enum LabHaptics {
    static func impact(_ style: UIImpactFeedbackGenerator.FeedbackStyle = .light) {
        #if canImport(UIKit)
        UIImpactFeedbackGenerator(style: style).impactOccurred()
        #endif
    }

    static func selection() {
        #if canImport(UIKit)
        UISelectionFeedbackGenerator().selectionChanged()
        #endif
    }

    static func notify(_ type: UINotificationFeedbackGenerator.FeedbackType) {
        #if canImport(UIKit)
        UINotificationFeedbackGenerator().notificationOccurred(type)
        #endif
    }
}

// MARK: - Paper-Only Badge

struct PaperOnlyBadge: View {
    var compact: Bool = false

    var body: some View {
        HStack(spacing: 4) {
            Circle()
                .fill(LabColors.amber)
                .frame(width: 6, height: 6)
            Text(compact ? "PAPER" : "PAPER ONLY")
                .font(.system(size: compact ? 9 : 10, weight: .bold, design: .rounded))
                .tracking(0.6)
                .foregroundStyle(LabColors.amber)
        }
        .padding(.horizontal, compact ? 7 : 9)
        .padding(.vertical, compact ? 3 : 4)
        .background(LabColors.amber.opacity(0.14), in: Capsule())
        .overlay(Capsule().strokeBorder(LabColors.amber.opacity(0.35), lineWidth: 0.6))
    }
}
