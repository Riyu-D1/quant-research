import SwiftUI

struct SwarmTabView: View {
    @Bindable var store: AppStore

    var body: some View {
        NavigationStack {
            ZStack {
                LabOLEDCanvas(accent: LabColors.violet)

                ScrollView {
                    VStack(spacing: 14) {
                        presetCard
                        protectionsCard
                        agentsSection
                        skillsSection
                    }
                    .padding(.horizontal, 14)
                    .padding(.bottom, 28)
                }
                .refreshable {
                    await store.refreshSwarmAndSkills()
                }
            }
            .navigationTitle("Swarm")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    PaperOnlyBadge(compact: true)
                }
            }
        }
    }

    private var presetCard: some View {
        let isPaused = store.swarmState?.paused ?? false
        let currentId = store.swarmState?.presetId ?? ""

        return VStack(alignment: .leading, spacing: 12) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Active Swarm Preset")
                        .font(.system(size: 14, weight: .bold))
                    Text("\(store.swarmState?.activeAgents ?? 0)/\(store.swarmState?.totalAgents ?? 0) agents running")
                        .font(.system(size: 11.5))
                        .foregroundStyle(LabColors.textMuted)
                }
                Spacer()
                Button {
                    Task { await store.toggleSwarmPaused(!isPaused) }
                } label: {
                    Label(isPaused ? "Resume" : "Pause", systemImage: isPaused ? "play.fill" : "pause.fill")
                        .font(.system(size: 12, weight: .bold))
                }
                .adaptiveGlassButton(prominent: false, tint: isPaused ? LabColors.bullish : LabColors.amber)
            }

            if !store.swarmPresets.isEmpty {
                Menu {
                    ForEach(store.swarmPresets) { preset in
                        Button {
                            Task { await store.selectSwarmPreset(preset.id) }
                        } label: {
                            HStack {
                                Text("\(preset.name) (\(preset.agentCount ?? 0))")
                                if preset.id == currentId {
                                    Image(systemName: "checkmark")
                                }
                            }
                        }
                    }
                } label: {
                    HStack {
                        Text(store.swarmPresets.first(where: { $0.id == currentId })?.name ?? (currentId.isEmpty ? "Select Preset" : currentId))
                            .font(.system(size: 13.5, weight: .semibold))
                            .foregroundStyle(LabColors.textPrimary)
                        Spacer()
                        Image(systemName: "chevron.up.chevron.down")
                            .font(.system(size: 11, weight: .bold))
                            .foregroundStyle(LabColors.textMuted)
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 10)
                    .background(Color.white.opacity(0.06), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                }
            }
        }
        .padding(14)
        .liquidGlassCard(cornerRadius: 18, tint: LabColors.violet)
    }

    private var protectionsCard: some View {
        let locks = store.protections?.activeLocks ?? []
        let blocked = store.protections?.blocked ?? false

        return VStack(alignment: .leading, spacing: 10) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Automated Protections")
                        .font(.system(size: 14, weight: .bold))
                    Text(blocked || !locks.isEmpty ? "\(locks.count) active lock(s)" : "All clear — no locks")
                        .font(.system(size: 11.5))
                        .foregroundStyle(blocked || !locks.isEmpty ? LabColors.amber : LabColors.bullish)
                }
                Spacer()
                Button("Reset") {
                    Task { await store.resetProtections() }
                }
                .font(.system(size: 12, weight: .bold))
                .adaptiveGlassButton(prominent: false, tint: LabColors.amber)
            }

            if !locks.isEmpty {
                ForEach(locks) { lock in
                    HStack {
                        Image(systemName: "lock.fill")
                            .font(.system(size: 11))
                            .foregroundStyle(LabColors.amber)
                        VStack(alignment: .leading, spacing: 1) {
                            Text(lock.scope)
                                .font(.system(size: 12, weight: .bold))
                            if let reason = lock.reason {
                                Text(reason)
                                    .font(.system(size: 11))
                                    .foregroundStyle(LabColors.textMuted)
                            }
                        }
                        Spacer()
                        if let sec = lock.remainingSec {
                            Text("\(sec)s")
                                .tabularMono(size: 11, weight: .semibold)
                                .foregroundStyle(LabColors.amber)
                        }
                    }
                    .padding(10)
                    .background(LabColors.amber.opacity(0.08), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                }
            }
        }
        .padding(14)
        .liquidGlassCard(cornerRadius: 18)
    }

    private var agentsSection: some View {
        let agents = store.swarmState?.agents ?? []
        return VStack(alignment: .leading, spacing: 10) {
            Text("Agents (\(agents.count))")
                .font(.system(size: 14, weight: .bold))

            if agents.isEmpty {
                Text("No swarm agents loaded.")
                    .font(.system(size: 13))
                    .foregroundStyle(LabColors.textMuted)
                    .frame(maxWidth: .infinity)
                    .padding(18)
                    .liquidGlassCard(cornerRadius: 16)
            } else {
                ForEach(agents) { agent in
                    HStack(alignment: .top, spacing: 10) {
                        Circle()
                            .fill(agent.status == "running" ? LabColors.bullish : LabColors.textMuted)
                            .frame(width: 8, height: 8)
                            .padding(.top, 5)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(agent.name)
                                .font(.system(size: 13.5, weight: .bold))
                            if let role = agent.role {
                                Text(role)
                                    .font(.system(size: 11, weight: .semibold))
                                    .foregroundStyle(LabColors.quant)
                            }
                            if let persona = agent.persona, !persona.isEmpty {
                                Text(persona)
                                    .font(.system(size: 11.5))
                                    .foregroundStyle(LabColors.textMuted)
                                    .lineLimit(2)
                            }
                        }
                        Spacer()
                        if let status = agent.status {
                            Text(status.uppercased())
                                .font(.system(size: 9.5, weight: .bold))
                                .foregroundStyle(status == "running" ? LabColors.bullish : LabColors.textMuted)
                        }
                    }
                    .padding(12)
                    .liquidGlassCard(cornerRadius: 14)
                }
            }
        }
    }

    private var skillsSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Agent Skill Packs (\(store.skills.count))")
                .font(.system(size: 14, weight: .bold))

            if store.skills.isEmpty {
                Text("No skill packs returned.")
                    .font(.system(size: 13))
                    .foregroundStyle(LabColors.textMuted)
                    .frame(maxWidth: .infinity)
                    .padding(18)
                    .liquidGlassCard(cornerRadius: 16)
            } else {
                ForEach(store.skills) { skill in
                    HStack(spacing: 10) {
                        VStack(alignment: .leading, spacing: 3) {
                            HStack(spacing: 6) {
                                Text(skill.name)
                                    .font(.system(size: 13.5, weight: .bold))
                                if skill.pruned {
                                    Text("PRUNED")
                                        .font(.system(size: 9, weight: .black))
                                        .foregroundStyle(LabColors.bearish)
                                        .padding(.horizontal, 5)
                                        .padding(.vertical, 2)
                                        .background(LabColors.bearish.opacity(0.16), in: Capsule())
                                }
                            }
                            if let desc = skill.description, !desc.isEmpty {
                                Text(desc)
                                    .font(.system(size: 11))
                                    .foregroundStyle(LabColors.textMuted)
                                    .lineLimit(2)
                            }
                            if let wr = skill.liveWinRate, let tr = skill.liveTrades, tr > 0 {
                                Text("Live \(tr) trades · WR \(LabFormat.percent(wr * 100, signed: false))")
                                    .tabularMono(size: 10.5, weight: .semibold)
                                    .foregroundStyle(LabColors.quant)
                            }
                        }
                        Spacer()
                        Toggle("", isOn: Binding(
                            get: { skill.enabled },
                            set: { newValue in
                                Task { await store.toggleSkill(skill, enabled: newValue) }
                            }
                        ))
                        .labelsHidden()
                        .tint(LabColors.bullish)
                    }
                    .padding(12)
                    .liquidGlassCard(cornerRadius: 14)
                }
            }
        }
    }
}
