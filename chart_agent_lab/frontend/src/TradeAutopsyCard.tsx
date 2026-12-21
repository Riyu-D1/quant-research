import React from 'react'
import { AutopsySnapshot } from './types'

type Props = {
  snapshot: AutopsySnapshot
  onClose: () => void
  onJumpToBar: (barIndex: number) => void
}

export function TradeAutopsyCard({ snapshot, onClose, onJumpToBar }: Props) {
  const { trade, orderflow } = snapshot
  const isWin = trade.pnl >= 0

  return (
    <div className="autopsy-card" data-testid="trade-autopsy-card">
      <div className="autopsy-head">
        <div>
          <span className={`badge ${isWin ? 'approve' : 'veto'}`}>
            TRADE AUTOPSY · {trade.side.toUpperCase()}
          </span>
          <strong style={{ marginLeft: 8 }}>{snapshot.agent.replace(/_/g, ' ')}</strong>
          <span className="muted-tiny" style={{ marginLeft: 8 }}>
            Decision bar #{snapshot.decision_index + 1} → Entry #{snapshot.opened_index + 1} → Exit #{snapshot.closed_index + 1}
          </span>
        </div>
        <div style={{ display: 'flex', gap: 6 }}>
          <button className="btn-xs" onClick={() => onJumpToBar(snapshot.opened_index)}>
            Entry Bar
          </button>
          <button className="btn-xs" onClick={() => onJumpToBar(snapshot.closed_index)}>
            Exit Bar
          </button>
          <button className="btn-xs" onClick={onClose}>
            Close
          </button>
        </div>
      </div>

      <div className="autopsy-grid">
        <div className="autopsy-box">
          <div className="autopsy-label">Execution &amp; Fee Drag</div>
          <div className="autopsy-metrics">
            <span>Entry: <b>${trade.entry.toFixed(2)}</b></span>
            <span>Exit: <b>${trade.exit.toFixed(2)}</b></span>
            <span className={isWin ? 'pos' : 'neg'}>
              Net PnL: <b>{isWin ? '+' : ''}${trade.pnl.toFixed(2)} ({(trade.pnl_pct * 100).toFixed(2)}%)</b>
            </span>
            <span>Fee Drag: <b>${trade.fee_drag.toFixed(2)}</b></span>
            {trade.r_multiple !== null && trade.r_multiple !== undefined && (
              <span>R-Mult: <b>{trade.r_multiple.toFixed(2)}R</b></span>
            )}
          </div>
          {trade.reason && <p className="autopsy-reason">{trade.reason}</p>}
        </div>

        <div className="autopsy-box">
          <div className="autopsy-label">Decision-Time Patterns &amp; Structure</div>
          <div className="tag-row">
            {snapshot.patterns.length > 0 ? (
              snapshot.patterns.map(p => (
                <span key={p} className="tag">{p.replace(/_/g, ' ')}</span>
              ))
            ) : (
              <span className="muted-tiny">No discrete pattern tags</span>
            )}
          </div>
          <div className="muted-tiny" style={{ marginTop: 6 }}>
            Regime: <b>{trade.regime_label}</b> · Drawings at entry: <b>{snapshot.drawings.length}</b>
          </div>
        </div>

        <div className="autopsy-box">
          <div className="autopsy-label">
            Orderflow Snapshot ({orderflow.source})
          </div>
          <div className="autopsy-metrics">
            <span className={orderflow.delta >= 0 ? 'pos' : 'neg'}>
              Delta: <b>{orderflow.delta >= 0 ? '+' : ''}{orderflow.delta.toFixed(1)}</b>
            </span>
            <span>CVD: <b>{orderflow.cvd.toFixed(1)}</b></span>
            <span>POC: <b>{orderflow.session_poc.toFixed(2)}</b></span>
            <span>Imb B/S: <b>{orderflow.stacked_buy_imbalances}/{orderflow.stacked_sell_imbalances}</b></span>
          </div>
          {orderflow.cvd_divergence && (
            <span className="of-div-pill" style={{ marginTop: 4, display: 'inline-block' }}>
              {orderflow.cvd_divergence.replace(/_/g, ' ')}
            </span>
          )}
        </div>

        <div className="autopsy-box">
          <div className="autopsy-label">Committee &amp; Retrieved Memory ({snapshot.retrieved_memories.length})</div>
          {snapshot.committee_decision ? (
            <div className="muted-tiny" style={{ marginBottom: 4 }}>
              <span className={`badge ${snapshot.committee_decision.verdict}`}>
                {snapshot.committee_decision.verdict.toUpperCase()}
              </span>{' '}
              {snapshot.committee_decision.reason}
            </div>
          ) : (
            <div className="muted-tiny" style={{ marginBottom: 4 }}>Direct agent execution</div>
          )}
          {snapshot.retrieved_memories.slice(0, 2).map((ep, idx) => (
            <div key={idx} className="muted-tiny">
              • {ep.lesson.slice(0, 95)}
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
