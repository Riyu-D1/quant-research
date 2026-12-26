import { useCallback, useEffect, useState } from 'react'
import type { ProBrokerSnapshot } from './types'

import { apiUrl } from './apiConfig'

type Props = {
  symbol: string
  currentPrice: number
  apiToken: string
}

export function PositionsOrdersPanel({ symbol, currentPrice, apiToken }: Props) {
  const [snap, setSnap] = useState<ProBrokerSnapshot | null>(null)
  const [side, setSide] = useState<'long' | 'short'>('long')
  const [orderType, setOrderType] = useState<'market' | 'limit' | 'stop_limit' | 'bracket'>('bracket')
  const [qty, setQty] = useState('0.05')
  const [limitPrice, setLimitPrice] = useState('')
  const [stopPrice, setStopPrice] = useState('')
  const [takeProfit, setTakeProfit] = useState('')
  const [stopLoss, setStopLoss] = useState('')
  const [trailingPct, setTrailingPct] = useState('')
  const [statusMsg, setStatusMsg] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const headers = useCallback((): Record<string, string> => {
    const h: Record<string, string> = { 'Content-Type': 'application/json' }
    if (apiToken) h.Authorization = `Bearer ${apiToken}`
    return h
  }, [apiToken])

  const load = useCallback(() => {
    fetch(apiUrl(`/api/broker/state`), { headers: headers() })
      .then(r => (r.ok ? r.json() : null))
      .then((d: ProBrokerSnapshot | null) => {
        if (d) setSnap(d)
      })
      .catch(() => {})
  }, [headers])

  useEffect(() => {
    load()
    const id = window.setInterval(load, 4000)
    return () => window.clearInterval(id)
  }, [load])

  const submitOrder = async () => {
    setBusy(true)
    setStatusMsg(null)
    try {
      const body: Record<string, unknown> = {
        symbol,
        side,
        order_type: orderType,
        qty: Number(qty),
        price: currentPrice > 0 ? currentPrice : undefined,
      }
      if (limitPrice.trim()) body.limit_price = Number(limitPrice)
      if (stopPrice.trim()) body.stop_price = Number(stopPrice)
      if (takeProfit.trim()) body.take_profit = Number(takeProfit)
      if (stopLoss.trim()) body.stop_loss = Number(stopLoss)
      if (trailingPct.trim()) body.trailing_stop_pct = Number(trailingPct)

      const r = await fetch(apiUrl(`/api/broker/orders`), {
        method: 'POST',
        headers: headers(),
        body: JSON.stringify(body),
      })
      const data = await r.json()
      if (!r.ok) {
        setStatusMsg(data.detail || `HTTP ${r.status}`)
        return
      }
      if (data.snapshot) setSnap(data.snapshot)
      setStatusMsg(`Order ${data.status} (${orderType.toUpperCase()} ${side.toUpperCase()} ${qty} ${symbol})`)
    } catch (e) {
      setStatusMsg(String(e))
    } finally {
      setBusy(false)
    }
  }

  const cancelOrder = async (orderId: string) => {
    const r = await fetch(apiUrl(`/api/broker/orders/${encodeURIComponent(orderId)}`), {
      method: 'DELETE',
      headers: headers(),
    })
    if (r.ok) {
      const d = await r.json()
      if (d.snapshot) setSnap(d.snapshot)
      setStatusMsg(`Cancelled ${orderId}`)
    }
  }

  const closePos = async (sym: string, fraction: number) => {
    const r = await fetch(apiUrl(`/api/broker/positions/${encodeURIComponent(sym)}/close`), {
      method: 'POST',
      headers: headers(),
      body: JSON.stringify({ fraction, price: sym === symbol && currentPrice > 0 ? currentPrice : undefined }),
    })
    if (r.ok) {
      const d = await r.json()
      if (d.snapshot) setSnap(d.snapshot)
      setStatusMsg(fraction < 1 ? `Scaled out ${Math.round(fraction * 100)}% of ${sym}` : `Closed ${sym}`)
    }
  }

  const flattenAll = async () => {
    const r = await fetch(apiUrl(`/api/broker/flatten`), {
      method: 'POST',
      headers: headers(),
    })
    if (r.ok) {
      const d = await r.json()
      if (d.snapshot) setSnap(d.snapshot)
      setStatusMsg(`Flattened all positions & cancelled ${d.cancelled_orders} working orders`)
    }
  }

  return (
    <div className="v6-panel">
      <div className="v6-panel-head">
        <h4>Pro Paper Broker (SQLite Persisted)</h4>
        <button className="btn-danger" onClick={flattenAll} disabled={busy}>
          Flatten All
        </button>
      </div>

      {snap && (
        <div className="sandbox-metrics">
          <div>
            <span>Equity</span>
            <b>${snap.equity.toFixed(2)}</b>
          </div>
          <div>
            <span>Cash</span>
            <b>${snap.cash.toFixed(2)}</b>
          </div>
          <div>
            <span>Unrealized</span>
            <b className={snap.unrealized_pnl >= 0 ? 'pos' : 'neg'}>
              {snap.unrealized_pnl >= 0 ? '+' : ''}${snap.unrealized_pnl.toFixed(2)}
            </b>
          </div>
          <div>
            <span>Realized</span>
            <b className={snap.realized_pnl >= 0 ? 'pos' : 'neg'}>
              {snap.realized_pnl >= 0 ? '+' : ''}${snap.realized_pnl.toFixed(2)}
            </b>
          </div>
          <div>
            <span>Maker / Taker</span>
            <b>
              {snap.maker_fee_bps}/{snap.taker_fee_bps} bps
            </b>
          </div>
          <div>
            <span>Drawdown</span>
            <b className={(snap.drawdown_pct || 0) > 0 ? 'neg' : 'pos'}>
              {(snap.drawdown_pct ?? 0).toFixed(2)}%
            </b>
          </div>
          <div>
            <span>Max DD</span>
            <b>{(snap.max_drawdown_pct ?? 0).toFixed(2)}%</b>
          </div>
          <div>
            <span>Day realized</span>
            <b className={(snap.daily_realized_pnl || 0) >= 0 ? 'pos' : 'neg'}>
              {(snap.daily_realized_pnl || 0) >= 0 ? '+' : ''}${(snap.daily_realized_pnl ?? 0).toFixed(2)}
            </b>
          </div>
          <div>
            <span>Win rate</span>
            <b>
              {snap.closed_trade_count
                ? `${((snap.win_rate || 0) * 100).toFixed(1)}% (${snap.closed_trade_count})`
                : '—'}
            </b>
          </div>
        </div>
      )}

      <div className="alert-form">
        <div className="form-row">
          <select value={side} onChange={e => setSide(e.target.value as 'long' | 'short')}>
            <option value="long">BUY / LONG</option>
            <option value="short">SELL / SHORT</option>
          </select>
          <select value={orderType} onChange={e => setOrderType(e.target.value as 'market' | 'limit' | 'stop_limit' | 'bracket')}>
            <option value="market">Market</option>
            <option value="limit">Limit</option>
            <option value="stop_limit">Stop-Limit</option>
            <option value="bracket">Bracket (TP/SL)</option>
          </select>
          <input value={qty} onChange={e => setQty(e.target.value)} placeholder="Qty" title="Order Quantity" />
        </div>
        <div className="form-row">
          {(orderType === 'limit' || orderType === 'stop_limit' || orderType === 'bracket') && (
            <input value={limitPrice} onChange={e => setLimitPrice(e.target.value)} placeholder="Limit px (opt for mkt bracket)" />
          )}
          {orderType === 'stop_limit' && (
            <input value={stopPrice} onChange={e => setStopPrice(e.target.value)} placeholder="Stop trigger px" />
          )}
        </div>
        <div className="form-row">
          <input value={takeProfit} onChange={e => setTakeProfit(e.target.value)} placeholder="Take Profit px" />
          <input value={stopLoss} onChange={e => setStopLoss(e.target.value)} placeholder="Stop Loss px" />
          <input value={trailingPct} onChange={e => setTrailingPct(e.target.value)} placeholder="Trail %" />
        </div>
        <button className="btn-primary" onClick={submitOrder} disabled={busy}>
          {busy ? 'Submitting…' : `Submit Paper ${orderType.toUpperCase()} (${symbol})`}
        </button>
        {statusMsg && <div className="muted-tiny">{statusMsg}</div>}
      </div>

      <h5>Open Positions ({snap?.positions.length ?? 0})</h5>
      <div className="attr-list">
        {(snap?.positions || []).map(p => (
          <div key={p.symbol} className="attr-row">
            <div>
              <b>
                {p.symbol} {p.side.toUpperCase()}
              </b>{' '}
              <span className="muted-tiny">
                {p.qty} @ {p.entry_price.toFixed(2)} (mark {p.mark_price.toFixed(2)})
              </span>
              <div className="muted-tiny">
                {p.stop_loss ? `SL ${p.stop_loss.toFixed(2)} ` : ''}
                {p.take_profit ? `TP ${p.take_profit.toFixed(2)} ` : ''}
                {p.trailing_stop_pct ? `Trail ${p.trailing_stop_pct}%` : ''}
              </div>
            </div>
            <div style={{ display: 'flex', gap: 4, alignItems: 'center' }}>
              <span className={p.unrealized_pnl >= 0 ? 'pos' : 'neg'}>
                {p.unrealized_pnl >= 0 ? '+' : ''}${p.unrealized_pnl.toFixed(2)}
              </span>
              <button className="btn-xs" onClick={() => closePos(p.symbol, 0.5)} title="Scale out 50%">
                50%
              </button>
              <button className="btn-xs" onClick={() => closePos(p.symbol, 1.0)} title="Close full position">
                Close
              </button>
            </div>
          </div>
        ))}
        {(!snap || snap.positions.length === 0) && <div className="muted-tiny">No open paper positions.</div>}
      </div>

      <h5>Working Orders ({snap?.working_orders.length ?? 0})</h5>
      <div className="attr-list">
        {(snap?.working_orders || []).map(o => (
          <div key={o.id} className="attr-row">
            <span>
              <b>
                {o.symbol} {o.order_type.toUpperCase()} {o.side.toUpperCase()}
              </b>{' '}
              <span className="muted-tiny">
                qty {o.qty} {o.limit_price ? `@ ${o.limit_price}` : ''} {o.stop_price ? `stp ${o.stop_price}` : ''}
              </span>
            </span>
            <button className="btn-xs" onClick={() => cancelOrder(o.id)}>
              Cancel
            </button>
          </div>
        ))}
        {(!snap || snap.working_orders.length === 0) && <div className="muted-tiny">No working limit/stop orders.</div>}
      </div>

      <h5>Persisted Closed Trades ({snap?.closed_trades.length ?? 0})</h5>
      <div className="attr-list">
        {(snap?.closed_trades || []).slice(0, 6).map(t => (
          <div key={t.id} className="attr-row">
            <span>
              <b>{t.symbol}</b>{' '}
              <span className="muted-tiny">
                {t.side} · {t.reason} · {t.session}/{t.regime}
              </span>
            </span>
            <span className={t.net_pnl >= 0 ? 'pos' : 'neg'}>
              {t.net_pnl >= 0 ? '+' : ''}${t.net_pnl.toFixed(2)}
            </span>
          </div>
        ))}
      </div>
    </div>
  )
}
