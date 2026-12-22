import { useEffect, useRef, useState } from 'react'
import type { MarketProfile } from './types'

const API = import.meta.env.VITE_API_URL ?? ''

type Props = {
  symbol: string
  onSelectMarket: (profile: MarketProfile) => void
}

const DEFAULT_GROUPS: Record<string, MarketProfile[]> = {
  Crypto: [
    { symbol: 'BTCUSDT', name: 'Bitcoin / USDT', asset_class: 'crypto', group_label: 'Crypto', feed_provider: 'binance', fee_bps: 10, slippage_bps: 5, session_schedule: '24/7', supports_live_ws: true },
    { symbol: 'ETHUSDT', name: 'Ethereum / USDT', asset_class: 'crypto', group_label: 'Crypto', feed_provider: 'binance', fee_bps: 10, slippage_bps: 5, session_schedule: '24/7', supports_live_ws: true },
    { symbol: 'SOLUSDT', name: 'Solana / USDT', asset_class: 'crypto', group_label: 'Crypto', feed_provider: 'binance', fee_bps: 10, slippage_bps: 5, session_schedule: '24/7', supports_live_ws: true },
  ],
  'US Stocks & ETFs': [
    { symbol: 'SPY', name: 'SPDR S&P 500 ETF', asset_class: 'equity', group_label: 'US Stocks & ETFs', feed_provider: 'yahoo_finance', fee_bps: 2, slippage_bps: 3, session_schedule: 'US 09:30-16:00 ET', supports_live_ws: false },
    { symbol: 'QQQ', name: 'Invesco QQQ Trust', asset_class: 'equity', group_label: 'US Stocks & ETFs', feed_provider: 'yahoo_finance', fee_bps: 2, slippage_bps: 3, session_schedule: 'US 09:30-16:00 ET', supports_live_ws: false },
    { symbol: 'NVDA', name: 'NVIDIA Corp.', asset_class: 'equity', group_label: 'US Stocks & ETFs', feed_provider: 'yahoo_finance', fee_bps: 2, slippage_bps: 3, session_schedule: 'US 09:30-16:00 ET', supports_live_ws: false },
    { symbol: 'AAPL', name: 'Apple Inc.', asset_class: 'equity', group_label: 'US Stocks & ETFs', feed_provider: 'yahoo_finance', fee_bps: 2, slippage_bps: 3, session_schedule: 'US 09:30-16:00 ET', supports_live_ws: false },
    { symbol: 'TSLA', name: 'Tesla Inc.', asset_class: 'equity', group_label: 'US Stocks & ETFs', feed_provider: 'yahoo_finance', fee_bps: 2, slippage_bps: 3, session_schedule: 'US 09:30-16:00 ET', supports_live_ws: false },
  ],
  'FX & Metals': [
    { symbol: 'EURUSD=X', name: 'EUR / USD Spot FX', asset_class: 'fx_metals', group_label: 'FX & Metals', feed_provider: 'yahoo_finance', fee_bps: 0, slippage_bps: 1.5, session_schedule: 'FX 24/5', supports_live_ws: false },
    { symbol: 'GBPUSD=X', name: 'GBP / USD Spot FX', asset_class: 'fx_metals', group_label: 'FX & Metals', feed_provider: 'yahoo_finance', fee_bps: 0, slippage_bps: 1.5, session_schedule: 'FX 24/5', supports_live_ws: false },
    { symbol: 'GC=F', name: 'Gold Futures (COMEX)', asset_class: 'fx_metals', group_label: 'FX & Metals', feed_provider: 'yahoo_finance', fee_bps: 0, slippage_bps: 1.5, session_schedule: 'Futures 23/5', supports_live_ws: false },
  ],
}

export function SymbolSearchBar({ symbol, onSelectMarket }: Props) {
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const [groups, setGroups] = useState<Record<string, MarketProfile[]>>(DEFAULT_GROUPS)
  const [activeProfile, setActiveProfile] = useState<MarketProfile | null>(null)
  const boxRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    fetch(`${API}/api/markets/profile?symbol=${encodeURIComponent(symbol)}`)
      .then(r => (r.ok ? r.json() : null))
      .then((p: MarketProfile | null) => {
        if (p) setActiveProfile(p)
      })
      .catch(() => {})
  }, [symbol])

  useEffect(() => {
    if (!open) return
    const ctrl = new AbortController()
    fetch(`${API}/api/markets/search?q=${encodeURIComponent(query)}`, { signal: ctrl.signal })
      .then(r => (r.ok ? r.json() : null))
      .then((data: { groups?: Record<string, MarketProfile[]> } | null) => {
        if (data?.groups) setGroups(data.groups)
      })
      .catch(() => {})
    return () => ctrl.abort()
  }, [open, query])

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (boxRef.current && !boxRef.current.contains(e.target as Node)) {
        setOpen(false)
      }
    }
    document.addEventListener('mousedown', onDocClick)
    return () => document.removeEventListener('mousedown', onDocClick)
  }, [])

  const pick = (m: MarketProfile) => {
    setOpen(false)
    setQuery('')
    setActiveProfile(m)
    onSelectMarket(m)
  }

  const handleEnter = () => {
    const trimmed = query.trim().toUpperCase()
    if (!trimmed) return
    for (const items of Object.values(groups)) {
      const hit = items.find(i => i.symbol.toUpperCase() === trimmed)
      if (hit) {
        pick(hit)
        return
      }
    }
    // Load custom ticker profile from backend
    fetch(`${API}/api/markets/profile?symbol=${encodeURIComponent(trimmed)}`)
      .then(r => (r.ok ? r.json() : null))
      .then((p: MarketProfile | null) => {
        if (p) pick(p)
      })
      .catch(() => {})
  }

  return (
    <div className="symbol-search-wrap" ref={boxRef} data-testid="symbol-search">
      <button
        type="button"
        className="symbol-search-trigger"
        onClick={() => setOpen(o => !o)}
        title="Search Crypto, US Stocks/ETFs, or FX/Metals"
      >
        <b>{symbol}</b>
        <span className="market-class-pill">
          {activeProfile?.asset_class === 'equity'
            ? 'STOCK'
            : activeProfile?.asset_class === 'fx_metals'
              ? 'FX/METAL'
              : 'CRYPTO'}
        </span>
        <span className="muted-tiny">▾</span>
      </button>
      {open && (
        <div className="symbol-search-popover">
          <input
            type="text"
            autoFocus
            value={query}
            onChange={e => setQuery(e.target.value)}
            onKeyDown={e => {
              if (e.key === 'Enter') handleEnter()
              if (e.key === 'Escape') setOpen(false)
            }}
            placeholder="Search or type ticker (BTCUSDT, SPY, NVDA, EURUSD=X, GC=F)..."
            className="symbol-search-input"
          />
          <div className="symbol-search-groups">
            {Object.entries(groups).map(([groupName, items]) =>
              items.length === 0 ? null : (
                <div key={groupName} className="symbol-group">
                  <div className="symbol-group-title">{groupName}</div>
                  {items.map(m => (
                    <button
                      key={`${groupName}-${m.symbol}`}
                      type="button"
                      className={`symbol-option ${m.symbol === symbol ? 'active' : ''}`}
                      onClick={() => pick(m)}
                    >
                      <span>
                        <b>{m.symbol}</b> <span className="muted-tiny">{m.name}</span>
                      </span>
                      <span className="muted-tiny">
                        {m.fee_bps}+{m.slippage_bps}bps
                      </span>
                    </button>
                  ))}
                </div>
              )
            )}
          </div>
        </div>
      )}
    </div>
  )
}
