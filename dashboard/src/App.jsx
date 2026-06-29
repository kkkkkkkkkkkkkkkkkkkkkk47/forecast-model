import { useState } from 'react'
import { RefreshCw, Zap, Activity, BarChart2, List, AlertCircle, TrendingUp, TrendingDown } from 'lucide-react'
import { useData } from './hooks/useData'
import TrailXCard  from './components/TrailXCard'
import SignalCard  from './components/SignalCard'
import EquityChart from './components/EquityChart'
import PairTable   from './components/PairTable'
import TradeLog    from './components/TradeLog'
import StatTile    from './components/StatTile'

const TABS = [
  { id: 'trailx',    label: 'TrailX Dashboard', icon: Zap },
  { id: 'signals',   label: 'Signal Cards',     icon: Activity },
  { id: 'portfolio', label: 'Portfolio',         icon: BarChart2 },
  { id: 'trades',    label: 'Trade Log',         icon: List },
]

function Card({ title, children, style = {} }) {
  return (
    <div style={{ background:'var(--bg-card)', border:'1px solid var(--border)',
                  borderRadius:'var(--radius)', overflow:'hidden', ...style }}>
      {title && (
        <div style={{ padding:'10px 16px', borderBottom:'1px solid var(--border)',
                      fontSize:11, fontWeight:700, color:'var(--text-2)',
                      textTransform:'uppercase', letterSpacing:'0.07em' }}>
          {title}
        </div>
      )}
      <div style={{ padding:16 }}>{children}</div>
    </div>
  )
}

function nextTradingDays(n) {
  const days = []
  let d = new Date()
  while (days.length < n) {
    d = new Date(d.getTime() + 86400000)
    if (d.getDay() !== 0 && d.getDay() !== 6) days.push(d.toISOString().slice(0, 10))
  }
  return days
}

export default function App() {
  const [tab, setTab] = useState('trailx')
  const { signals, equity, trades, pairStats, trailx, loading, error, lastFetch, refresh } = useData()

  const active   = signals.filter(s => s.signal !== 'FLAT')
  const flat     = signals.filter(s => s.signal === 'FLAT')
  const longSig  = active.filter(s => s.signal === 'LONG').length
  const shortSig = active.filter(s => s.signal === 'SHORT').length

  const lastEq   = equity[equity.length - 1]
  const firstEq  = equity[0]
  const totalRet = firstEq ? ((lastEq?.equity / firstEq?.equity) - 1) * 100 : 0
  const maxEq    = equity.length ? Math.max(...equity.map(e => e.equity)) : 100000
  const minEq    = equity.length ? Math.min(...equity.map(e => e.equity)) : 100000
  const maxDD    = maxEq ? ((minEq - maxEq) / maxEq * 100) : 0
  const avgWR    = pairStats.length
    ? (pairStats.reduce((s, p) => s + p.win_rate, 0) / pairStats.length * 100).toFixed(1)
    : '--'

  const today    = new Date().toLocaleDateString('en-GB',
    { weekday:'long', day:'numeric', month:'long', year:'numeric' })
  const dataDate = signals[0]?.data_as_of || '--'

  return (
    <div style={{ minHeight:'100vh', display:'flex', flexDirection:'column' }}>

      {/* ── Top bar ── */}
      <header style={{
        background:'var(--bg-card)', borderBottom:'1px solid var(--border)',
        padding:'0 24px', display:'flex', alignItems:'center',
        justifyContent:'space-between', height:54, flexShrink:0,
      }}>
        <div style={{ display:'flex', alignItems:'center', gap:12 }}>
          <div style={{ width:32, height:32, background:'var(--accent)', borderRadius:8,
                        display:'flex', alignItems:'center', justifyContent:'center',
                        fontSize:16, color:'#fff', fontWeight:900 }}>⟁</div>
          <div>
            <div style={{ fontWeight:800, fontSize:14 }}>TrailX FX Operational Dashboard</div>
            <div style={{ fontSize:10, color:'var(--text-3)' }}>
              Quantamental Decision Engine · AAIM Model v5
            </div>
          </div>
        </div>

        <nav style={{ display:'flex', gap:2 }}>
          {TABS.map(({ id, label, icon: Icon }) => (
            <button key={id} onClick={() => setTab(id)} style={{
              display:'flex', alignItems:'center', gap:6, padding:'7px 14px',
              borderRadius:6, border:'none', cursor:'pointer', fontSize:12, fontWeight:500,
              background: tab === id ? 'var(--accent)' : 'transparent',
              color: tab === id ? '#fff' : 'var(--text-2)', transition:'all 0.15s',
            }}>
              <Icon size={13}/>{label}
            </button>
          ))}
        </nav>

        <div style={{ display:'flex', alignItems:'center', gap:12 }}>
          <div style={{ fontSize:10, color:'var(--text-3)', textAlign:'right' }}>
            <div style={{ fontWeight:600, color:'var(--text-2)' }}>{today}</div>
            <div>Data: {dataDate} · {lastFetch ? lastFetch.toLocaleTimeString() : '--'}</div>
          </div>
          <button onClick={refresh} style={{
            background:'var(--bg-card2)', border:'1px solid var(--border)',
            borderRadius:6, padding:'7px 9px', cursor:'pointer', color:'var(--text-2)',
            display:'flex', alignItems:'center',
          }}>
            <RefreshCw size={13} style={{ animation: loading ? 'spin 1s linear infinite' : 'none' }} />
          </button>
        </div>
      </header>

      {/* Error banner */}
      {error && (
        <div style={{ background:'var(--red-dim)', borderBottom:'1px solid var(--red)',
                      padding:'10px 24px', display:'flex', alignItems:'center', gap:8,
                      fontSize:12, color:'var(--red)' }}>
          <AlertCircle size={14}/>
          {error} — Run:
          <code style={{ background:'#00000040', padding:'2px 8px', borderRadius:4,
                         fontFamily:'JetBrains Mono', fontSize:11 }}>
            python3 api_server.py
          </code>
        </div>
      )}

      <main style={{ flex:1, padding:'20px 24px', overflowY:'auto' }}>

        {/* Stats row */}
        <div style={{ display:'grid', gridTemplateColumns:'repeat(6,1fr)', gap:10, marginBottom:20 }}>
          <StatTile icon="📡" label="Active Signals"    value={active.length}
            sub={`${longSig} LONG · ${shortSig} SHORT`}
            color={active.length ? 'var(--green)' : 'var(--text-2)'} />
          <StatTile icon="📈" label="Portfolio Return"
            value={`${totalRet >= 0 ? '+' : ''}${totalRet.toFixed(2)}%`}
            sub="Since Jan 2023" color={totalRet >= 0 ? 'var(--green)' : 'var(--red)'} />
          <StatTile icon="📉" label="Max Drawdown"     value={`${maxDD.toFixed(2)}%`}
            sub="Peak to trough"  color="var(--red)" />
          <StatTile icon="🎯" label="Avg Win Rate"     value={`${avgWR}%`}
            sub="All pairs"       color="var(--green)" />
          <StatTile icon="⏱"  label="Hold Period"      value="5 days"
            sub="Fixed time exit" />
          <StatTile icon="🔒" label="Risk / Trade"     value="1%"
            sub="10x lev · $10k notional" />
        </div>

        {/* ── TRAILX TAB ── */}
        {tab === 'trailx' && (
          <div>
            {trailx.length === 0 && !loading && (
              <div style={{ textAlign:'center', padding:60, color:'var(--text-3)' }}>
                <div style={{ fontSize:40, marginBottom:12 }}>⟁</div>
                <div>TrailX data loading or API unreachable.</div>
              </div>
            )}

            {/* Active signal summary banner */}
            {active.length > 0 && (
              <div style={{ marginBottom:16, background:'var(--bg-card)',
                            border:'1px solid var(--border)', borderRadius:'var(--radius)',
                            padding:'12px 16px' }}>
                <div style={{ fontSize:10, fontWeight:700, color:'var(--text-3)',
                              textTransform:'uppercase', letterSpacing:'0.08em', marginBottom:10 }}>
                  Today's Actionable Signals
                </div>
                <div style={{ display:'flex', gap:8, flexWrap:'wrap' }}>
                  {active.map(s => {
                    const isLong  = s.signal === 'LONG'
                    const color   = isLong ? 'var(--green)' : 'var(--red)'
                    const bgColor = isLong ? 'var(--green-dim)' : 'var(--red-dim)'
                    return (
                      <div key={s.pair} style={{
                        display:'flex', alignItems:'center', gap:10, flex:1, minWidth:260,
                        background:bgColor, border:`1px solid ${color}44`,
                        borderRadius:7, padding:'10px 14px',
                      }}>
                        <div style={{ display:'flex', alignItems:'center', gap:6 }}>
                          {isLong ? <TrendingUp size={14} color={color}/>
                                  : <TrendingDown size={14} color={color}/>}
                          <span style={{ fontWeight:800, color, fontSize:14 }}>{s.pair}</span>
                        </div>
                        <div style={{ display:'flex', gap:16, flex:1, flexWrap:'wrap' }}>
                          {[
                            ['Action',  isLong ? '▲ BUY' : '▼ SELL', color],
                            ['Entry',   s.entry_date, 'var(--text-1)'],
                            ['Exit',    s.exit_date,  'var(--yellow)'],
                            ['Hold',    '5 trading days', 'var(--text-2)'],
                            ['WR',      `${s.model_wr_pct}%`, 'var(--green)'],
                          ].map(([l, v, c]) => (
                            <div key={l}>
                              <div style={{ fontSize:9, color:'var(--text-3)',
                                            textTransform:'uppercase', letterSpacing:'0.06em',
                                            marginBottom:1 }}>{l}</div>
                              <div style={{ fontSize:12, fontWeight:600, color:c }}>{v}</div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )
                  })}
                </div>
                {flat.length > 0 && (
                  <div style={{ marginTop:8, fontSize:10, color:'var(--text-3)' }}>
                    No trade: {flat.map(s => s.pair).join(' · ')}
                  </div>
                )}
              </div>
            )}

            {/* TrailX cards grid */}
            <div style={{ display:'grid', gridTemplateColumns:'1fr 1fr', gap:14 }}>
              {trailx.filter(d => !d.error).map(d => (
                <TrailXCard key={d.pair} d={d} />
              ))}
            </div>
          </div>
        )}

        {/* ── SIGNALS TAB ── */}
        {tab === 'signals' && (
          <div style={{ display:'flex', flexDirection:'column', gap:16 }}>
            {active.length > 0 && (
              <div>
                <div style={{ fontSize:11, fontWeight:700, color:'var(--text-3)',
                              textTransform:'uppercase', letterSpacing:'0.08em', marginBottom:12 }}>
                  🟢 Active Signals — Enter Today
                </div>
                <div style={{ display:'grid',
                              gridTemplateColumns:`repeat(${Math.min(active.length,2)},1fr)`,
                              gap:14 }}>
                  {active.map(s => <SignalCard key={s.pair} s={s} />)}
                </div>
              </div>
            )}
            {flat.length > 0 && (
              <div>
                <div style={{ fontSize:11, fontWeight:700, color:'var(--text-3)',
                              textTransform:'uppercase', letterSpacing:'0.08em', marginBottom:12 }}>
                  ⚪ No Trade Today
                </div>
                <div style={{ display:'grid', gridTemplateColumns:'repeat(3,1fr)', gap:10 }}>
                  {flat.map(s => <SignalCard key={s.pair} s={s} />)}
                </div>
              </div>
            )}
            {/* Risk rules */}
            <Card title="Standard Trading Rules">
              <div style={{ display:'grid', gridTemplateColumns:'1fr 1fr', gap:16 }}>
                <div>
                  <div style={{ fontSize:11, fontWeight:600, color:'var(--text-2)', marginBottom:8 }}>
                    Hold Schedule
                  </div>
                  {[['Entry', new Date().toISOString().slice(0,10), 'var(--green)'],
                    ...nextTradingDays(4).map((d,i) => [`Day ${i+1}`, d, 'var(--text-2)']),
                    ['Exit (Day 5)', nextTradingDays(5)[4], 'var(--yellow)']
                  ].map(([l,v,c]) => (
                    <div key={l} style={{ display:'flex', justifyContent:'space-between',
                                          padding:'4px 8px', marginBottom:3,
                                          background:'var(--bg-base)', borderRadius:4 }}>
                      <span style={{ fontSize:11, color:'var(--text-3)' }}>{l}</span>
                      <span style={{ fontSize:11, fontFamily:'JetBrains Mono', color:c }}>{v}</span>
                    </div>
                  ))}
                </div>
                <div>
                  <div style={{ fontSize:11, fontWeight:600, color:'var(--text-2)', marginBottom:8 }}>
                    Position Rules
                  </div>
                  {[['Risk/trade','1% equity'],['Leverage','10x'],['Notional ($100k)','$10,000'],
                    ['Size','1.0 mini lot'],['Stop-loss','None (time exit)'],
                    ['Max open','5 pairs'],['Corr rule','GBPUSD+EURUSD → 0.5x each']
                  ].map(([l,v]) => (
                    <div key={l} style={{ display:'flex', justifyContent:'space-between',
                                          padding:'4px 0', borderBottom:'1px solid var(--border)' }}>
                      <span style={{ fontSize:11, color:'var(--text-3)' }}>{l}</span>
                      <span style={{ fontSize:11 }}>{v}</span>
                    </div>
                  ))}
                </div>
              </div>
            </Card>
          </div>
        )}

        {/* ── PORTFOLIO TAB ── */}
        {tab === 'portfolio' && (
          <div style={{ display:'flex', flexDirection:'column', gap:16 }}>
            <Card title="Portfolio Equity Curve — Jan 2023 to Present">
              <EquityChart data={equity} />
            </Card>
            <Card title="Per-Pair Performance">
              <PairTable pairStats={pairStats} />
            </Card>
          </div>
        )}

        {/* ── TRADES TAB ── */}
        {tab === 'trades' && (
          <div style={{ display:'flex', flexDirection:'column', gap:16 }}>
            {trades.length > 0 && (() => {
              const wins    = trades.filter(t => t.pnl > 0)
              const losses  = trades.filter(t => t.pnl <= 0)
              const wr      = wins.length / trades.length * 100
              const avgWin  = wins.length   ? wins.reduce((s,t)=>s+t.pnl,0)/wins.length   : 0
              const avgLoss = losses.length ? losses.reduce((s,t)=>s+t.pnl,0)/losses.length : 0
              const totalPnl= trades.reduce((s,t)=>s+t.pnl,0)
              return (
                <div style={{ display:'grid', gridTemplateColumns:'repeat(5,1fr)', gap:10 }}>
                  <StatTile label="Trades" value={trades.length} sub="Last 100 shown" />
                  <StatTile label="Win Rate" value={`${wr.toFixed(1)}%`}
                    color={wr >= 60 ? 'var(--green)' : 'var(--yellow)'} />
                  <StatTile label="Avg Win"  value={`$${Math.round(avgWin)}`}  color="var(--green)" />
                  <StatTile label="Avg Loss" value={`$${Math.round(avgLoss)}`} color="var(--red)" />
                  <StatTile label="Total P&L"
                    value={`${totalPnl >= 0 ? '+' : ''}$${Math.round(totalPnl)}`}
                    color={totalPnl >= 0 ? 'var(--green)' : 'var(--red)'} />
                </div>
              )
            })()}
            <Card title="Recent Trades (last 30)">
              <TradeLog trades={trades} />
            </Card>
          </div>
        )}
      </main>

      <footer style={{ borderTop:'1px solid var(--border)', padding:'8px 24px',
                       display:'flex', justifyContent:'space-between',
                       fontSize:10, color:'var(--text-3)', flexShrink:0 }}>
        <span>TrailX FX Operational Dashboard · AAIM Model v5 · XGBoost + RF + LR + Extra Trees</span>
        <span>Train: Jan 2015–Jan 2023 · Test: Jan 2023–Jun 2026 · Avg WR 64.6% · Sharpe 2.29</span>
      </footer>

      <style>{`
        @keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
      `}</style>
    </div>
  )
}
