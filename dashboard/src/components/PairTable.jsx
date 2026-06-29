const PAIRS = ['GBPUSD', 'EURJPY', 'USDCAD', 'EURUSD', 'USDJPY']

function Bar({ value, max, color }) {
  const pct = max ? Math.abs(value) / Math.abs(max) * 100 : 0
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
      <div style={{ flex: 1, height: 4, background: 'var(--border)', borderRadius: 2, overflow: 'hidden' }}>
        <div style={{ width: `${pct}%`, height: '100%', background: color, borderRadius: 2 }} />
      </div>
    </div>
  )
}

export default function PairTable({ pairStats }) {
  if (!pairStats?.length) return null

  const maxWr = Math.max(...pairStats.map(p => p.win_rate))
  const maxPf = Math.max(...pairStats.map(p => p.profit_factor))
  const maxSh = Math.max(...pairStats.map(p => p.sharpe))

  return (
    <div style={{ overflowX: 'auto' }}>
      <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
        <thead>
          <tr style={{ borderBottom: '1px solid var(--border)' }}>
            {['Pair','Trades','Win Rate','Profit Factor','Sharpe','Ann Return','Max DD','Model'].map(h => (
              <th key={h} style={{ padding: '8px 10px', textAlign: 'left', color: 'var(--text-3)',
                                   fontWeight: 500, whiteSpace: 'nowrap' }}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {pairStats.map((p, i) => {
            const wr   = (p.win_rate * 100).toFixed(1)
            const wrOk = p.win_rate >= 0.60
            return (
              <tr key={i} style={{ borderBottom: '1px solid var(--border)',
                                   transition: 'background 0.15s' }}
                  onMouseEnter={e => e.currentTarget.style.background = 'var(--bg-card2)'}
                  onMouseLeave={e => e.currentTarget.style.background = 'transparent'}>
                <td style={{ padding: '10px', fontWeight: 600 }}>
                  {PAIRS[i] || p.pair}
                </td>
                <td style={{ padding: '10px', fontFamily: 'JetBrains Mono', color: 'var(--text-2)' }}>
                  {p.n_trades}
                </td>
                <td style={{ padding: '10px' }}>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
                    <span style={{ color: wrOk ? 'var(--green)' : 'var(--yellow)', fontWeight: 600,
                                   fontFamily: 'JetBrains Mono' }}>
                      {wr}%
                    </span>
                    <Bar value={p.win_rate} max={maxWr}
                         color={wrOk ? 'var(--green)' : 'var(--yellow)'} />
                  </div>
                </td>
                <td style={{ padding: '10px' }}>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
                    <span style={{ fontFamily: 'JetBrains Mono',
                                   color: p.profit_factor >= 1.5 ? 'var(--green)' : 'var(--text-2)' }}>
                      {p.profit_factor.toFixed(2)}
                    </span>
                    <Bar value={p.profit_factor} max={maxPf} color="var(--blue)" />
                  </div>
                </td>
                <td style={{ padding: '10px' }}>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
                    <span style={{ fontFamily: 'JetBrains Mono',
                                   color: p.sharpe >= 1.5 ? 'var(--green)' : 'var(--text-2)' }}>
                      {p.sharpe.toFixed(2)}
                    </span>
                    <Bar value={p.sharpe} max={maxSh} color="var(--purple)" />
                  </div>
                </td>
                <td style={{ padding: '10px', fontFamily: 'JetBrains Mono',
                             color: p.ann_ret >= 0 ? 'var(--green)' : 'var(--red)' }}>
                  {p.ann_ret >= 0 ? '+' : ''}{p.ann_ret.toFixed(2)}%
                </td>
                <td style={{ padding: '10px', fontFamily: 'JetBrains Mono', color: 'var(--red)' }}>
                  {p.max_dd.toFixed(2)}%
                </td>
                <td style={{ padding: '10px', color: 'var(--text-3)', fontSize: 11 }}>
                  {p.model}
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
