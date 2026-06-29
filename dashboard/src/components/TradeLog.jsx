import { TrendingUp, TrendingDown } from 'lucide-react'

export default function TradeLog({ trades }) {
  if (!trades?.length) return (
    <div style={{ color: 'var(--text-3)', padding: 16, textAlign: 'center' }}>No trades</div>
  )

  const recent = [...trades].reverse().slice(0, 30)

  return (
    <div style={{ overflowY: 'auto', maxHeight: 340 }}>
      <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 11 }}>
        <thead style={{ position: 'sticky', top: 0, background: 'var(--bg-card)' }}>
          <tr style={{ borderBottom: '1px solid var(--border)' }}>
            {['Entry','Exit','Pair','Dir','P&L','Prob'].map(h => (
              <th key={h} style={{ padding: '8px 8px', textAlign: 'left',
                                   color: 'var(--text-3)', fontWeight: 500 }}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {recent.map((t, i) => {
            const isWin  = t.pnl > 0
            const isLong = t.direction === 'LONG'
            return (
              <tr key={i} style={{ borderBottom: '1px solid var(--border)',
                                   opacity: i > 15 ? 0.5 : 1 }}>
                <td style={{ padding: '6px 8px', color: 'var(--text-2)', fontFamily: 'JetBrains Mono' }}>
                  {t.entry_date?.slice(0, 10)}
                </td>
                <td style={{ padding: '6px 8px', color: 'var(--text-2)', fontFamily: 'JetBrains Mono' }}>
                  {t.exit_date?.slice(0, 10)}
                </td>
                <td style={{ padding: '6px 8px', fontWeight: 600 }}>{t.pair}</td>
                <td style={{ padding: '6px 8px' }}>
                  <span style={{ display: 'flex', alignItems: 'center', gap: 4,
                                 color: isLong ? 'var(--green)' : 'var(--red)' }}>
                    {isLong ? <TrendingUp size={11}/> : <TrendingDown size={11}/>}
                    {t.direction}
                  </span>
                </td>
                <td style={{ padding: '6px 8px', fontFamily: 'JetBrains Mono',
                             fontWeight: 600, color: isWin ? 'var(--green)' : 'var(--red)' }}>
                  {t.pnl >= 0 ? '+' : ''}${Math.round(t.pnl)}
                </td>
                <td style={{ padding: '6px 8px', fontFamily: 'JetBrains Mono',
                             color: t.prob > 0.5 ? 'var(--green)' : 'var(--red)' }}>
                  {(t.prob * 100).toFixed(0)}%
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
