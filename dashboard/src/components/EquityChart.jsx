import { AreaChart, Area, XAxis, YAxis, Tooltip, ResponsiveContainer, ReferenceLine } from 'recharts'

const CustomTooltip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null
  const eq  = payload.find(p => p.dataKey === 'equity')
  const dd  = payload.find(p => p.dataKey === 'drawdown')
  return (
    <div style={{ background: 'var(--bg-card2)', border: '1px solid var(--border-hi)',
                  borderRadius: 6, padding: '8px 12px', fontSize: 11 }}>
      <div style={{ color: 'var(--text-2)', marginBottom: 4 }}>{label}</div>
      {eq && <div style={{ color: 'var(--green)' }}>Equity ${Number(eq.value).toLocaleString()}</div>}
      {dd && <div style={{ color: 'var(--red)', marginTop: 2 }}>DD {Number(dd.value).toFixed(2)}%</div>}
    </div>
  )
}

export default function EquityChart({ data }) {
  if (!data?.length) return (
    <div style={{ height: 220, display: 'flex', alignItems: 'center',
                  justifyContent: 'center', color: 'var(--text-3)' }}>
      No equity data
    </div>
  )

  const latest    = data[data.length - 1]?.equity ?? 100000
  const start     = data[0]?.equity ?? 100000
  const totalRet  = ((latest / start) - 1) * 100
  const minEq     = Math.min(...data.map(d => d.equity))
  const maxEq     = Math.max(...data.map(d => d.equity))

  // Thin data for performance
  const step    = Math.max(1, Math.floor(data.length / 300))
  const display = data.filter((_, i) => i % step === 0 || i === data.length - 1)

  return (
    <div>
      {/* Stats row */}
      <div style={{ display: 'flex', gap: 24, marginBottom: 12, flexWrap: 'wrap' }}>
        {[
          ['Current Equity', `$${Math.round(latest).toLocaleString()}`, 'var(--text-1)'],
          ['Total Return',   `${totalRet >= 0 ? '+' : ''}${totalRet.toFixed(2)}%`,
                              totalRet >= 0 ? 'var(--green)' : 'var(--red)'],
          ['Peak',           `$${Math.round(maxEq).toLocaleString()}`, 'var(--text-2)'],
        ].map(([label, value, color]) => (
          <div key={label}>
            <div style={{ fontSize: 10, color: 'var(--text-3)', marginBottom: 2 }}>{label}</div>
            <div style={{ fontSize: 14, fontWeight: 600, color }}>{value}</div>
          </div>
        ))}
      </div>

      {/* Chart */}
      <ResponsiveContainer width="100%" height={200}>
        <AreaChart data={display} margin={{ top: 4, right: 4, left: 0, bottom: 0 }}>
          <defs>
            <linearGradient id="eqGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%"   stopColor="#00d084" stopOpacity={0.3} />
              <stop offset="100%" stopColor="#00d084" stopOpacity={0} />
            </linearGradient>
          </defs>
          <XAxis dataKey="date" tick={{ fill: 'var(--text-3)', fontSize: 10 }}
                 tickLine={false} axisLine={false}
                 tickFormatter={v => v?.slice(0, 7)} interval="preserveStartEnd" />
          <YAxis tick={{ fill: 'var(--text-3)', fontSize: 10 }} tickLine={false} axisLine={false}
                 tickFormatter={v => `$${(v/1000).toFixed(0)}k`} width={48}
                 domain={[minEq * 0.998, maxEq * 1.002]} />
          <Tooltip content={<CustomTooltip />} />
          <ReferenceLine y={100000} stroke="var(--border-hi)" strokeDasharray="4 4" />
          <Area type="monotone" dataKey="equity" stroke="var(--green)" strokeWidth={1.5}
                fill="url(#eqGrad)" dot={false} />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  )
}
