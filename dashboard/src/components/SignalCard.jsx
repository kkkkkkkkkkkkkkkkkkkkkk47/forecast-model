import { TrendingUp, TrendingDown, Minus, Calendar, Clock, Shield, BarChart2, Star } from 'lucide-react'

const PAIR_FLAGS = {
  GBPUSD: '🇬🇧🇺🇸', EURUSD: '🇪🇺🇺🇸',
  USDJPY: '🇺🇸🇯🇵', USDCAD: '🇺🇸🇨🇦', EURJPY: '🇪🇺🇯🇵',
}

const PAIR_DESC = {
  GBPUSD: 'British Pound / US Dollar',
  EURUSD: 'Euro / US Dollar',
  USDJPY: 'US Dollar / Japanese Yen',
  USDCAD: 'US Dollar / Canadian Dollar',
  EURJPY: 'Euro / Japanese Yen',
}

function Section({ icon: Icon, title, color = 'var(--text-2)', children }) {
  return (
    <div style={{ marginTop: 12 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 8,
                    paddingBottom: 6, borderBottom: '1px solid var(--border)' }}>
        <Icon size={11} color={color} />
        <span style={{ fontSize: 10, fontWeight: 700, color, textTransform: 'uppercase',
                       letterSpacing: '0.08em' }}>{title}</span>
      </div>
      {children}
    </div>
  )
}

function InfoRow({ label, value, valueColor }) {
  return (
    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center',
                  padding: '4px 0' }}>
      <span style={{ fontSize: 11, color: 'var(--text-3)' }}>{label}</span>
      <span style={{ fontSize: 11, color: valueColor || 'var(--text-1)',
                     fontFamily: 'JetBrains Mono' }}>{value}</span>
    </div>
  )
}

function ConfidenceStars({ tier }) {
  const filled = tier === 'HIGH' ? 3 : tier === 'MEDIUM' ? 2 : 0
  const color  = tier === 'HIGH' ? 'var(--green)' : tier === 'MEDIUM' ? 'var(--yellow)' : 'var(--text-3)'
  return (
    <span style={{ color }}>
      {[1,2,3].map(i => (
        <Star key={i} size={10} fill={i <= filled ? color : 'none'}
              color={color} style={{ marginRight: 1 }} />
      ))}
    </span>
  )
}

function ModelDots({ xgb, rf, lr, et }) {
  const items = [['XGB', xgb], ['RF', rf], ['LR', lr], ['ET', et]]
  return (
    <div style={{ display: 'flex', gap: 4, marginTop: 6 }}>
      {items.map(([label, val]) => {
        if (val == null) return null
        const color = val > 0.55 ? 'var(--green)' : val < 0.45 ? 'var(--red)' : 'var(--text-3)'
        const bg    = val > 0.55 ? 'var(--green-dim)' : val < 0.45 ? 'var(--red-dim)' : 'var(--bg-base)'
        return (
          <div key={label} style={{ flex: 1, background: bg,
            border: `1px solid ${val > 0.55 ? '#00d08444' : val < 0.45 ? '#ff4d6d44' : 'var(--border)'}`,
            borderRadius: 5, padding: '4px 2px', textAlign: 'center' }}>
            <div style={{ fontSize: 9, color: 'var(--text-3)', marginBottom: 2 }}>{label}</div>
            <div style={{ fontSize: 10, fontFamily: 'JetBrains Mono', color }}>{val.toFixed(2)}</div>
          </div>
        )
      })}
    </div>
  )
}

// ── FLAT card (no trade) ────────────────────────────────────────────────
function FlatCard({ s }) {
  const thresh = {
    GBPUSD: { l: 63, sh: 37 }, EURJPY: { l: 58, sh: 42 }, EURUSD: { l: 53, sh: 47 },
    USDJPY: { l: 60, sh: 40 }, USDCAD: { l: 57, sh: 43 },
  }
  const t   = thresh[s.pair] || { l: 60, sh: 40 }
  const pct = s.prob_up * 100

  return (
    <div style={{
      background: 'var(--bg-card)', border: '1px solid var(--border)',
      borderRadius: 'var(--radius)', padding: 14, opacity: 0.7,
    }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <span style={{ fontSize: 16 }}>{PAIR_FLAGS[s.pair]}</span>
          <div>
            <div style={{ fontWeight: 700, fontSize: 13 }}>{s.pair}</div>
            <div style={{ fontSize: 10, color: 'var(--text-3)' }}>{PAIR_DESC[s.pair]}</div>
          </div>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 5, background: 'var(--bg-base)',
                      border: '1px solid var(--border)', borderRadius: 6, padding: '4px 10px',
                      fontSize: 11, color: 'var(--text-3)' }}>
          <Minus size={11} />  NO TRADE
        </div>
      </div>

      <div style={{ marginTop: 10, background: 'var(--bg-base)', borderRadius: 6, padding: '8px 10px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
          <span style={{ fontSize: 11, color: 'var(--text-3)' }}>Model probability (up)</span>
          <span style={{ fontSize: 11, fontFamily: 'JetBrains Mono', color: 'var(--text-2)' }}>
            {pct.toFixed(1)}%
          </span>
        </div>
        <div style={{ fontSize: 10, color: 'var(--text-3)' }}>
          Need &gt;{t.l}% to go long  ·  &lt;{t.sh}% to go short
        </div>
      </div>

      <div style={{ marginTop: 8, fontSize: 10, color: 'var(--text-3)',
                    fontFamily: 'JetBrains Mono', textAlign: 'center' }}>
        {s.current_price}  ·  Model WR {s.model_wr_pct}%
      </div>
    </div>
  )
}

// ── ACTIVE signal card ─────────────────────────────────────────────────
export default function SignalCard({ s }) {
  const isLong  = s.signal === 'LONG'
  const isShort = s.signal === 'SHORT'
  const isFlat  = s.signal === 'FLAT'

  if (isFlat) return <FlatCard s={s} />

  const accentColor = isLong ? 'var(--green)' : 'var(--red)'
  const accentDim   = isLong ? 'var(--green-dim)' : 'var(--red-dim)'
  const accentBdr   = isLong ? '#00d08444' : '#ff4d6d44'

  const tierColor = s.confidence_tier === 'HIGH'   ? 'var(--green)'
                  : s.confidence_tier === 'MEDIUM'  ? 'var(--yellow)'
                  : 'var(--text-3)'

  // sizing
  const account    = 100_000
  const riskDollar = account * 0.01
  const notional   = riskDollar * 10
  const miniLots   = (notional / 10_000).toFixed(1)

  return (
    <div style={{
      background: 'var(--bg-card)',
      border: `1px solid ${accentColor}`,
      borderRadius: 'var(--radius)',
      padding: 16,
      boxShadow: `0 0 24px ${accentColor}18`,
    }}>
      {/* ── Header ── */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <span style={{ fontSize: 22 }}>{PAIR_FLAGS[s.pair]}</span>
          <div>
            <div style={{ fontWeight: 800, fontSize: 16, letterSpacing: '0.04em' }}>{s.pair}</div>
            <div style={{ fontSize: 10, color: 'var(--text-3)', marginTop: 1 }}>{PAIR_DESC[s.pair]}</div>
          </div>
        </div>
        <div style={{
          display: 'flex', alignItems: 'center', gap: 6,
          background: accentDim, border: `1px solid ${accentBdr}`,
          borderRadius: 7, padding: '6px 12px',
          color: accentColor, fontWeight: 800, fontSize: 13, letterSpacing: '0.06em',
        }}>
          {isLong ? <TrendingUp size={14}/> : <TrendingDown size={14}/>}
          {isLong ? 'BUY (LONG)' : 'SELL (SHORT)'}
        </div>
      </div>

      {/* ── Confidence ── */}
      <div style={{ marginTop: 12, background: 'var(--bg-base)', borderRadius: 7, padding: '8px 10px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center',
                      marginBottom: 6 }}>
          <span style={{ fontSize: 11, color: 'var(--text-3)' }}>Confidence</span>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <ConfidenceStars tier={s.confidence_tier} />
            <span style={{ fontSize: 12, fontWeight: 700, color: tierColor }}>
              {s.confidence_pct.toFixed(1)}% {s.confidence_tier}
            </span>
          </div>
        </div>
        <div style={{ height: 5, background: 'var(--border)', borderRadius: 3, overflow: 'hidden' }}>
          <div style={{ width: `${s.confidence_pct}%`, height: '100%',
                        background: tierColor, borderRadius: 3,
                        transition: 'width 0.8s ease' }} />
        </div>
      </div>

      {/* ── 1. WHAT ── */}
      <Section icon={BarChart2} title="1 · What to Trade" color="var(--blue)">
        <InfoRow label="Current price" value={s.current_price} />
        <InfoRow label="Probability (up)" value={`${(s.prob_up * 100).toFixed(1)}%`}
                 valueColor={s.prob_up > 0.5 ? 'var(--green)' : 'var(--red)'} />
        <InfoRow label="Action" value={isLong ? '▲ BUY at market' : '▼ SELL at market'}
                 valueColor={accentColor} />
      </Section>

      {/* ── 2. WHEN TO BUY ── */}
      <Section icon={Calendar} title="2 · When to Enter" color="var(--blue)">
        <InfoRow label="Entry date"  value={s.entry_date} valueColor="var(--text-1)" />
        <InfoRow label="Entry type"  value="Market open today" />
        <InfoRow label="Spread cost" value={`~${s.pair === 'GBPUSD' ? 1.0 : s.pair === 'EURUSD' ? 0.8 : s.pair === 'USDJPY' ? 1.2 : s.pair === 'USDCAD' ? 1.5 : 1.8} pips`} />
      </Section>

      {/* ── 3. HOW LONG ── */}
      <Section icon={Clock} title="3 · How Long to Hold" color="var(--purple)">
        <InfoRow label="Hold period" value="5 trading days" valueColor="var(--purple)" />
        <InfoRow label="Calendar days" value="~7 calendar days" />
        <InfoRow label="Stop-loss" value="None (time-based exit)" />
      </Section>

      {/* ── 4. WHEN TO SELL ── */}
      <Section icon={TrendingDown} title="4 · When to Exit" color="var(--yellow)">
        <InfoRow label="Exit date" value={s.exit_date} valueColor="var(--yellow)" />
        <InfoRow label="Exit type" value="Market close, day 5" />
        <InfoRow label="Early exit?" value="If opposing signal fires" />
      </Section>

      {/* ── Position sizing ── */}
      <Section icon={Shield} title="Position Sizing ($100k account)" color="var(--text-2)">
        <InfoRow label="Risk" value={`1% = $${riskDollar.toLocaleString()}`} />
        <InfoRow label="Leverage" value="10x" />
        <InfoRow label="Notional" value={`$${notional.toLocaleString()}`} />
        <InfoRow label="Size" value={`${miniLots} mini lots`} />
      </Section>

      {/* ── Model footer ── */}
      <div style={{ marginTop: 12, paddingTop: 10, borderTop: '1px solid var(--border)',
                    display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <span style={{ fontSize: 10, color: 'var(--text-3)' }}>{s.model} · {s.data_as_of}</span>
        <span style={{ fontSize: 11 }}>
          <span style={{ color: 'var(--text-3)' }}>Win rate </span>
          <span style={{ color: 'var(--green)', fontWeight: 700 }}>{s.model_wr_pct}%</span>
          <span style={{ color: 'var(--text-3)', marginLeft: 8 }}>AUC </span>
          <span style={{ fontFamily: 'JetBrains Mono', fontSize: 10 }}>{s.model_auc.toFixed(3)}</span>
        </span>
      </div>

      {/* Base model breakdown */}
      <ModelDots xgb={s.base_xgb_prob} rf={s.base_rf_prob}
                 lr={s.base_lr_prob}  et={s.base_et_prob} />
    </div>
  )
}
