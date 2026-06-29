import { useState } from 'react'
import { ChevronDown, ChevronUp } from 'lucide-react'

const PAIR_FLAGS = {
  GBPUSD:'🇬🇧🇺🇸', EURUSD:'🇪🇺🇺🇸', USDJPY:'🇺🇸🇯🇵', USDCAD:'🇺🇸🇨🇦', EURJPY:'🇪🇺🇯🇵',
}

const STATE_COLOR = {
  'AGGRESSIVE LONG':                    '#00d084',
  'STRONG LONG':                        '#00b872',
  'MODERATE LONG':                      '#00a060',
  'CONSOLIDATING (BULLISH ACCUMULATION)':'#7ecfaa',
  'CONSOLIDATING (BEARISH DISTRIBUTION)':'#cfaa7e',
  'MODERATE SHORT':                     '#ff9966',
  'STRONG SHORT':                       '#ff6644',
  'AGGRESSIVE SHORT':                   '#ff4d6d',
}

function scoreColor(s) {
  if (s >= 4.0) return '#00d084'
  if (s >= 3.5) return '#7ecfaa'
  if (s >= 3.1) return '#cfaa7e'
  if (s >= 2.9) return '#ff9966'
  return '#ff4d6d'
}

function ScoreBar({ score }) {
  const pct = ((score - 1) / 4) * 100
  const color = scoreColor(score)
  return (
    <div style={{ position:'relative', height:6, background:'var(--border)', borderRadius:3, overflow:'hidden' }}>
      <div style={{ position:'absolute', left:0, top:0, height:'100%', width:`${pct}%`,
                    background:color, borderRadius:3, transition:'width 0.6s ease' }} />
      {/* centre line at 3.0 */}
      <div style={{ position:'absolute', left:'50%', top:0, height:'100%',
                    width:1, background:'var(--text-3)', opacity:0.4 }} />
    </div>
  )
}

function ProbBar({ label, pct, isLong }) {
  const filled = Math.round(pct / 4)  // 25 blocks
  const color  = isLong ? '#00d084' : pct > 30 ? '#ff4d6d' : 'var(--text-3)'
  const blocks = Array.from({length:25}, (_, i) =>
    <span key={i} style={{ color: i < filled ? color : 'var(--border)' }}>█</span>
  )
  return (
    <div style={{ display:'flex', alignItems:'center', gap:8, padding:'3px 0',
                  fontFamily:'JetBrains Mono', fontSize:10 }}>
      <span style={{ width:180, color:'var(--text-2)', flexShrink:0 }}>[{label}]</span>
      <span>{blocks}</span>
      <span style={{ color, fontWeight:600, width:40, textAlign:'right' }}>[{pct}%]</span>
    </div>
  )
}

function Section({ label, children }) {
  return (
    <div style={{ marginBottom:16 }}>
      <div style={{ fontSize:10, fontWeight:700, color:'var(--text-3)',
                    textTransform:'uppercase', letterSpacing:'0.1em',
                    borderBottom:'1px solid var(--border)', paddingBottom:6, marginBottom:10 }}>
        {label}
      </div>
      {children}
    </div>
  )
}

function KV({ label, value, color }) {
  return (
    <div style={{ display:'flex', justifyContent:'space-between', padding:'3px 0' }}>
      <span style={{ fontSize:11, color:'var(--text-3)' }}>{label}</span>
      <span style={{ fontSize:11, fontFamily:'JetBrains Mono', color: color||'var(--text-1)' }}>{value}</span>
    </div>
  )
}

export default function TrailXCard({ d }) {
  const [expanded, setExpanded] = useState(false)
  if (!d || d.error) return null

  const isLong  = d.signal === 'LONG'
  const isShort = d.signal === 'SHORT'
  const accentColor = isLong ? '#00d084' : isShort ? '#ff4d6d' : 'var(--border)'
  const pm = d.prob_matrix || {}
  const w1 = d.weekly_scores?.[0]

  return (
    <div style={{
      background:'var(--bg-card)', border:`1px solid ${accentColor}`,
      borderRadius:'var(--radius)', overflow:'hidden',
      boxShadow: (isLong||isShort) ? `0 0 28px ${accentColor}14` : 'none',
    }}>
      {/* ── Header ── */}
      <div style={{ padding:'14px 16px', borderBottom:'1px solid var(--border)',
                    display:'flex', justifyContent:'space-between', alignItems:'center',
                    background: (isLong||isShort) ? `${accentColor}08` : 'transparent' }}>
        <div style={{ display:'flex', alignItems:'center', gap:10 }}>
          <span style={{ fontSize:22 }}>{PAIR_FLAGS[d.pair]}</span>
          <div>
            <div style={{ fontWeight:800, fontSize:16 }}>{d.pair}</div>
            <div style={{ fontSize:10, color:'var(--text-3)' }}>
              {d.bloc} · {d.session}
            </div>
          </div>
        </div>
        <div style={{ display:'flex', alignItems:'center', gap:10 }}>
          {/* VCS badge */}
          <div style={{ fontSize:9, fontWeight:700, letterSpacing:'0.08em',
                        padding:'3px 8px', borderRadius:4,
                        background: d.vcs_strength==='HIGH CONVICTION' ? '#00d08422'
                                  : d.vcs_strength==='MODERATE CONVICTION' ? '#f5c84222' : 'var(--bg-base)',
                        color: d.vcs_strength==='HIGH CONVICTION' ? '#00d084'
                             : d.vcs_strength==='MODERATE CONVICTION' ? '#f5c842' : 'var(--text-3)',
                        border:`1px solid ${d.vcs_strength==='HIGH CONVICTION' ? '#00d08444'
                               : d.vcs_strength==='MODERATE CONVICTION' ? '#f5c84244' : 'var(--border)'}` }}>
            {d.vcs_strength}
          </div>
          {/* Signal badge */}
          <div style={{ fontSize:11, fontWeight:800, padding:'5px 12px', borderRadius:6,
                        background: isLong ? '#00d08420' : isShort ? '#ff4d6d20' : 'var(--bg-base)',
                        color: accentColor, border:`1px solid ${accentColor}44` }}>
            {d.dominant_signal}
          </div>
          {/* Expand toggle */}
          <button onClick={() => setExpanded(e => !e)} style={{
            background:'none', border:'1px solid var(--border)', borderRadius:5,
            padding:'4px 6px', cursor:'pointer', color:'var(--text-3)',
            display:'flex', alignItems:'center' }}>
            {expanded ? <ChevronUp size={13}/> : <ChevronDown size={13}/>}
          </button>
        </div>
      </div>

      <div style={{ padding:'14px 16px' }}>
        {/* ── Spot + Anchors row ── */}
        <div style={{ display:'grid', gridTemplateColumns:'1fr 1fr 1fr 1fr', gap:8, marginBottom:14 }}>
          {[
            ['Spot (S₀)', d.spot, 'var(--text-1)'],
            ['Fair Value (REER/PPP)', d.macro_fv, 'var(--blue)'],
            ['IRP Baseline', d.irp_baseline, 'var(--purple)'],
            ['Swap Gravity', d.swap_gravity, 'var(--yellow)'],
          ].map(([label, val, color]) => (
            <div key={label} style={{ background:'var(--bg-base)', borderRadius:6, padding:'8px 10px' }}>
              <div style={{ fontSize:9, color:'var(--text-3)', marginBottom:4 }}>{label}</div>
              <div style={{ fontFamily:'JetBrains Mono', fontSize:12, fontWeight:600, color }}>{val}</div>
            </div>
          ))}
        </div>

        {/* ── Resilience scores ── */}
        <div style={{ display:'flex', gap:8, marginBottom:14 }}>
          {[
            ['IRD Stability', d.ird_stability, d.ird_stability > 0.7 ? '#00d084' : '#f5c842'],
            ['Liquidity Depth', d.lds, d.lds > 0.8 ? '#00d084' : '#f5c842'],
          ].map(([label, val, color]) => (
            <div key={label} style={{ flex:1, background:'var(--bg-base)', borderRadius:6,
                                      padding:'8px 10px', display:'flex',
                                      justifyContent:'space-between', alignItems:'center' }}>
              <span style={{ fontSize:11, color:'var(--text-3)' }}>{label}</span>
              <span style={{ fontFamily:'JetBrains Mono', fontSize:12, fontWeight:700, color }}>
                {val?.toFixed(2)}
              </span>
            </div>
          ))}
          <div style={{ flex:1, background:'var(--bg-base)', borderRadius:6, padding:'8px 10px',
                        display:'flex', justifyContent:'space-between', alignItems:'center' }}>
            <span style={{ fontSize:11, color:'var(--text-3)' }}>Rate Diff (IRD)</span>
            <span style={{ fontFamily:'JetBrains Mono', fontSize:12, fontWeight:700,
                           color: d.ird > 0 ? '#00d084' : '#ff4d6d' }}>
              {d.ird > 0 ? '+' : ''}{d.ird?.toFixed(2)}%
            </span>
          </div>
        </div>

        {/* ── Part A: 4-Week Conviction ── */}
        <Section label="Part A — 4-Week Quantamental Conviction">
          <div style={{ display:'grid', gridTemplateColumns:'repeat(4,1fr)', gap:6 }}>
            {(d.weekly_scores||[]).map(w => {
              const stateColor = STATE_COLOR[w.state] || 'var(--text-2)'
              return (
                <div key={w.week} style={{ background:'var(--bg-base)', borderRadius:6,
                                           padding:'8px 10px', border:`1px solid ${stateColor}33` }}>
                  <div style={{ fontSize:9, color:'var(--text-3)', marginBottom:4 }}>WEEK {w.week}</div>
                  <div style={{ fontFamily:'JetBrains Mono', fontSize:20, fontWeight:800,
                                color:stateColor, marginBottom:4 }}>{w.score?.toFixed(1)}</div>
                  <ScoreBar score={w.score||3} />
                  <div style={{ fontSize:9, color:stateColor, marginTop:6, fontWeight:600,
                                lineHeight:1.3 }}>{w.state}</div>
                  {w.narrative && (
                    <div style={{ fontSize:9, color:'var(--text-3)', marginTop:4,
                                  lineHeight:1.4 }}>{w.narrative}</div>
                  )}
                </div>
              )
            })}
          </div>
        </Section>

        {/* ── Part B: Daily Windows (collapsible) ── */}
        {expanded && (
          <Section label="Part B — 5-Day Intraday Execution Windows (Hourly UTC)">
            {(d.daily_windows||[]).map((day, di) => {
              const dc = scoreColor(day.day_score)
              return (
                <div key={di} style={{ marginBottom: 16 }}>
                  {/* Day header */}
                  <div style={{ display:'flex', alignItems:'center', gap:10, marginBottom:6 }}>
                    <div style={{ background:dc+'22', border:`1px solid ${dc}44`,
                                  borderRadius:5, padding:'3px 10px',
                                  fontWeight:700, fontSize:12, color:dc }}>
                      {day.day}
                    </div>
                    <span style={{ fontSize:10, color:'var(--text-3)',
                                   fontFamily:'JetBrains Mono' }}>{day.date}</span>
                    <span style={{ fontSize:10, fontWeight:700, color:dc }}>
                      [{day.day_score}] {day.day_bias}
                    </span>
                  </div>

                  {/* Hourly slots table */}
                  <div style={{ overflowX:'auto', borderRadius:6,
                                border:'1px solid var(--border)' }}>
                    <table style={{ width:'100%', borderCollapse:'collapse', fontSize:10 }}>
                      <thead>
                        <tr style={{ background:'var(--bg-base)',
                                     borderBottom:'1px solid var(--border)' }}>
                          {['Time (UTC)','Session','Score','Intraday Bias',
                            'Entry Range','TP','SL','Liq'].map(h => (
                            <th key={h} style={{ padding:'5px 8px', textAlign:'left',
                                                  color:'var(--text-3)', fontWeight:600,
                                                  whiteSpace:'nowrap', fontSize:9 }}>{h}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {(day.slots||[]).map((slot, si) => {
                          const sc = scoreColor(slot.score)
                          const isHighLiq = slot.liq_weight >= 0.9
                          const isMedLiq  = slot.liq_weight >= 0.7 && slot.liq_weight < 0.9
                          const rowBg = isHighLiq ? `${sc}08` : 'transparent'
                          return (
                            <tr key={si} style={{
                              borderBottom:'1px solid var(--border)',
                              background: rowBg,
                            }}>
                              <td style={{ padding:'4px 8px', fontFamily:'JetBrains Mono',
                                           fontWeight: isHighLiq ? 700 : 400,
                                           color: isHighLiq ? 'var(--text-1)' : 'var(--text-3)' }}>
                                {slot.time}
                              </td>
                              <td style={{ padding:'4px 8px', color:'var(--text-3)',
                                           fontSize:9 }}>
                                {slot.session}
                              </td>
                              <td style={{ padding:'4px 8px', fontFamily:'JetBrains Mono',
                                           fontWeight:700, color:sc, fontSize:12 }}>
                                {slot.score}
                              </td>
                              <td style={{ padding:'4px 8px', color:sc, whiteSpace:'nowrap' }}>
                                {slot.bias}
                              </td>
                              <td style={{ padding:'4px 8px', fontFamily:'JetBrains Mono',
                                           color:'var(--text-2)', whiteSpace:'nowrap' }}>
                                {slot.open_low} – {slot.open_high}
                              </td>
                              <td style={{ padding:'4px 8px', fontFamily:'JetBrains Mono',
                                           color:'#00d084', fontWeight: isHighLiq ? 700 : 400 }}>
                                {slot.tp}
                              </td>
                              <td style={{ padding:'4px 8px', fontFamily:'JetBrains Mono',
                                           color:'#ff4d6d', fontWeight: isHighLiq ? 700 : 400 }}>
                                {slot.sl}
                              </td>
                              <td style={{ padding:'4px 8px' }}>
                                <div style={{ display:'flex', gap:1 }}>
                                  {[1,2,3,4,5].map(b => (
                                    <div key={b} style={{
                                      width:4, height:10, borderRadius:1,
                                      background: b <= Math.round(slot.liq_weight*5)
                                        ? (isHighLiq ? '#00d084' : isMedLiq ? '#f5c842' : 'var(--text-3)')
                                        : 'var(--border)',
                                    }}/>
                                  ))}
                                </div>
                              </td>
                            </tr>
                          )
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )
            })}
          </Section>
        )}

        {/* ── Part C: Signal Probability Matrix ── */}
        {expanded && (
          <Section label="Part C — Signal Probability Distribution">
            <div style={{ background:'var(--bg-base)', borderRadius:6, padding:'10px 12px' }}>
              <ProbBar label="Aggressive Long"  pct={pm.aggressive_long||0}  isLong={true} />
              <ProbBar label="Accumulate Bids"  pct={pm.accumulate_bids||0}  isLong={true} />
              <ProbBar label="Limit Order"       pct={pm.limit_order||0}      isLong={false} />
              <ProbBar label="Avoid Session"     pct={pm.avoid_session||0}    isLong={false} />
              <ProbBar label="Short Execution"   pct={pm.short_execution||0}  isLong={false} />
            </div>

            <div style={{ marginTop:10, display:'grid', gridTemplateColumns:'1fr 1fr', gap:8 }}>
              <div style={{ background:'var(--bg-base)', borderRadius:6, padding:'8px 10px' }}>
                <div style={{ fontSize:9, color:'var(--text-3)', marginBottom:4 }}>DOMINANT SIGNAL</div>
                <div style={{ fontSize:12, fontWeight:700,
                              color: d.dominant_signal?.includes('LONG') ? '#00d084'
                                   : d.dominant_signal?.includes('SHORT') ? '#ff4d6d' : 'var(--text-2)' }}>
                  {d.dominant_signal}
                </div>
              </div>
              <div style={{ background:'var(--bg-base)', borderRadius:6, padding:'8px 10px' }}>
                <div style={{ fontSize:9, color:'var(--text-3)', marginBottom:4 }}>SIGNAL DECAY STATE</div>
                <div style={{ fontSize:12, fontWeight:700,
                              color: d.decay_state==='LOW' ? '#00d084'
                                   : d.decay_state==='MEDIUM' ? '#f5c842' : '#ff4d6d' }}>
                  {d.decay_state}
                </div>
                <div style={{ fontSize:9, color:'var(--text-3)', marginTop:3 }}>{d.decay_note}</div>
              </div>
            </div>

            <div style={{ marginTop:8, display:'grid', gridTemplateColumns:'1fr 1fr', gap:8 }}>
              <div style={{ background:'var(--bg-base)', borderRadius:6, padding:'8px 10px' }}>
                <div style={{ fontSize:9, color:'var(--text-3)', marginBottom:4 }}>
                  AGGRESSIVE TARGET (Institutional)
                </div>
                <div style={{ fontFamily:'JetBrains Mono', fontSize:14, fontWeight:700,
                              color:'#00d084' }}>{d.agg_target}</div>
                <div style={{ fontSize:9, color:'var(--text-3)', marginTop:2 }}>
                  Swap gravity + 2σ ADR extension
                </div>
              </div>
              <div style={{ background:'var(--bg-base)', borderRadius:6, padding:'8px 10px' }}>
                <div style={{ fontSize:9, color:'var(--text-3)', marginBottom:4 }}>
                  SAFE TARGET (Decay-Protected)
                </div>
                <div style={{ fontFamily:'JetBrains Mono', fontSize:14, fontWeight:700,
                              color:'#f5c842' }}>{d.safe_target}</div>
                <div style={{ fontSize:9, color:'var(--text-3)', marginTop:2 }}>
                  Inside weekly ADR boundary
                </div>
              </div>
            </div>

            {d.vcs_note && (
              <div style={{ marginTop:8, padding:'8px 10px', background:'var(--bg-base)',
                            borderRadius:6, fontSize:10, color:'var(--text-3)',
                            borderLeft:'3px solid var(--accent)' }}>
                <strong style={{ color:'var(--text-2)' }}>VCS Note: </strong>{d.vcs_note}
              </div>
            )}
          </Section>
        )}

        {/* Expand hint */}
        {!expanded && (
          <button onClick={() => setExpanded(true)} style={{
            width:'100%', background:'var(--bg-base)', border:'1px solid var(--border)',
            borderRadius:6, padding:'6px', cursor:'pointer', color:'var(--text-3)',
            fontSize:11, display:'flex', alignItems:'center', justifyContent:'center', gap:5,
          }}>
            <ChevronDown size={12}/> Show Part B & C (Full Day Time Slots + Signal Matrix)
          </button>
        )}
      </div>
    </div>
  )
}
