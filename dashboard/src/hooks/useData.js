import { useState, useEffect, useCallback } from 'react'

const BASE = 'http://localhost:8888'

export function useData() {
  const [signals,   setSignals]   = useState([])
  const [equity,    setEquity]    = useState([])
  const [trades,    setTrades]    = useState([])
  const [pairStats, setPairStats] = useState([])
  const [trailx,    setTrailx]    = useState([])
  const [loading,   setLoading]   = useState(true)
  const [lastFetch, setLastFetch] = useState(null)
  const [error,     setError]     = useState(null)

  const fetchAll = useCallback(async () => {
    try {
      setError(null)
      const [s, e, t, p, tx] = await Promise.all([
        fetch(`${BASE}/api/signals`).then(r => r.json()),
        fetch(`${BASE}/api/equity`).then(r => r.json()),
        fetch(`${BASE}/api/trades`).then(r => r.json()),
        fetch(`${BASE}/api/pair_stats`).then(r => r.json()),
        fetch(`${BASE}/api/trailx`).then(r => r.json()),
      ])
      setSignals(s)
      setEquity(e)
      setTrades(t)
      setPairStats(p)
      setTrailx(tx)
      setLastFetch(new Date())
    } catch (err) {
      setError('Cannot reach API server — run: python3 api_server.py')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    fetchAll()
    const timer = setInterval(fetchAll, 60_000)
    return () => clearInterval(timer)
  }, [fetchAll])

  return { signals, equity, trades, pairStats, trailx, loading, error, lastFetch, refresh: fetchAll }
}
