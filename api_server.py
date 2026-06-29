"""
Lightweight API Server — serves signal data to the React dashboard.
Run alongside the dashboard: python3 api_server.py
"""
import json
import csv
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse

SIGNALS_CSV      = './signals/today_signals.csv'
PORTFOLIO_CSV    = './results/final_v3_equity.csv'
TRADES_CSV       = './results/final_v3_trades.csv'
PAIR_SUMMARY_CSV = './results/individual_backtest.csv'
V5_RESULTS_CSV   = './results/v5_results.csv'


def read_csv(path):
    try:
        with open(path, newline='') as f:
            return list(csv.DictReader(f))
    except FileNotFoundError:
        return []


def build_signals():
    rows = read_csv(SIGNALS_CSV)
    out  = []
    for r in rows:
        out.append({
            'pair'           : r.get('pair', ''),
            'signal'         : r.get('signal', 'FLAT'),
            'direction'      : r.get('direction', 'NO TRADE'),
            'prob_up'        : float(r.get('prob_up', 0.5)),
            'confidence_pct' : float(r.get('confidence_pct', 50)),
            'confidence_tier': r.get('confidence_tier', 'LOW'),
            'entry_date'     : r.get('entry_date', ''),
            'exit_date'      : r.get('exit_date', ''),
            'hold_days'      : int(r.get('hold_days', 5)),
            'current_price'  : float(r.get('current_price', 0)),
            'model'          : r.get('model', ''),
            'model_wr_pct'   : float(r.get('model_wr_pct', 0)),
            'model_auc'      : float(r.get('model_auc', 0)),
            'data_as_of'     : r.get('data_as_of', ''),
            'base_xgb_prob'  : float(r.get('base_xgb_prob', 0)) if r.get('base_xgb_prob') else None,
            'base_rf_prob'   : float(r.get('base_rf_prob', 0))  if r.get('base_rf_prob')  else None,
            'base_lr_prob'   : float(r.get('base_lr_prob', 0))  if r.get('base_lr_prob')  else None,
            'base_et_prob'   : float(r.get('base_et_prob', 0))  if r.get('base_et_prob')  else None,
        })
    return out


def build_equity():
    rows = read_csv(PORTFOLIO_CSV)
    return [{'date': r['date'], 'equity': float(r['portfolio_equity']),
             'drawdown': float(r.get('drawdown_pct', 0))} for r in rows[-252:]]


def build_trades():
    rows = read_csv(TRADES_CSV)
    out  = []
    for r in rows[-100:]:   # last 100 trades
        out.append({
            'entry_date': r.get('entry_date', ''),
            'exit_date' : r.get('exit_date', ''),
            'pair'      : r.get('pair', ''),
            'direction' : r.get('direction', ''),
            'pnl'       : float(r.get('pnl', 0)),
            'net_ret'   : float(r.get('net_ret', 0)),
            'prob'      : float(r.get('prob', 0)),
        })
    return out


def build_pair_stats():
    rows  = read_csv(PAIR_SUMMARY_CSV)
    v5    = read_csv(V5_RESULTS_CSV)
    v5_map= {r['pair']: r for r in v5}
    out   = []
    pairs = ['GBPUSD', 'EURJPY', 'USDCAD', 'EURUSD', 'USDJPY']
    pair_map = {}
    for r in rows:
        for pair in pairs:
            if str(r.get('period_start','')):
                # identify pair from row order
                pass
    # rows are in pair order from the CSV
    for i, r in enumerate(rows):
        pair = pairs[i] if i < len(pairs) else f'PAIR_{i}'
        v5r  = v5_map.get(pair, {})
        out.append({
            'pair'         : pair,
            'win_rate'     : float(r.get('win_rate', 0)),
            'profit_factor': float(r.get('profit_factor', 0)),
            'sharpe'       : float(r.get('sharpe', 0)),
            'ann_ret'      : float(r.get('ann_ret_pct', 0)),
            'max_dd'       : float(r.get('max_dd_pct', 0)),
            'n_trades'     : int(r.get('n_trades', 0)),
            'model'        : r.get('model', ''),
            'v5_win_rate'  : float(v5r.get('wr', 0)) if v5r else 0,
            'v5_n_trades'  : int(v5r.get('n', 0))    if v5r else 0,
        })
    return out


def build_trailx():
    try:
        import sys, os
        sys.path.insert(0, os.path.dirname(__file__) or '.')
        from trailx_engine import build_all_trailx
        data = build_all_trailx()
        return list(data.values())
    except Exception as e:
        return [{'error': str(e)}]


ROUTES = {
    '/api/signals'   : build_signals,
    '/api/equity'    : build_equity,
    '/api/trades'    : build_trades,
    '/api/pair_stats': build_pair_stats,
    '/api/trailx'    : build_trailx,
}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args): pass  # suppress request logs

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ROUTES:
            data = ROUTES[path]()
            body = json.dumps(data).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()


if __name__ == '__main__':
    server = HTTPServer(('localhost', 8888), Handler)
    print("API server running on http://localhost:8888")
    print("Endpoints: /api/signals  /api/equity  /api/trades  /api/pair_stats")
    server.serve_forever()
