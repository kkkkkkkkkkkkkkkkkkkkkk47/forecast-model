"""
Daily FX Signal Dashboard
==========================
Clean trader-facing output. Run every morning before market open.

Usage:
    python3 daily_signals.py

Requirements:
    - signal_engine.py must have been run with --train at least once
    - Feature files must be up to date (run fetch_*.py scripts first)

What it outputs:
    - Console: clean signal report
    - ./signals/today_signals.csv
    - ./signals/today_report.txt
"""

import subprocess, sys, os

# Just delegate to signal_engine
os.chdir(os.path.dirname(os.path.abspath(__file__)))
subprocess.run([sys.executable, 'signal_engine.py', '--signals'])
