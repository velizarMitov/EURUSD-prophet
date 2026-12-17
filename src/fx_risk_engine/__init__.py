"""Analytical HRP Portfolio, VaR/CVaR Tail Risk & Operational Circuit-Breaker Engine.

Pure read-only analytical calculator inspired by Stefan Jansen (ML4T Ch. 17, 19, 20):
NEVER places orders, NEVER touches production models/, and NEVER mutates existing registries.
"""

from __future__ import annotations

import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(PKG_DIR))

INSTRUMENTS = ['EURUSD', 'GBPUSD', 'AUDUSD', 'USDJPY', 'USDCHF', 'USDCAD', 'XAUUSD']

PIP_SIZE = {
    'EURUSD': 0.0001,
    'GBPUSD': 0.0001,
    'AUDUSD': 0.0001,
    'USDJPY': 0.01,
    'USDCHF': 0.0001,
    'USDCAD': 0.0001,
    'XAUUSD': 1.0,  # USD per troy oz
}

# Direction of BUY on the instrument with respect to USD:
# -1 = BUY instrument is SHORT USD (XXX/USD); +1 = BUY instrument is LONG USD (USD/XXX).
USD_SIGN_ON_BUY = {
    'EURUSD': -1.0,
    'GBPUSD': -1.0,
    'AUDUSD': -1.0,
    'XAUUSD': -1.0,
    'USDJPY': 1.0,
    'USDCHF': 1.0,
    'USDCAD': 1.0,
}

DISCLOSURE = (
    'Analytical risk-sizing & portfolio-diversification monitor only — '
    'no broker execution, no trade signals, not financial advice.'
)
