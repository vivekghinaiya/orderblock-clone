"""
Pitter Pattern detection for Forex.
From Kevin Davey's "Entry & Exit Confessions of a Champion Trader".
Pure price-action reversal pattern - no indicators needed.

Top performer in zeta-zetra's systematic backtest of 30+ strategies
on EURUSD 15m (2020-2022): 32,338% return with Swing H/L exit.
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional


@dataclass
class PitterSignal:
    idx: int
    side: int  # 1 = long (buy), -1 = short (sell)
    entry: float
    atr: float
    swing_hi: float  # 10-bar high before signal
    swing_lo: float  # 10-bar low before signal
    loss_hi: float   # 7-bar high before signal (for short SL)
    loss_lo: float   # 7-bar low before signal (for long SL)


def compute_atr(highs, lows, closes, period: int = 14) -> np.ndarray:
    h = np.asarray(highs, dtype=float)
    l = np.asarray(lows, dtype=float)
    c = np.asarray(closes, dtype=float)
    n = len(h)
    tr = np.zeros(n)
    tr[0] = h[0] - l[0]
    for i in range(1, n):
        tr[i] = max(h[i] - l[i], abs(h[i] - c[i-1]), abs(l[i] - c[i-1]))
    atr = np.zeros(n)
    atr[:period] = np.mean(tr[:period])
    for i in range(period, n):
        atr[i] = (atr[i-1] * (period - 1) + tr[i]) / period
    return atr


def detect_pitter_patterns(
    opens: np.ndarray, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
    profit_bars: int = 10, loss_bars: int = 7,
) -> list[PitterSignal]:
    """Scan OHLC data for Pitter Pattern signals.

    Long: prev_open > cur_high AND cur_open > prev_close AND prev_low > cur_close
    Short: prev_open < cur_low AND cur_open < prev_close AND prev_high < cur_close
    """
    o = np.asarray(opens, dtype=float)
    h = np.asarray(highs, dtype=float)
    l = np.asarray(lows, dtype=float)
    c = np.asarray(closes, dtype=float)
    n = len(o)
    if n < max(profit_bars, loss_bars) + 2:
        return []

    atr_arr = compute_atr(h, l, c)
    signals: list[PitterSignal] = []
    lookback = max(profit_bars, loss_bars) + 2

    for i in range(lookback, n):
        prev_o, prev_h, prev_l, prev_c = o[i-1], h[i-1], l[i-1], c[i-1]
        cur_o, cur_h, cur_l, cur_c = o[i], h[i], l[i], c[i]

        is_buy = (prev_o > cur_h) and (cur_o > prev_c) and (prev_l > cur_c)
        is_sell = (prev_o < cur_l) and (cur_o < prev_c) and (prev_h < cur_c)

        if not is_buy and not is_sell:
            continue

        start_p = max(0, i - profit_bars)
        start_l = max(0, i - loss_bars)
        swing_hi = float(np.max(h[start_p:i]))
        swing_lo = float(np.min(l[start_p:i]))
        loss_hi = float(np.max(h[start_l:i]))
        loss_lo = float(np.min(l[start_l:i]))

        signals.append(PitterSignal(
            idx=i,
            side=1 if is_buy else -1,
            entry=cur_c,
            atr=float(atr_arr[i]),
            swing_hi=swing_hi,
            swing_lo=swing_lo,
            loss_hi=loss_hi,
            loss_lo=loss_lo,
        ))

    return signals
