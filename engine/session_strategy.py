"""
Session Sweep Reversal (SSR) - Custom Forex Strategy.

Designed from synthesis of research across GitHub, Reddit, and academic backtests:
- Asian Range Fakeout (Arizet, MHZardary, Backtrex studies)
- NY Killzone sessions (Awake Trader 500-session study)
- EMA trend filtering (improves every strategy in literature)
- N-bar exits (less noise-sensitive than trailing stops on forex)

Core thesis: The first sweep beyond the Asian range during London/NY open
is usually a fakeout. Enter the REVERSAL, not the breakout.
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

UTC = timezone.utc

SESSIONS = {
    "asia":   (0, 6),    # 00:00-06:00 UTC
    "london": (7, 11),   # 07:00-11:00 UTC
    "ny":     (12, 16),  # 12:00-16:00 UTC
}


@dataclass
class SSRSignal:
    idx: int
    side: int           # 1 = long (buy after bear sweep), -1 = short (sell after bull sweep)
    entry: float
    atr: float
    sweep_extreme: float  # the high/low of the sweep beyond the range
    asia_hi: float
    asia_lo: float
    ema_value: float


def compute_ema(closes: np.ndarray, period: int = 50) -> np.ndarray:
    c = np.asarray(closes, dtype=float)
    ema = np.zeros(len(c))
    ema[0] = c[0]
    k = 2.0 / (period + 1)
    for i in range(1, len(c)):
        ema[i] = c[i] * k + ema[i-1] * (1 - k)
    return ema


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
    if n >= period:
        atr[:period] = np.mean(tr[:period])
        for i in range(period, n):
            atr[i] = (atr[i-1] * (period - 1) + tr[i]) / period
    else:
        atr[:] = np.mean(tr)
    return atr


def _get_hour(ts: int) -> int:
    return datetime.fromtimestamp(ts, tz=UTC).hour


def detect_ssr_signals(
    timestamps: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    ema_period: int = 50,
    min_range_atr: float = 0.3,
    max_range_atr: float = 3.0,
    sweep_buffer_atr: float = 0.1,
) -> list[SSRSignal]:
    """Detect Session Sweep Reversal signals.

    1. Build Asian range (00:00-06:00 UTC) high and low
    2. During London (07:00-11:00) or NY (12:00-16:00):
       - Detect sweep: wick beyond Asian range high/low
       - Detect rejection: close back INSIDE the range
       - Confirm: EMA trend alignment
    3. Generate signal on the rejection candle
    """
    ts = np.asarray(timestamps, dtype=int)
    o = np.asarray(opens, dtype=float)
    h = np.asarray(highs, dtype=float)
    l = np.asarray(lows, dtype=float)
    c = np.asarray(closes, dtype=float)
    n = len(o)

    if n < ema_period + 10:
        return []

    atr_arr = compute_atr(h, l, c)
    ema_arr = compute_ema(c, ema_period)

    asia_hi = None
    asia_lo = None
    asia_start_day = None
    signals: list[SSRSignal] = []
    swept_hi = False
    swept_lo = False

    for i in range(ema_period, n):
        hour = _get_hour(ts[i])
        day = datetime.fromtimestamp(ts[i], tz=UTC).date()

        if hour == 0 or (asia_start_day is not None and day != asia_start_day and hour < 6):
            asia_hi = h[i]
            asia_lo = l[i]
            asia_start_day = day
            swept_hi = False
            swept_lo = False
            continue

        if asia_hi is None:
            continue

        if 0 <= hour < 6:
            asia_hi = max(asia_hi, h[i])
            asia_lo = min(asia_lo, l[i])
            continue

        asia_range = asia_hi - asia_lo
        atr = atr_arr[i]
        if atr < 1e-8:
            continue
        range_in_atr = asia_range / atr

        if range_in_atr < min_range_atr or range_in_atr > max_range_atr:
            continue

        in_killzone = (7 <= hour <= 10) or (12 <= hour <= 15)
        if not in_killzone:
            continue

        buf = atr * sweep_buffer_atr

        if h[i] > asia_hi + buf and c[i] < asia_hi:
            if not swept_hi and c[i] < ema_arr[i]:
                signals.append(SSRSignal(
                    idx=i, side=-1, entry=c[i], atr=atr,
                    sweep_extreme=h[i], asia_hi=asia_hi, asia_lo=asia_lo,
                    ema_value=ema_arr[i],
                ))
                swept_hi = True

        if l[i] < asia_lo - buf and c[i] > asia_lo:
            if not swept_lo and c[i] > ema_arr[i]:
                signals.append(SSRSignal(
                    idx=i, side=1, entry=c[i], atr=atr,
                    sweep_extreme=l[i], asia_hi=asia_hi, asia_lo=asia_lo,
                    ema_value=ema_arr[i],
                ))
                swept_lo = True

    return signals
