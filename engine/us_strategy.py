"""
US Equity Custom Strategies - built from internet research synthesis.

Strategy 1: Opening Range Fade (ORF)
  Research basis: ORB failures are more reliable than ORB continuations.
  Multiple sources confirm unfiltered ORB win rates drop below 50%.
  The FADE side (entering reversals after failed breakouts) has edge.
  Core: Build 30-min opening range (9:30-10:00 ET), then trade failed
  breakouts that sweep beyond the range and close back inside.
  Very similar to SSR (Asian range sweep) but tuned for US equity session.

Strategy 2: First-Last Momentum (FLM)
  Research basis: Gao, Han, Li & Zhou (2018) "Market Intraday Momentum"
  published in Journal of Financial Economics. First 30-min return
  predicts last 60-min return. Effect confirmed in 12/16 developed markets.
  Core: Measure opening drive direction + magnitude, enter same direction
  during the "power hour" (14:00-15:00 ET), time-based exit.
"""
import numpy as np
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta

ET = timezone(timedelta(hours=-5))


@dataclass
class ORFSignal:
    idx: int
    side: int           # 1 = long (failed break below OR), -1 = short (failed break above OR)
    entry: float
    atr: float
    sweep_extreme: float
    or_hi: float
    or_lo: float
    or_volume: float    # first 30 min total volume
    avg_volume: float   # baseline avg volume


@dataclass
class FLMSignal:
    idx: int
    side: int           # 1 = long (bullish opening drive), -1 = short (bearish opening drive)
    entry: float
    atr: float
    opening_drive: float  # first 30-min return as ATR multiple
    or_hi: float
    or_lo: float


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


def _get_et_hour_min(ts: int) -> tuple[int, int]:
    dt = datetime.fromtimestamp(ts, tz=ET)
    return dt.hour, dt.minute


def detect_orf_signals(
    timestamps: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    or_minutes: int = 30,
    min_range_atr: float = 0.3,
    max_range_atr: float = 4.0,
    sweep_buffer_atr: float = 0.0,
    rvol_filter: float = 1.0,
) -> list[ORFSignal]:
    """Detect Opening Range Fade signals for US equities.

    1. Build Opening Range from 9:30-10:00 ET (configurable)
    2. After OR period, detect sweep: wick beyond OR high/low
    3. Confirm rejection: close back INSIDE the range
    4. Optional: relative volume filter on OR period
    """
    ts = np.asarray(timestamps, dtype=int)
    o = np.asarray(opens, dtype=float)
    h = np.asarray(highs, dtype=float)
    l = np.asarray(lows, dtype=float)
    c = np.asarray(closes, dtype=float)
    v = np.asarray(volumes, dtype=float)
    n = len(o)

    if n < 30:
        return []

    atr_arr = compute_atr(h, l, c)

    or_hi = None
    or_lo = None
    or_vol = 0.0
    or_day = None
    or_built = False
    or_end_minute = 30 + or_minutes  # 9:30 + or_minutes = 10:00 for 30-min OR
    swept_hi = False
    swept_lo = False
    signals: list[ORFSignal] = []

    vol_history: list[float] = []

    for i in range(n):
        hour, minute = _get_et_hour_min(ts[i])
        day = datetime.fromtimestamp(ts[i], tz=ET).date()
        time_min = hour * 60 + minute  # minutes since midnight ET

        market_open = 9 * 60 + 30   # 9:30 ET = 570 min
        market_close = 16 * 60       # 16:00 ET = 960 min
        or_end = market_open + or_minutes  # 10:00 ET = 600 min for 30-min OR

        if time_min < market_open or time_min >= market_close:
            continue

        if day != or_day:
            if or_built and or_vol > 0:
                vol_history.append(or_vol)
            or_hi = h[i]
            or_lo = l[i]
            or_vol = v[i]
            or_day = day
            or_built = False
            swept_hi = False
            swept_lo = False
            continue

        if time_min < or_end:
            or_hi = max(or_hi, h[i])
            or_lo = min(or_lo, l[i])
            or_vol += v[i]
            continue

        if not or_built:
            or_built = True
            if or_vol > 0 and len(vol_history) >= 3:
                vol_history.append(or_vol)

        or_range = or_hi - or_lo
        atr = atr_arr[i]
        if atr < 1e-8:
            continue
        range_in_atr = or_range / atr

        if range_in_atr < min_range_atr or range_in_atr > max_range_atr:
            continue

        if time_min > 15 * 60 + 30:
            continue

        if rvol_filter > 1.0 and len(vol_history) >= 3:
            avg_or_vol = np.mean(vol_history[-20:]) if len(vol_history) >= 20 else np.mean(vol_history)
            if avg_or_vol > 0 and or_vol / avg_or_vol < rvol_filter:
                continue

        avg_vol = np.mean(vol_history[-20:]) if vol_history else or_vol
        buf = atr * sweep_buffer_atr

        if h[i] > or_hi + buf and c[i] < or_hi:
            if not swept_hi:
                signals.append(ORFSignal(
                    idx=i, side=-1, entry=c[i], atr=atr,
                    sweep_extreme=h[i], or_hi=or_hi, or_lo=or_lo,
                    or_volume=or_vol, avg_volume=avg_vol,
                ))
                swept_hi = True

        if l[i] < or_lo - buf and c[i] > or_lo:
            if not swept_lo:
                signals.append(ORFSignal(
                    idx=i, side=1, entry=c[i], atr=atr,
                    sweep_extreme=l[i], or_hi=or_hi, or_lo=or_lo,
                    or_volume=or_vol, avg_volume=avg_vol,
                ))
                swept_lo = True

    return signals


@dataclass
class ORCSignal:
    idx: int
    side: int           # 1 = long (breakout above OR), -1 = short (breakout below OR)
    entry: float
    atr: float
    or_hi: float
    or_lo: float
    breakout_bar_count: int  # how many bars closed beyond OR


def detect_orc_signals(
    timestamps: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    or_minutes: int = 30,
    min_range_atr: float = 0.3,
    max_range_atr: float = 4.0,
    confirm_bars: int = 2,
    rvol_filter: float = 1.0,
) -> list[ORCSignal]:
    """Detect Opening Range Continuation signals.

    The inverse of ORF: instead of fading failed breakouts, RIDE confirmed ones.
    If price breaks above/below OR and HOLDS for confirm_bars consecutive closes
    beyond the range, enter in the breakout direction.

    1. Build 30-min Opening Range (9:30-10:00 ET)
    2. After OR: detect breakout (close beyond OR boundary)
    3. Confirm: N consecutive closes beyond the range
    4. Enter on the confirmation bar
    """
    ts = np.asarray(timestamps, dtype=int)
    o = np.asarray(opens, dtype=float)
    h = np.asarray(highs, dtype=float)
    l = np.asarray(lows, dtype=float)
    c = np.asarray(closes, dtype=float)
    v = np.asarray(volumes, dtype=float)
    n = len(o)

    if n < 30:
        return []

    atr_arr = compute_atr(h, l, c)

    or_hi = None
    or_lo = None
    or_vol = 0.0
    or_day = None
    or_built = False
    bull_confirm = 0
    bear_confirm = 0
    signaled_bull = False
    signaled_bear = False
    signals: list[ORCSignal] = []
    vol_history: list[float] = []

    for i in range(n):
        hour, minute = _get_et_hour_min(ts[i])
        day = datetime.fromtimestamp(ts[i], tz=ET).date()
        time_min = hour * 60 + minute

        market_open = 9 * 60 + 30
        market_close = 16 * 60
        or_end = market_open + or_minutes

        if time_min < market_open or time_min >= market_close:
            continue

        if day != or_day:
            if or_built and or_vol > 0:
                vol_history.append(or_vol)
            or_hi = h[i]
            or_lo = l[i]
            or_vol = v[i]
            or_day = day
            or_built = False
            bull_confirm = 0
            bear_confirm = 0
            signaled_bull = False
            signaled_bear = False
            continue

        if time_min < or_end:
            or_hi = max(or_hi, h[i])
            or_lo = min(or_lo, l[i])
            or_vol += v[i]
            continue

        if not or_built:
            or_built = True
            if or_vol > 0 and len(vol_history) >= 3:
                vol_history.append(or_vol)

        or_range = or_hi - or_lo
        atr = atr_arr[i]
        if atr < 1e-8:
            continue
        range_in_atr = or_range / atr
        if range_in_atr < min_range_atr or range_in_atr > max_range_atr:
            continue

        if time_min > 15 * 60:
            continue

        if rvol_filter > 1.0 and len(vol_history) >= 3:
            avg_or_vol = np.mean(vol_history[-20:]) if len(vol_history) >= 20 else np.mean(vol_history)
            if avg_or_vol > 0 and or_vol / avg_or_vol < rvol_filter:
                continue

        if c[i] > or_hi:
            bull_confirm += 1
        else:
            bull_confirm = 0

        if c[i] < or_lo:
            bear_confirm += 1
        else:
            bear_confirm = 0

        if not signaled_bull and bull_confirm >= confirm_bars:
            signals.append(ORCSignal(
                idx=i, side=1, entry=c[i], atr=atr,
                or_hi=or_hi, or_lo=or_lo,
                breakout_bar_count=bull_confirm,
            ))
            signaled_bull = True

        if not signaled_bear and bear_confirm >= confirm_bars:
            signals.append(ORCSignal(
                idx=i, side=-1, entry=c[i], atr=atr,
                or_hi=or_hi, or_lo=or_lo,
                breakout_bar_count=bear_confirm,
            ))
            signaled_bear = True

    return signals


def detect_flm_signals(
    timestamps: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    min_drive_atr: float = 0.3,
    entry_hour: int = 14,
    entry_minute: int = 0,
) -> list[FLMSignal]:
    """Detect First-Last Momentum signals for US equities.

    Based on Gao et al. (2018) JFE paper: first 30-min return predicts
    last-hour return. Measure opening drive, enter during power hour.

    1. Measure first 30-min return (9:30-10:00 ET)
    2. If |return| > min_drive_atr * ATR, generate signal
    3. Entry at configurable time (default 14:00 ET = power hour)
    """
    ts = np.asarray(timestamps, dtype=int)
    o = np.asarray(opens, dtype=float)
    h = np.asarray(highs, dtype=float)
    l = np.asarray(lows, dtype=float)
    c = np.asarray(closes, dtype=float)
    v = np.asarray(volumes, dtype=float)
    n = len(o)

    if n < 30:
        return []

    atr_arr = compute_atr(h, l, c)

    day_open = None
    day_open_price = None
    or_hi = None
    or_lo = None
    or_close = None
    or_day = None
    or_done = False
    drive_recorded = False
    opening_drive = 0.0
    signals: list[FLMSignal] = []

    for i in range(n):
        hour, minute = _get_et_hour_min(ts[i])
        day = datetime.fromtimestamp(ts[i], tz=ET).date()
        time_min = hour * 60 + minute

        market_open = 9 * 60 + 30
        market_close = 16 * 60
        or_end = market_open + 30  # 10:00 ET

        if time_min < market_open or time_min >= market_close:
            continue

        if day != or_day:
            or_day = day
            day_open_price = o[i]
            or_hi = h[i]
            or_lo = l[i]
            or_close = c[i]
            or_done = False
            drive_recorded = False
            continue

        if time_min < or_end:
            or_hi = max(or_hi, h[i])
            or_lo = min(or_lo, l[i])
            or_close = c[i]
            continue

        if not or_done:
            or_done = True
            atr = atr_arr[i]
            if atr > 1e-8 and day_open_price is not None:
                opening_drive = (or_close - day_open_price) / atr
                drive_recorded = True

        entry_time = entry_hour * 60 + entry_minute
        if not drive_recorded:
            continue
        if time_min != entry_time:
            continue

        atr = atr_arr[i]
        if atr < 1e-8:
            continue

        if abs(opening_drive) < min_drive_atr:
            continue

        side = 1 if opening_drive > 0 else -1
        signals.append(FLMSignal(
            idx=i, side=side, entry=c[i], atr=atr,
            opening_drive=opening_drive,
            or_hi=or_hi, or_lo=or_lo,
        ))

    return signals
