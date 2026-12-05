"""
Confluence scoring for order blocks.
Combines structure, FVG, liquidity sweep, volume, and impulse quality
to filter only high-probability setups.

Scoring (max ~11.5):
  +3.0  BOS confirmed (primary gate - proves impulse broke structure)
  +1.5  Trend aligned (soft boost, not required)
  +1.5  MTF aligned (15-min HTF trend matches OB direction)
  +1.5  FVG in impulse
  +1.5  Liquidity swept
  +1.0  Strong impulse (>2x ATR)
  +0.75 Volume spike (>1.5x avg)
  +0.75 Tight zone (<0.5x ATR)

Minimum to trade: 3.0 (BOS alone barely passes; without BOS need 2+ factors)
"""
from dataclasses import dataclass, field

import numpy as np

from .ob_detector import OrderBlock, compute_atr
from .structure import find_swings, detect_breaks, get_trend_at, bos_after
from .fvg import detect_fvgs, fvg_in_impulse


def _aggregate_to_htf(timestamps, highs, lows, closes, period_minutes):
    """Aggregate 1-min candles into higher timeframe candles by grouping timestamps."""
    if len(timestamps) < period_minutes:
        return None, None, None

    period_secs = period_minutes * 60
    groups = {}
    order = []
    for i in range(len(timestamps)):
        t = int(timestamps[i])
        key = t // period_secs
        if key not in groups:
            groups[key] = {"h": float(highs[i]), "l": float(lows[i]), "c": float(closes[i])}
            order.append(key)
        else:
            g = groups[key]
            g["h"] = max(g["h"], float(highs[i]))
            g["l"] = min(g["l"], float(lows[i]))
            g["c"] = float(closes[i])

    if len(order) < 4:
        return None, None, None

    h = np.array([groups[k]["h"] for k in order])
    l = np.array([groups[k]["l"] for k in order])
    c = np.array([groups[k]["c"] for k in order])
    return h, l, c


def compute_htf_trend(timestamps, highs, lows, closes):
    """Compute 15-minute timeframe trend direction.
    Returns 1 (bullish), -1 (bearish), or 0 (unclear)."""
    h15, l15, c15 = _aggregate_to_htf(timestamps, highs, lows, closes, 15)
    if h15 is None:
        return 0
    lb = min(3, max(1, len(h15) // 4))
    swings = find_swings(h15, l15, lookback=lb)
    breaks = detect_breaks(c15, swings)
    return get_trend_at(breaks, len(c15) - 1)


@dataclass
class ScoredOB:
    ob: OrderBlock
    score: float
    factors: dict = field(default_factory=dict)
    entry: float = 0
    stop_loss: float = 0
    target_1: float = 0
    target_2: float = 0
    risk: float = 0


def _was_liquidity_swept(highs, lows, closes, swings, ob_idx, side, lookback=10):
    """
    Bullish: price wicked below a recent swing low then closed above it (swept longs' stops).
    Bearish: price wicked above a recent swing high then closed below it (swept shorts' stops).
    """
    for sw in swings:
        if sw.index >= ob_idx or sw.index < max(0, ob_idx - lookback):
            continue
        if side == 1 and sw.kind == "low":
            for i in range(sw.index + 1, min(ob_idx + 2, len(lows))):
                if lows[i] < sw.price and closes[i] >= sw.price:
                    return True
        elif side == -1 and sw.kind == "high":
            for i in range(sw.index + 1, min(ob_idx + 2, len(highs))):
                if highs[i] > sw.price and closes[i] <= sw.price:
                    return True
    return False


def _compute_v2_levels(ob, candle_high, candle_low, atr, price_level):
    """
    V2 levels: SL based on zone boundary (not wick) with moderate buffer.
    0.2*ATR buffer (vs v1's 0.15) gives more room without making targets unrealistic.
    Targets at 1.5R / 2.5R (easier to hit than v1's 1.6R / 2.8R).
    """
    min_risk = price_level * 0.003
    if ob.side == 1:
        entry = ob.zone_hi
        sl = ob.zone_lo - 0.2 * atr
        risk = max(entry - sl, min_risk)
        sl = entry - risk
        t1 = entry + 1.5 * risk
        t2 = entry + 2.5 * risk
    else:
        entry = ob.zone_lo
        sl = ob.zone_hi + 0.2 * atr
        risk = max(sl - entry, min_risk)
        sl = entry + risk
        t1 = entry - 1.5 * risk
        t2 = entry - 2.5 * risk
    return entry, sl, t1, t2, risk


def _impulse_broke_swing(highs, lows, swings, ob_idx, side, lookahead=4):
    """Check if the impulse from this OB actually broke a previous swing level."""
    impulse_end = min(ob_idx + lookahead, len(highs) - 1)
    for sw in swings:
        if sw.index >= ob_idx:
            continue
        if side == 1 and sw.kind == "high":
            for i in range(ob_idx, impulse_end + 1):
                if highs[i] > sw.price:
                    return True
        elif side == -1 and sw.kind == "low":
            for i in range(ob_idx, impulse_end + 1):
                if lows[i] < sw.price:
                    return True
    return False


def score_and_filter(
    candidates: list[OrderBlock],
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    min_score: float = 3.0,
    swing_lookback: int = 3,
    htf_trend: int = 0,
) -> list[ScoredOB]:
    if not candidates:
        return []

    n = len(closes)
    atr = compute_atr(highs, lows, closes)
    if atr < 0.001:
        return []
    avg_vol = float(np.mean(volumes[volumes > 0])) if np.any(volumes > 0) else 1.0

    swings = find_swings(highs, lows, lookback=swing_lookback)
    breaks = detect_breaks(closes, swings)
    trend = get_trend_at(breaks, n - 1)
    fvgs = detect_fvgs(highs, lows)

    scored = []
    for ob in candidates:
        factors = {}
        score = 0.0

        # BOS confirmed (+3.0) - impulse from THIS OB broke a swing level
        has_bos = _impulse_broke_swing(highs, lows, swings, ob.candle_idx, ob.side)
        if has_bos:
            score += 3.0
        factors["bos"] = has_bos

        # Trend alignment (+1.5) - soft boost
        aligned = (ob.side == 1 and trend >= 1) or (ob.side == -1 and trend <= -1)
        if aligned:
            score += 1.5
        factors["trend"] = aligned

        # MTF alignment (+1.5) - 15m HTF trend agrees with OB direction
        mtf_ok = htf_trend != 0 and (
            (ob.side == 1 and htf_trend >= 1) or (ob.side == -1 and htf_trend <= -1)
        )
        if mtf_ok:
            score += 1.5
        factors["mtf"] = mtf_ok

        # FVG in impulse (+1.5)
        has_fvg = fvg_in_impulse(fvgs, ob.candle_idx, min(ob.candle_idx + 6, n - 1), ob.side)
        if has_fvg:
            score += 1.5
        factors["fvg"] = has_fvg

        # Liquidity swept (+1.5)
        swept = _was_liquidity_swept(highs, lows, closes, swings, ob.candle_idx, ob.side)
        if swept:
            score += 1.5
        factors["sweep"] = swept

        # Strong impulse (+1.0)
        strong = ob.impulse_size >= 2.0
        if strong:
            score += 1.0
        factors["impulse"] = strong

        # Volume spike (+0.75)
        vol = float(volumes[ob.candle_idx]) if ob.candle_idx < len(volumes) else 0
        vol_spike = avg_vol > 0 and vol / avg_vol >= 1.5
        if vol_spike:
            score += 0.75
        factors["volume"] = vol_spike

        # Tight zone (+0.75)
        zone_width = ob.zone_hi - ob.zone_lo
        tight = atr > 0 and zone_width < 0.5 * atr
        if tight:
            score += 0.75
        factors["tight"] = tight

        if score < min_score:
            continue

        candle_high = float(highs[ob.candle_idx])
        candle_low = float(lows[ob.candle_idx])
        price = float(closes[-1])
        entry, sl, t1, t2, risk = _compute_v2_levels(ob, candle_high, candle_low, atr, price)

        scored.append(ScoredOB(
            ob=ob, score=round(score, 2), factors=factors,
            entry=round(entry, 2), stop_loss=round(sl, 2),
            target_1=round(t1, 2), target_2=round(t2, 2),
            risk=round(risk, 2),
        ))

    scored.sort(key=lambda s: s.score, reverse=True)
    return scored
