"""
Order Block detection using ICT/SMC methodology.

An Order Block is the last opposing candle before a strong impulsive move:
- Bullish OB: last bearish (red) candle before a strong bullish move
- Bearish OB: last bullish (green) candle before a strong bearish move

The zone = open to close of that candle.
Levels derived from the zone using ATR-based risk management.
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass, field


@dataclass
class OrderBlock:
    side: int              # 1 = bullish, -1 = bearish
    candle_idx: int        # index of the OB candle in the candle array
    zone_lo: float         # bottom of the OB zone
    zone_hi: float         # top of the OB zone
    entry_lo: float        # entry zone low
    entry_hi: float        # entry zone high
    entry: float           # entry mid (E)
    stop_loss: float       # SL
    target_1: float        # T1 (R1 for bull, S1 for bear)
    target_2: float        # T2 (R2 for bull, S2 for bear)
    atr: float             # average true range
    strength: float = 0.0  # 0-1 strength score for ranking
    impulse_size: float = 0.0  # size of the impulsive move in ATR units


def compute_atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> float:
    if len(highs) < 2:
        return abs(highs[0] - lows[0]) if len(highs) > 0 else 0.01
    trs = []
    for i in range(1, len(highs)):
        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
        trs.append(tr)
    if not trs:
        return 0.01
    if len(trs) <= period:
        return np.mean(trs)
    atr = np.mean(trs[:period])
    for tr in trs[period:]:
        atr = (atr * (period - 1) + tr) / period
    return atr


def _is_bullish_candle(o, c):
    return c > o


def _is_bearish_candle(o, c):
    return c < o


def detect_order_blocks(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    impulse_threshold: float = 1.5,
    min_candles: int = 8,
) -> list[OrderBlock]:
    """
    Detect all order blocks in a candle series.
    Returns list of OrderBlock sorted by strength (strongest first).
    """
    n = len(opens)
    if n < min_candles:
        return []

    atr = compute_atr(highs, lows, closes)
    if atr < 0.001:
        return []

    avg_vol = np.mean(volumes) if volumes.sum() > 0 else 1.0
    blocks = []

    for i in range(2, n - 2):
        # look for strong impulsive moves after candle i
        # check next 1-3 candles for a move >= impulse_threshold * ATR

        for look_ahead in range(1, min(4, n - i)):
            move_up = highs[i + look_ahead] - lows[i]
            move_down = highs[i] - lows[i + look_ahead]

            # bullish impulse: price shoots up
            if move_up >= impulse_threshold * atr:
                # find the last bearish candle at or before i
                ob_idx = -1
                for k in range(i, max(i - 5, -1), -1):
                    if _is_bearish_candle(opens[k], closes[k]):
                        ob_idx = k
                        break
                if ob_idx >= 0:
                    ob = _build_ob(
                        side=1,
                        idx=ob_idx,
                        opens=opens, highs=highs, lows=lows, closes=closes,
                        volumes=volumes, atr=atr, avg_vol=avg_vol,
                        impulse_move=move_up,
                    )
                    if ob:
                        blocks.append(ob)
                break

            # bearish impulse: price drops
            if move_down >= impulse_threshold * atr:
                ob_idx = -1
                for k in range(i, max(i - 5, -1), -1):
                    if _is_bullish_candle(opens[k], closes[k]):
                        ob_idx = k
                        break
                if ob_idx >= 0:
                    ob = _build_ob(
                        side=-1,
                        idx=ob_idx,
                        opens=opens, highs=highs, lows=lows, closes=closes,
                        volumes=volumes, atr=atr, avg_vol=avg_vol,
                        impulse_move=move_down,
                    )
                    if ob:
                        blocks.append(ob)
                break

    # deduplicate: keep the strongest OB per zone region
    blocks = _deduplicate(blocks, atr)
    blocks.sort(key=lambda b: b.strength, reverse=True)
    return blocks


def _build_ob(
    side: int, idx: int,
    opens, highs, lows, closes, volumes,
    atr: float, avg_vol: float, impulse_move: float,
) -> OrderBlock | None:
    o, h, l, c = opens[idx], highs[idx], lows[idx], closes[idx]

    if side == 1:  # bullish
        zone_lo = min(o, c)
        zone_hi = max(o, c)
        entry_lo = zone_hi
        entry_hi = closes[-1] if closes[-1] > zone_hi else zone_hi + 0.3 * atr
        entry = (entry_lo + entry_hi) / 2
        sl = zone_lo - 0.15 * atr
        risk = entry - sl
        t1 = entry + 1.6 * risk
        t2 = entry + 2.8 * risk
    else:  # bearish
        zone_lo = min(o, c)
        zone_hi = max(o, c)
        entry_lo = closes[-1] if closes[-1] < zone_lo else zone_lo - 0.3 * atr
        entry_hi = zone_lo
        entry = (entry_lo + entry_hi) / 2
        sl = zone_hi + 0.15 * atr
        risk = sl - entry
        t1 = entry - 1.6 * risk
        t2 = entry - 2.8 * risk

    # strength scoring (0-1)
    vol_factor = min(volumes[idx] / avg_vol, 3.0) / 3.0 if avg_vol > 0 else 0.5
    impulse_factor = min(impulse_move / (atr * 3), 1.0)
    zone_tightness = 1.0 - min(abs(zone_hi - zone_lo) / atr, 1.0)
    strength = 0.4 * impulse_factor + 0.3 * vol_factor + 0.3 * zone_tightness

    return OrderBlock(
        side=side,
        candle_idx=idx,
        zone_lo=round(zone_lo, 2),
        zone_hi=round(zone_hi, 2),
        entry_lo=round(entry_lo, 2),
        entry_hi=round(entry_hi, 2),
        entry=round(entry, 2),
        stop_loss=round(sl, 2),
        target_1=round(t1, 2),
        target_2=round(t2, 2),
        atr=round(atr, 2),
        strength=round(strength, 4),
        impulse_size=round(impulse_move / atr, 2),
    )


def _deduplicate(blocks: list[OrderBlock], atr: float) -> list[OrderBlock]:
    if not blocks:
        return []
    # group by proximity: OBs within 0.5 ATR of each other are the same zone
    blocks.sort(key=lambda b: (b.side, b.zone_lo))
    deduped = [blocks[0]]
    for b in blocks[1:]:
        prev = deduped[-1]
        if b.side == prev.side and abs(b.zone_lo - prev.zone_lo) < 0.5 * atr:
            if b.strength > prev.strength:
                deduped[-1] = b
        else:
            deduped.append(b)
    return deduped


def detect_latest_ob(df: pd.DataFrame) -> OrderBlock | None:
    """
    Given a DataFrame with columns [open, high, low, close, volume],
    detect the most recent and strongest order block.
    """
    if df is None or len(df) < 8:
        return None

    opens = df["open"].values.astype(float)
    highs = df["high"].values.astype(float)
    lows = df["low"].values.astype(float)
    closes = df["close"].values.astype(float)
    volumes = df["volume"].values.astype(float)

    blocks = detect_order_blocks(opens, highs, lows, closes, volumes)
    if not blocks:
        return None

    # prefer the most recent strong OB
    # weight: 60% strength + 40% recency
    n = len(opens)
    for b in blocks:
        recency = b.candle_idx / n if n > 0 else 0
        b.strength = 0.6 * b.strength + 0.4 * recency

    blocks.sort(key=lambda b: b.strength, reverse=True)
    return blocks[0]
