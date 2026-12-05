"""
Market structure: swing highs/lows, break of structure (BOS),
change of character (CHoCH), trend detection.
"""
import numpy as np
from dataclasses import dataclass


@dataclass
class SwingPoint:
    index: int
    price: float
    kind: str  # "high" or "low"


@dataclass
class StructureBreak:
    index: int
    kind: str  # "BOS_BULL", "BOS_BEAR", "CHOCH_BULL", "CHOCH_BEAR"
    level: float
    swing_index: int


def find_swings(highs: np.ndarray, lows: np.ndarray, lookback: int = 3) -> list[SwingPoint]:
    """N-bar pivot detection. A swing high at i means highs[i] >= all neighbors within lookback."""
    n = len(highs)
    swings = []
    for i in range(lookback, n - lookback):
        is_high = True
        is_low = True
        for j in range(1, lookback + 1):
            if highs[i] < highs[i - j] or highs[i] < highs[i + j]:
                is_high = False
            if lows[i] > lows[i - j] or lows[i] > lows[i + j]:
                is_low = False
            if not is_high and not is_low:
                break
        if is_high:
            swings.append(SwingPoint(i, float(highs[i]), "high"))
        if is_low:
            swings.append(SwingPoint(i, float(lows[i]), "low"))
    return swings


def detect_breaks(closes: np.ndarray, swings: list[SwingPoint]) -> list[StructureBreak]:
    """
    Track the most recent swing high and swing low.
    When price closes beyond one, that's a structure break.
    First break against the trend = CHoCH (reversal).
    Break with the trend = BOS (continuation).
    """
    if len(swings) < 2:
        return []

    breaks = []
    trend = 0
    last_sh = None
    last_sl = None

    sorted_swings = sorted(swings, key=lambda s: s.index)
    sw_ptr = 0

    for i in range(len(closes)):
        while sw_ptr < len(sorted_swings) and sorted_swings[sw_ptr].index <= i:
            sw = sorted_swings[sw_ptr]
            if sw.kind == "high":
                last_sh = sw
            else:
                last_sl = sw
            sw_ptr += 1

        if last_sh and last_sh.index < i and closes[i] > last_sh.price:
            kind = "CHOCH_BULL" if trend <= 0 else "BOS_BULL"
            breaks.append(StructureBreak(i, kind, last_sh.price, last_sh.index))
            trend = 1
            last_sh = None

        if last_sl and last_sl.index < i and closes[i] < last_sl.price:
            kind = "CHOCH_BEAR" if trend >= 0 else "BOS_BEAR"
            breaks.append(StructureBreak(i, kind, last_sl.price, last_sl.index))
            trend = -1
            last_sl = None

    return breaks


def get_trend_at(breaks: list[StructureBreak], at_index: int) -> int:
    trend = 0
    for b in breaks:
        if b.index > at_index:
            break
        trend = 1 if "BULL" in b.kind else -1
    return trend


def bos_after(breaks: list[StructureBreak], after_idx: int, before_idx: int, side: int) -> bool:
    """Check if a BOS/CHoCH in the given direction exists between two indices."""
    target = "BULL" if side == 1 else "BEAR"
    for b in breaks:
        if b.index <= after_idx:
            continue
        if b.index > before_idx:
            break
        if target in b.kind:
            return True
    return False
