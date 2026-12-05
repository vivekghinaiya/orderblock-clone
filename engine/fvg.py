"""
Fair Value Gap (FVG) detection.
Three-candle imbalance pattern confirming institutional urgency.
"""
import numpy as np
from dataclasses import dataclass


@dataclass
class FairValueGap:
    index: int      # middle candle (the one that created the gap)
    kind: str       # "bull" or "bear"
    gap_lo: float
    gap_hi: float


def detect_fvgs(highs: np.ndarray, lows: np.ndarray) -> list[FairValueGap]:
    """
    Bullish FVG: candle[i-1].high < candle[i+1].low  (gap up)
    Bearish FVG: candle[i-1].low > candle[i+1].high  (gap down)
    """
    fvgs = []
    for i in range(1, len(highs) - 1):
        if highs[i - 1] < lows[i + 1]:
            fvgs.append(FairValueGap(i, "bull", float(highs[i - 1]), float(lows[i + 1])))
        if lows[i - 1] > highs[i + 1]:
            fvgs.append(FairValueGap(i, "bear", float(highs[i + 1]), float(lows[i - 1])))
    return fvgs


def fvg_in_impulse(fvgs: list[FairValueGap], after_idx: int, before_idx: int, side: int) -> bool:
    """Check if an FVG of the correct side exists in the impulse range after the OB."""
    target = "bull" if side == 1 else "bear"
    for fvg in fvgs:
        if fvg.index <= after_idx:
            continue
        if fvg.index > before_idx:
            break
        if fvg.kind == target:
            return True
    return False
