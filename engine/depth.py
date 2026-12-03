"""
Market depth histogram: counts stocks per 0.1% move bin.
Mirrors OrderBlock's bullish/bearish depth chart.
"""
import numpy as np
from .scorer import ScoredStock


def compute_depth(stocks: list[ScoredStock], bin_size: float = 0.1) -> dict:
    """
    Build the depth histogram: how many stocks at each % change level.
    Returns { bull: [count_per_bin], bear: [count_per_bin], bins: [bin_edges] }
    """
    changes = [s.change_pct for s in stocks]
    if not changes:
        return {"bull": [], "bear": [], "max_bin": 0}

    max_move = max(abs(c) for c in changes)
    n_bins = int(np.ceil(max_move / bin_size)) + 1

    bull_bins = [0] * n_bins
    bear_bins = [0] * n_bins

    for s in stocks:
        idx = min(int(abs(s.change_pct) / bin_size), n_bins - 1)
        if s.change_pct > 0:
            bull_bins[idx] += 1
        elif s.change_pct < 0:
            bear_bins[idx] += 1

    return {
        "bull": bull_bins,
        "bear": bear_bins,
        "binSize": bin_size,
        "nBins": n_bins,
        "nBull": sum(1 for s in stocks if s.change_pct > 0),
        "nBear": sum(1 for s in stocks if s.change_pct < 0),
    }
