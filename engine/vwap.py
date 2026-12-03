"""
VWAP (Volume Weighted Average Price) calculation.
Standard formula: cumulative(TP * Volume) / cumulative(Volume)
where TP = (High + Low + Close) / 3
"""
import numpy as np
import pandas as pd


def compute_vwap(df: pd.DataFrame) -> np.ndarray:
    """
    Compute running VWAP from OHLCV DataFrame.
    Returns numpy array of VWAP values, one per row.
    """
    tp = (df["high"].values + df["low"].values + df["close"].values) / 3
    vol = df["volume"].values.astype(float)

    cum_tp_vol = np.cumsum(tp * vol)
    cum_vol = np.cumsum(vol)

    # avoid division by zero
    vwap = np.where(cum_vol > 0, cum_tp_vol / cum_vol, tp)
    return vwap


def vwap_hold(ltp: float, vwap_val: float, side: int) -> bool:
    """
    Check if price is holding above/below VWAP for its side.
    Bull: price > VWAP = holding. Bear: price < VWAP = holding.
    """
    if side == 1:
        return ltp > vwap_val
    return ltp < vwap_val
