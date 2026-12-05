"""
VolumeLens data fetcher - alternative to Yahoo Finance.
Uses VolumeLens REST API for OHLCV candles, batch quotes, indices,
sector rotation, and market breadth.
Optionally connects via Socket.IO for real-time tick updates.

Requires VL_TOKEN env var (JWT Bearer token from volumelens.com).
"""
import logging
import os
import time
from typing import Optional

import pandas as pd
import requests

log = logging.getLogger(__name__)

VL_BASE = "https://volumelens.com/api"
_token: str = os.environ.get("VL_TOKEN", "")
_meta_cache: dict = {}


def _headers() -> dict:
    h = {"User-Agent": "Mozilla/5.0"}
    if _token:
        tok = _token if _token.startswith("Bearer ") else f"Bearer {_token}"
        h["Authorization"] = tok
    return h


def _get(path: str, params: dict = None, timeout: int = 15) -> Optional[dict]:
    global _token_expired
    url = f"{VL_BASE}{path}"
    try:
        r = requests.get(url, headers=_headers(), params=params, timeout=timeout)
        if r.status_code == 401:
            log.warning("VL token expired (401) for %s - falling back to Yahoo", path)
            _token_expired = True
            return None
        if r.status_code == 402:
            log.debug("VL paywall (402) for %s", path)
            return None
        if r.status_code != 200:
            log.debug("VL HTTP %d for %s", r.status_code, path)
            return None
        return r.json()
    except Exception as e:
        log.debug("VL fetch failed %s: %s", path, e)
        return None


def _post(path: str, body: dict, timeout: int = 15) -> Optional[dict]:
    global _token_expired
    url = f"{VL_BASE}{path}"
    try:
        r = requests.post(url, headers=_headers(), json=body, timeout=timeout)
        if r.status_code == 401:
            log.warning("VL token expired (401) for POST %s - falling back to Yahoo", path)
            _token_expired = True
            return None
        if r.status_code != 200:
            log.debug("VL POST %d for %s", r.status_code, path)
            return None
        return r.json()
    except Exception as e:
        log.debug("VL POST failed %s: %s", path, e)
        return None


def set_token(token: str):
    global _token
    _token = token
    log.info("VL token set (%d chars)", len(token))


_token_expired: bool = False


def is_available() -> bool:
    return bool(_token) and not _token_expired


# ---------------------------------------------------------------------------
# OHLCV candles - single stock
# ---------------------------------------------------------------------------

def fetch_chart_single(symbol: str, interval: str = "5minute") -> Optional[pd.DataFrame]:
    """Fetch full OHLCV for one stock. Returns DataFrame with open/high/low/close/volume/timestamp."""
    data = _get(f"/orderflow/historical-candles/{symbol}", params={"interval": interval})
    if not data or not data.get("candles"):
        return None

    candles = data["candles"]
    rows = []
    for c in candles:
        o = c.get("open")
        h = c.get("high")
        lo = c.get("low")
        cl = c.get("close")
        v = c.get("volume", 0)
        dt = c.get("date", "")
        if cl is None:
            continue
        ts = 0
        if dt:
            try:
                from datetime import datetime
                ts = int(datetime.fromisoformat(dt.replace("Z", "+00:00")).timestamp())
            except Exception:
                pass
        rows.append({"open": o or cl, "high": h or cl, "low": lo or cl,
                      "close": cl, "volume": v or 0, "timestamp": ts})

    if not rows:
        return None

    df = pd.DataFrame(rows)
    return df


# ---------------------------------------------------------------------------
# Batch ticker quotes - bulk live prices
# ---------------------------------------------------------------------------

def fetch_ticker_quotes(symbols: list[str]) -> dict:
    """Fetch live LTP + change for multiple symbols.
    Returns {symbol: {ltp, change, pChange, prevClose, volume, tradeValue}}."""
    if not symbols:
        return {}

    result = {}
    batch_size = 50
    for i in range(0, len(symbols), batch_size):
        batch = symbols[i:i+batch_size]
        data = _post("/market/ticker-quotes", {"symbols": batch})
        if not data or not data.get("quotes"):
            continue
        for q in data["quotes"]:
            sym = q.get("symbol")
            if sym:
                result[sym] = q
                _meta_cache[sym] = {
                    "prev_close": q.get("prevClose", 0),
                    "ltp": q.get("ltp", 0),
                    "change_pct": q.get("pChange", 0),
                    "change_pts": q.get("change", 0),
                    "name": _meta_cache.get(sym, {}).get("name", ""),
                }
        if i + batch_size < len(symbols):
            time.sleep(0.2)

    return result


def fetch_spark_batch(symbols: list[str], batch_size: int = 50, full: bool = True) -> dict:
    """Mimic nse_fetcher.fetch_spark_batch interface using VL ticker-quotes.
    Returns {symbol: DataFrame} with spark-like close-only data + meta populated."""
    quotes = fetch_ticker_quotes(symbols)
    result = {}
    for sym, q in quotes.items():
        ltp = q.get("ltp", 0)
        if not ltp or ltp <= 0:
            continue
        df = pd.DataFrame([{
            "open": ltp, "high": ltp, "low": ltp, "close": ltp,
            "volume": q.get("volume", 0),
        }])
        df["timestamp"] = int(time.time())
        df["_spark"] = True
        result[sym] = df
    return result


# ---------------------------------------------------------------------------
# Indices
# ---------------------------------------------------------------------------

def fetch_indices() -> dict:
    """Fetch market indices (NIFTY, BANKNIFTY, etc). No auth required."""
    data = _get("/market/indices")
    if not data:
        return {}

    indices_list = data if isinstance(data, list) else data.get("indices", [])
    result = {}
    name_map = {
        "NIFTY 50": "NIFTY",
        "NIFTY BANK": "BANKNIFTY",
        "INDIA VIX": "VIX",
        "NIFTY MIDCAP 50": "MIDCAP",
        "NIFTY IT": "NIFTYIT",
        "NIFTY FINANCIAL SERVICES": "FINNIFTY",
        "BSE:SENSEX": "SENSEX",
    }

    for idx in indices_list:
        raw_name = idx.get("index", idx.get("name", ""))
        mapped = name_map.get(raw_name)
        if not mapped:
            for key, val in name_map.items():
                if key.lower() in raw_name.lower():
                    mapped = val
                    break
        if not mapped:
            continue

        inner = idx.get("data", {})
        if isinstance(inner, dict):
            inner_list = inner.get("data", [])
            if inner_list and isinstance(inner_list, list):
                inner = inner_list[0]
            else:
                inner = {}

        ltp = inner.get("lastPrice", inner.get("last", 0))
        chg_pct = inner.get("pChange", inner.get("percentChange", 0))
        chg_pts = inner.get("change", 0)
        prev = (ltp - chg_pts) if ltp and chg_pts else 0

        if not ltp:
            continue

        result[mapped] = {
            "level": round(float(ltp), 2),
            "prev": round(float(prev), 2) if prev else 0,
            "chg_pct": round(float(chg_pct), 2),
            "chg_pts": round(float(chg_pts), 2),
            "spark": [],
        }

    return result


# ---------------------------------------------------------------------------
# Sector Rotation (public, no auth)
# ---------------------------------------------------------------------------

def fetch_sector_rotation() -> list:
    """Fetch sector rotation data with RRG stages and relative strength."""
    data = _get("/market/sector-rotation")
    if not data:
        return []
    sectors = data if isinstance(data, list) else data.get("data", data.get("sectors", []))
    return sectors


# ---------------------------------------------------------------------------
# Market Breadth (public, no auth)
# ---------------------------------------------------------------------------

def fetch_market_breadth() -> dict:
    """Fetch advancing/declining/unchanged counts."""
    data = _get("/market/market-breadth")
    return data if data else {}


# ---------------------------------------------------------------------------
# Top Movers (public, no auth)
# ---------------------------------------------------------------------------

def fetch_top_movers() -> dict:
    """Fetch top gainers and losers."""
    data = _get("/market/top-movers")
    return data if data else {}


# ---------------------------------------------------------------------------
# Stock info from meta cache
# ---------------------------------------------------------------------------

def fetch_stock_info_via_charts(symbols: list[str], max_workers: int = 4) -> dict:
    """Mimic nse_fetcher interface - return meta from cache."""
    result = {}
    for sym in symbols:
        if sym in _meta_cache and _meta_cache[sym].get("prev_close", 0) > 0:
            result[sym] = _meta_cache[sym]
    missing = [s for s in symbols if s not in result]
    if missing:
        fetch_ticker_quotes(missing)
        for sym in missing:
            if sym in _meta_cache and _meta_cache[sym].get("prev_close", 0) > 0:
                result[sym] = _meta_cache[sym]
    return result
