"""
NSE India direct data fetcher via curl_cffi.
Fetches live market data directly from NSE's API endpoints.
Falls back gracefully - caller should catch exceptions and use Yahoo.
"""
import logging
import time
from typing import Optional

import pandas as pd
from curl_cffi import requests as cffi_requests

log = logging.getLogger(__name__)

_session: Optional[cffi_requests.Session] = None
_session_time: float = 0
SESSION_TTL = 120


def _get_session() -> cffi_requests.Session:
    global _session, _session_time
    now = time.time()
    if _session and (now - _session_time) < SESSION_TTL:
        return _session

    if _session:
        try:
            _session.close()
        except Exception:
            pass

    _session = cffi_requests.Session(impersonate="chrome")
    _session.headers.update({
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/",
    })

    r = _session.get("https://www.nseindia.com", timeout=10)
    if r.status_code != 200:
        raise ConnectionError(f"NSE homepage returned {r.status_code}")

    _session_time = now
    log.info("NSE session established")
    return _session


def fetch_fno_live() -> dict:
    """Fetch all F&O stocks in one call. Returns {symbol: {...}} with live data.

    Each value has: ltp, open, high, low, prev_close, change_pct, change_pts,
    volume, name.
    """
    session = _get_session()
    r = session.get(
        "https://www.nseindia.com/api/equity-stockIndex",
        params={"index": "SECURITIES IN F&O"},
        timeout=15,
    )
    r.raise_for_status()
    data = r.json()

    result = {}
    for stock in data.get("data", []):
        sym = stock.get("symbol", "")
        if not sym or sym == "NIFTY TOTAL MARKET":
            continue
        result[sym] = {
            "ltp": stock.get("lastPrice", 0),
            "open": stock.get("open", 0),
            "high": stock.get("dayHigh", 0),
            "low": stock.get("dayLow", 0),
            "prev_close": stock.get("previousClose", 0),
            "change_pct": stock.get("pChange", 0),
            "change_pts": stock.get("change", 0),
            "volume": stock.get("totalTradedVolume", 0),
            "name": stock.get("meta", {}).get("companyName", sym),
            "year_high": stock.get("yearHigh", 0),
            "year_low": stock.get("yearLow", 0),
        }
    return result


def fetch_indices_live() -> dict:
    """Fetch Nifty 50, Bank Nifty, India VIX from NSE."""
    session = _get_session()
    r = session.get(
        "https://www.nseindia.com/api/allIndices",
        timeout=15,
    )
    r.raise_for_status()
    data = r.json()

    target = {
        "NIFTY 50": "NIFTY",
        "NIFTY BANK": "BANKNIFTY",
        "INDIA VIX": "VIX",
    }
    result = {}
    for idx in data.get("data", []):
        name = idx.get("index", "")
        if name in target:
            key = target[name]
            ltp = idx.get("last", 0)
            prev = idx.get("previousClose", 0)
            chg_pct = idx.get("percentChange", 0)
            chg_pts = idx.get("change", 0)
            result[key] = {
                "level": round(ltp, 2),
                "prev": round(prev, 2),
                "chg_pct": round(chg_pct, 2),
                "chg_pts": round(chg_pts, 2),
                "spark": [],
            }
    return result


def is_available() -> bool:
    """Quick check: can we reach NSE?"""
    try:
        session = _get_session()
        return True
    except Exception:
        return False
