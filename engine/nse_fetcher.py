"""
Yahoo Finance data fetcher via curl_cffi.
curl_cffi impersonates Chrome's TLS fingerprint, bypassing Yahoo's rate limiting
without needing a full headless browser. ~5MB vs Chromium's ~500MB.
Spark endpoint for bulk close data, chart endpoint for full OHLCV.
"""
import json
import logging
import time
from typing import Optional

import pandas as pd
import numpy as np
from curl_cffi import requests as cffi_requests

log = logging.getLogger(__name__)

YAHOO_HOSTS = ["query1.finance.yahoo.com", "query2.finance.yahoo.com"]
YAHOO_CHART_URL = "https://{host}/v8/finance/chart/{symbol}?interval={interval}&range={range}"
YAHOO_SPARK_URL = "https://{host}/v8/finance/spark?symbols={symbols}&range=1d&interval=5m"
_host_idx = 0

_meta_cache = {}


def _fetch_json(url: str, timeout: int = 20) -> Optional[dict]:
    """Fetch JSON using curl_cffi with Chrome TLS fingerprint."""
    try:
        r = cffi_requests.get(url, impersonate="chrome", timeout=timeout)
        if r.status_code == 429:
            log.warning("Rate limited on %s", url[:80])
            return None
        if r.status_code != 200:
            log.debug("HTTP %d for %s", r.status_code, url[:80])
            return None
        return r.json()
    except Exception as e:
        log.debug("fetch failed for %s: %s", url[:80], e)
        return None


# ---------------------------------------------------------------------------
# Spark endpoint: bulk close-only data for many symbols at once
# ---------------------------------------------------------------------------

def _spark_to_df(spark_data: dict) -> Optional[pd.DataFrame]:
    timestamps = spark_data.get("timestamp", [])
    closes = spark_data.get("close", [])
    if not closes or not timestamps:
        return None

    n = min(len(timestamps), len(closes))
    rows = []
    valid_ts = []
    for i in range(n):
        c = closes[i]
        if c is None:
            continue
        rows.append({"open": c, "high": c, "low": c, "close": c, "volume": 0})
        valid_ts.append(timestamps[i])

    if not rows:
        return None

    df = pd.DataFrame(rows)
    df["timestamp"] = valid_ts[:len(df)]
    df["_spark"] = True
    return df


def _parse_spark_response(data: dict, batch: list[str], result: dict) -> int:
    global _meta_cache
    got = 0
    for sym in batch:
        key = f"{sym}.NS"
        sdata = data.get(key)
        if not sdata or not sdata.get("close"):
            continue

        df = _spark_to_df(sdata)
        if df is not None and not df.empty:
            result[sym] = df
            got += 1

        prev = sdata.get("previousClose") or sdata.get("chartPreviousClose", 0)
        ltp = sdata.get("fulldayPrice", 0)
        if prev and prev > 0:
            _meta_cache[sym] = {
                "prev_close": prev,
                "ltp": ltp,
                "name": _meta_cache.get(sym, {}).get("name", ""),
                "change_pct": sdata.get("fulldayChangePercent", 0),
                "change_pts": sdata.get("fulldayChange", 0),
            }
    return got


def fetch_spark_batch(symbols: list[str], batch_size: int = 20, full: bool = True) -> dict:
    """
    Fetch close + meta using the spark endpoint via curl_cffi.
    Always fetches ALL symbols in batches of 20 (7 calls for 134 stocks).
    Returns { symbol: DataFrame }. Also populates _meta_cache.
    """
    global _host_idx
    result = {}
    batches = [symbols[i:i+batch_size] for i in range(0, len(symbols), batch_size)]

    log.info("Spark: fetching %d batches (%d symbols, batch_size=%d)...",
             len(batches), len(symbols), batch_size)
    t0 = time.time()

    for batch_num, batch in enumerate(batches):
        syms_param = ",".join(f"{s}.NS" for s in batch)
        host = YAHOO_HOSTS[_host_idx % len(YAHOO_HOSTS)]
        _host_idx += 1
        url = YAHOO_SPARK_URL.format(host=host, symbols=syms_param)

        data = _fetch_json(url, timeout=25)

        if not data or "spark" in data:
            log.warning("Spark batch %d failed (got error response)", batch_num + 1)
            continue

        got = _parse_spark_response(data, batch, result)
        log.info("Spark batch %d: %d/%d symbols", batch_num + 1, got, len(batch))

        if batch_num + 1 < len(batches):
            time.sleep(0.5)

    elapsed = time.time() - t0
    log.info("Spark total: %d/%d stocks in %.1fs", len(result), len(symbols), elapsed)
    return result


# ---------------------------------------------------------------------------
# Chart endpoint: full OHLCV for individual symbols
# ---------------------------------------------------------------------------

def _fetch_chart_raw(symbol: str, interval: str = "5m", range_: str = "1d") -> Optional[dict]:
    global _host_idx
    yf_sym = f"{symbol}.NS"
    host = YAHOO_HOSTS[_host_idx % len(YAHOO_HOSTS)]
    _host_idx += 1
    url = YAHOO_CHART_URL.format(host=host, symbol=yf_sym, interval=interval, range=range_)
    data = _fetch_json(url)
    if not data:
        return None
    result = data.get("chart", {}).get("result", [])
    return result[0] if result else None


def _chart_to_df(chart: dict) -> Optional[pd.DataFrame]:
    ts = chart.get("timestamp")
    indicators = chart.get("indicators", {})
    quote = (indicators.get("quote") or [{}])[0]
    if not ts or not quote:
        return None

    closes = quote.get("close", [])
    if not closes:
        return None

    opens = quote.get("open", [])
    highs = quote.get("high", [])
    lows = quote.get("low", [])
    volumes = quote.get("volume", [])

    rows = []
    valid_ts = []
    for i in range(len(ts)):
        c = closes[i] if i < len(closes) and closes[i] is not None else None
        if c is None:
            continue
        o = opens[i] if i < len(opens) and opens[i] is not None else c
        h = highs[i] if i < len(highs) and highs[i] is not None else c
        l = lows[i] if i < len(lows) and lows[i] is not None else c
        v = volumes[i] if i < len(volumes) and volumes[i] is not None else 0
        rows.append({"open": o, "high": h, "low": l, "close": c, "volume": v})
        valid_ts.append(ts[i])

    if not rows:
        return None

    df = pd.DataFrame(rows)
    df["timestamp"] = valid_ts[:len(df)]
    return df


def _chart_to_meta(chart: dict) -> dict:
    meta = chart.get("meta", {})
    return {
        "prev_close": meta.get("chartPreviousClose", meta.get("previousClose", 0)),
        "ltp": meta.get("regularMarketPrice", 0),
        "name": meta.get("longName", meta.get("shortName", "")),
    }


def fetch_chart_single(symbol: str) -> Optional[pd.DataFrame]:
    """Fetch full OHLCV for one stock. Used for chart popup."""
    global _meta_cache
    chart = _fetch_chart_raw(symbol)
    if chart is None:
        return None
    df = _chart_to_df(chart)
    meta = _chart_to_meta(chart)
    if meta and meta.get("prev_close", 0) > 0:
        _meta_cache[symbol] = meta
    return df


def fetch_charts_batch(symbols: list[str], max_workers: int = 4) -> dict:
    """Fetch 5-min OHLCV via spark. Returns { symbol: DataFrame }."""
    return fetch_spark_batch(symbols, full=True)


def fetch_indices() -> dict:
    """Fetch Nifty 50, Bank Nifty, India VIX via chart endpoint (raw symbols, no .NS)."""
    global _host_idx
    indices = {
        "NIFTY": "^NSEI",
        "BANKNIFTY": "^NSEBANK",
        "VIX": "^INDIAVIX",
    }
    result = {}
    for name, yf_sym in indices.items():
        host = YAHOO_HOSTS[_host_idx % len(YAHOO_HOSTS)]
        _host_idx += 1
        url = YAHOO_CHART_URL.format(host=host, symbol=yf_sym, interval="5m", range="1d")
        data = _fetch_json(url, timeout=15)
        if not data:
            continue
        chart_result = data.get("chart", {}).get("result", [])
        if not chart_result:
            continue
        chart = chart_result[0]
        meta = chart.get("meta", {})
        ltp = meta.get("regularMarketPrice", 0)
        prev = meta.get("chartPreviousClose", meta.get("previousClose", 0))
        chg_pct = ((ltp - prev) / prev * 100) if prev else 0
        chg_pts = ltp - prev if prev else 0

        ts_list = chart.get("timestamp", [])
        closes = (chart.get("indicators", {}).get("quote") or [{}])[0].get("close", [])
        spark = []
        for i, c in enumerate(closes):
            if c is not None:
                spark.append(round(c, 2))

        result[name] = {
            "level": round(ltp, 2),
            "prev": round(prev, 2),
            "chg_pct": round(chg_pct, 2),
            "chg_pts": round(chg_pts, 2),
            "spark": spark[-30:] if spark else [],
        }
        log.info("Index %s: %.2f (%.2f%%)", name, ltp, chg_pct)
    return result


def fetch_stock_info_via_charts(symbols: list[str], max_workers: int = 4) -> dict:
    """Fetch stock name + prev_close from meta cache or spark."""
    global _meta_cache
    result = {}
    for sym in symbols:
        if sym in _meta_cache and _meta_cache[sym].get("prev_close", 0) > 0:
            result[sym] = _meta_cache[sym]
    missing = [s for s in symbols if s not in result]
    if not missing:
        return result
    fetch_spark_batch(missing)
    for sym in missing:
        if sym in _meta_cache and _meta_cache[sym].get("prev_close", 0) > 0:
            result[sym] = _meta_cache[sym]
    return result
