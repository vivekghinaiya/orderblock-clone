"""
Daily 5m candle collector for VOrderBlock.
Fetches today's 5m OHLCV from Yahoo Finance and appends to per-symbol Parquet files.
Run after market close (after 15:35 IST) via cron or manually.

Storage: data/{SYMBOL}.parquet  (one file per stock, append-only)
Schema: timestamp(int), open, high, low, close, volume, date(str)

Usage:
  python -m engine.data_collector              # collect today for all symbols
  python -m engine.data_collector RELIANCE     # collect today for one symbol
  python -m engine.data_collector --backfill   # backfill max available (60 days)
  python -m engine.data_collector --status     # show collection status
"""

import os
import sys
import time
import logging
from datetime import datetime, timedelta, timezone, date
from pathlib import Path

import numpy as np
import pandas as pd

from .nse_fetcher import _fetch_json, YAHOO_HOSTS, YAHOO_CHART_URL
from .config import ALL_SYMBOLS

IST = timezone(timedelta(hours=5, minutes=30))
DATA_DIR = Path(__file__).parent.parent / "data"

log = logging.getLogger(__name__)

_host_idx = 0


def _fetch_5m(symbol: str, range_: str = "5d") -> pd.DataFrame | None:
    global _host_idx
    yf_sym = f"{symbol}.NS"
    host = YAHOO_HOSTS[_host_idx % len(YAHOO_HOSTS)]
    _host_idx += 1
    url = YAHOO_CHART_URL.format(host=host, symbol=yf_sym, interval="5m", range=range_)
    data = _fetch_json(url, timeout=30)
    if not data:
        return None
    result = data.get("chart", {}).get("result", [])
    if not result:
        return None
    chart = result[0]
    ts = chart.get("timestamp")
    quote = (chart.get("indicators", {}).get("quote") or [{}])[0]
    if not ts or not quote.get("close"):
        return None

    rows = []
    for i in range(len(ts)):
        c = quote["close"][i] if i < len(quote.get("close", [])) and quote["close"][i] is not None else None
        if c is None:
            continue
        o = quote["open"][i] if i < len(quote.get("open", [])) and quote["open"][i] is not None else c
        h = quote["high"][i] if i < len(quote.get("high", [])) and quote["high"][i] is not None else c
        l = quote["low"][i] if i < len(quote.get("low", [])) and quote["low"][i] is not None else c
        v = quote["volume"][i] if i < len(quote.get("volume", [])) and quote["volume"][i] is not None else 0
        dt = datetime.fromtimestamp(int(ts[i]), tz=IST)
        rows.append({
            "timestamp": int(ts[i]),
            "open": float(o),
            "high": float(h),
            "low": float(l),
            "close": float(c),
            "volume": int(v),
            "date": dt.strftime("%Y-%m-%d"),
        })

    if not rows:
        return None
    return pd.DataFrame(rows)


def _load_existing(symbol: str) -> pd.DataFrame | None:
    path = DATA_DIR / f"{symbol}.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


def _save(symbol: str, df: pd.DataFrame):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{symbol}.csv"
    df.to_csv(path, index=False)


def collect_symbol(symbol: str, range_: str = "5d", force: bool = False) -> dict:
    """Fetch and append new 5m candles for a symbol."""
    new_df = _fetch_5m(symbol, range_=range_)
    if new_df is None or len(new_df) == 0:
        return {"symbol": symbol, "status": "no_data", "added": 0}

    existing = _load_existing(symbol)
    if existing is not None and len(existing) > 0:
        existing_ts = set(existing["timestamp"].values)
        mask = ~new_df["timestamp"].isin(existing_ts)
        to_add = new_df[mask]
        if len(to_add) == 0 and not force:
            return {"symbol": symbol, "status": "up_to_date", "added": 0, "total": len(existing)}
        combined = pd.concat([existing, to_add], ignore_index=True)
        combined = combined.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    else:
        combined = new_df.sort_values("timestamp").reset_index(drop=True)
        to_add = new_df

    _save(symbol, combined)
    return {
        "symbol": symbol,
        "status": "updated",
        "added": len(to_add) if 'to_add' in dir() else len(new_df),
        "total": len(combined),
        "days": combined["date"].nunique(),
        "first": combined["date"].min(),
        "last": combined["date"].max(),
    }


def backfill_symbol(symbol: str) -> dict:
    """Backfill maximum available history (60 days at 5m)."""
    return collect_symbol(symbol, range_="60d", force=True)


def collect_all(symbols: list[str] | None = None, range_: str = "5d",
                backfill: bool = False) -> list[dict]:
    """Collect data for all symbols."""
    if symbols is None:
        symbols = ALL_SYMBOLS
    results = []
    total = len(symbols)
    for i, sym in enumerate(symbols):
        if (i + 1) % 20 == 0 or i == 0:
            print(f"[{i+1}/{total}] {sym}...", flush=True)
        try:
            if backfill:
                r = backfill_symbol(sym)
            else:
                r = collect_symbol(sym, range_=range_)
            results.append(r)
        except Exception as e:
            results.append({"symbol": sym, "status": "error", "error": str(e)})
        time.sleep(0.1)
    return results


def get_status(symbols: list[str] | None = None) -> dict:
    """Get collection status for all symbols."""
    if symbols is None:
        symbols = ALL_SYMBOLS
    stats = {"total_symbols": len(symbols), "collected": 0, "total_candles": 0,
             "total_days": 0, "oldest": None, "newest": None, "symbols": []}
    for sym in symbols:
        existing = _load_existing(sym)
        if existing is not None and len(existing) > 0:
            stats["collected"] += 1
            stats["total_candles"] += len(existing)
            days = existing["date"].nunique()
            stats["total_days"] = max(stats["total_days"], days)
            first = existing["date"].min()
            last = existing["date"].max()
            if stats["oldest"] is None or first < stats["oldest"]:
                stats["oldest"] = first
            if stats["newest"] is None or last > stats["newest"]:
                stats["newest"] = last
            stats["symbols"].append({
                "symbol": sym, "candles": len(existing), "days": days,
                "first": first, "last": last,
            })
    return stats


def load_symbol_data(symbol: str) -> pd.DataFrame | None:
    """Load stored 5m data for backtesting. Returns DataFrame with same schema as Yahoo fetch."""
    df = _load_existing(symbol)
    if df is None or len(df) == 0:
        return None
    return df[["timestamp", "open", "high", "low", "close", "volume"]].copy()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    args = sys.argv[1:]
    if "--status" in args:
        s = get_status()
        print(f"\nCollection Status:")
        print(f"  Symbols collected: {s['collected']}/{s['total_symbols']}")
        print(f"  Total candles: {s['total_candles']:,}")
        print(f"  Max days per symbol: {s['total_days']}")
        print(f"  Date range: {s['oldest']} to {s['newest']}")
        if s['symbols']:
            by_days = sorted(s['symbols'], key=lambda x: x['days'], reverse=True)
            print(f"\n  Top 5 by coverage:")
            for x in by_days[:5]:
                print(f"    {x['symbol']}: {x['days']} days, {x['candles']:,} candles ({x['first']} to {x['last']})")
            low = [x for x in by_days if x['days'] < 10]
            if low:
                print(f"\n  Low coverage ({len(low)} symbols < 10 days)")
    elif "--backfill" in args:
        syms = [a for a in args if a != "--backfill"]
        if syms:
            results = collect_all(syms, backfill=True)
        else:
            results = collect_all(backfill=True)
        ok = sum(1 for r in results if r["status"] == "updated")
        print(f"\nBackfill complete: {ok}/{len(results)} symbols updated")
        for r in results:
            if r["status"] == "updated":
                print(f"  {r['symbol']}: {r['added']} new candles, {r['total']} total, {r['days']} days ({r['first']} to {r['last']})")
    else:
        syms = [a for a in args if not a.startswith("--")]
        if syms:
            results = collect_all(syms)
        else:
            results = collect_all()
        ok = sum(1 for r in results if r["status"] in ("updated", "up_to_date"))
        added = sum(r.get("added", 0) for r in results)
        print(f"\nCollection complete: {ok}/{len(results)} OK, {added} new candles added")
