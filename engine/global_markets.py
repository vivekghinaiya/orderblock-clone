"""
Global Markets Engine - US Stocks & Forex
Yahoo Finance only. Completely independent from NSE engine.
Does NOT touch or modify any NSE code paths.
"""
import logging
import time
from datetime import datetime, timezone, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from .nse_fetcher import _fetch_json, YAHOO_HOSTS, YAHOO_SPARK_URL, YAHOO_CHART_URL
from .ob_detector import detect_latest_ob, compute_atr
from .confluence import score_and_filter, compute_htf_trend
from .vwap import compute_vwap
from .strategies import STRATEGIES

log = logging.getLogger(__name__)

_host_idx = 0

US_SYMBOLS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "AVGO",
    "JPM", "V", "UNH", "MA", "HD", "PG", "JNJ", "COST", "ABBV", "MRK",
    "BAC", "PEP", "KO", "LLY", "ADBE", "CRM", "AMD", "NFLX", "TMO",
    "WMT", "DIS", "CSCO", "PFE", "NKE", "XOM", "CVX", "GS", "MS",
    "BA", "CAT", "HON", "LOW", "PYPL", "UBER", "PLTR", "COIN",
    "INTC", "ABT", "GE", "C", "SQ", "RIVN",
]

US_NAMES = {
    "AAPL": "Apple", "MSFT": "Microsoft", "GOOGL": "Alphabet",
    "AMZN": "Amazon", "META": "Meta", "NVDA": "NVIDIA",
    "TSLA": "Tesla", "AVGO": "Broadcom", "JPM": "JPMorgan",
    "V": "Visa", "UNH": "UnitedHealth", "MA": "Mastercard",
    "HD": "Home Depot", "PG": "Procter & Gamble", "JNJ": "J&J",
    "COST": "Costco", "ABBV": "AbbVie", "MRK": "Merck",
    "BAC": "Bank of America", "PEP": "PepsiCo", "KO": "Coca-Cola",
    "LLY": "Eli Lilly", "ADBE": "Adobe", "CRM": "Salesforce",
    "AMD": "AMD", "NFLX": "Netflix", "TMO": "Thermo Fisher",
    "WMT": "Walmart", "DIS": "Disney", "CSCO": "Cisco",
    "PFE": "Pfizer", "NKE": "Nike", "XOM": "ExxonMobil",
    "CVX": "Chevron", "GS": "Goldman Sachs", "MS": "Morgan Stanley",
    "BA": "Boeing", "CAT": "Caterpillar", "HON": "Honeywell",
    "LOW": "Lowe's", "PYPL": "PayPal", "UBER": "Uber",
    "PLTR": "Palantir", "COIN": "Coinbase", "INTC": "Intel",
    "ABT": "Abbott", "GE": "GE Aerospace", "C": "Citigroup",
    "SQ": "Block", "RIVN": "Rivian",
}

US_SECTORS = {
    "AAPL": "Tech", "MSFT": "Tech", "GOOGL": "Tech", "AMZN": "Consumer",
    "META": "Tech", "NVDA": "Tech", "TSLA": "Auto", "AVGO": "Tech",
    "JPM": "Finance", "V": "Finance", "UNH": "Healthcare", "MA": "Finance",
    "HD": "Consumer", "PG": "Consumer", "JNJ": "Healthcare", "COST": "Consumer",
    "ABBV": "Healthcare", "MRK": "Healthcare", "BAC": "Finance", "PEP": "Consumer",
    "KO": "Consumer", "LLY": "Healthcare", "ADBE": "Tech", "CRM": "Tech",
    "AMD": "Tech", "NFLX": "Tech", "TMO": "Healthcare", "WMT": "Consumer",
    "DIS": "Media", "CSCO": "Tech", "PFE": "Healthcare", "NKE": "Consumer",
    "XOM": "Energy", "CVX": "Energy", "GS": "Finance", "MS": "Finance",
    "BA": "Industrial", "CAT": "Industrial", "HON": "Industrial", "LOW": "Consumer",
    "PYPL": "Tech", "UBER": "Tech", "PLTR": "Tech", "COIN": "Finance",
    "INTC": "Tech", "ABT": "Healthcare", "GE": "Industrial", "C": "Finance",
    "SQ": "Tech", "RIVN": "Auto",
}

FOREX_SYMBOLS = [
    "EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD", "NZDUSD",
    "EURGBP", "EURJPY", "GBPJPY", "AUDJPY", "EURAUD", "EURCAD",
    "GBPCAD", "NZDJPY", "AUDCAD", "AUDNZD", "CHFJPY", "CADJPY", "GBPCHF",
]

FOREX_NAMES = {s: s[:3] + "/" + s[3:] for s in FOREX_SYMBOLS}

ET = timezone(timedelta(hours=-5))
IST = timezone(timedelta(hours=5, minutes=30))


def _yahoo_sym(symbol: str, market: str) -> str:
    if market == "forex":
        return f"{symbol}=X"
    elif market == "nse":
        return f"{symbol}.NS"
    return symbol


def _is_us_market_open(now: datetime) -> bool:
    et = now.astimezone(ET)
    if et.weekday() >= 5:
        return False
    t = et.hour * 60 + et.minute
    return 9 * 60 + 30 <= t <= 16 * 60


def _is_forex_open(now: datetime) -> bool:
    utc = now.astimezone(timezone.utc)
    if utc.weekday() == 5:
        return False
    if utc.weekday() == 6 and utc.hour < 22:
        return False
    if utc.weekday() == 4 and utc.hour >= 22:
        return False
    return True


def _detect_best_ob(df, min_factors=0, max_risk_pct=0, require_trend=False):
    """Run OB detection + confluence scoring. Same as snapshot.py but standalone."""
    if df is None or df.empty or len(df) < 20:
        return None, 0, ""
    try:
        obs = detect_latest_ob(df)
        if not obs:
            return None, 0, ""
        atr = compute_atr(df)
        htf_trend = compute_htf_trend(df)
        scored = score_and_filter(obs, df, atr, htf_trend)
        if not scored:
            return obs[0] if obs else None, 0, ""
        best = max(scored, key=lambda x: x.score)
        if min_factors and sum([
            best.has_bos, best.trend_aligned, best.has_fvg,
            best.liquidity_swept, best.impulse_strong,
            best.volume_confirmed, best.tight_zone,
        ]) < min_factors:
            return obs[0] if obs else None, 0, ""
        if max_risk_pct and best.ob.entry:
            risk = abs(best.ob.entry - best.ob.stop_loss) / max(best.ob.entry, 1) * 100
            if risk > max_risk_pct:
                return obs[0] if obs else None, 0, ""
        if require_trend and not best.trend_aligned:
            return obs[0] if obs else None, 0, ""
        factors = []
        if best.has_bos: factors.append("BOS")
        if best.trend_aligned: factors.append("TREND")
        if best.has_fvg: factors.append("FVG")
        if best.liquidity_swept: factors.append("SWEEP")
        if best.impulse_strong: factors.append("IMPULSE")
        if best.volume_confirmed: factors.append("VOL")
        if best.tight_zone: factors.append("TIGHT")
        return best.ob, best.score, "+".join(factors)
    except Exception as e:
        log.debug("OB detection failed: %s", e)
        return None, 0, ""


class GlobalEngine:
    """Lightweight market engine for US/Forex. Yahoo Finance only."""

    def __init__(self, market_id: str):
        self.market_id = market_id
        if market_id == "us":
            self.symbols = list(US_SYMBOLS)
            self.names = US_NAMES
            self.sectors = US_SECTORS
            self.suffix = ""
            self.is_open = _is_us_market_open
        else:
            self.symbols = list(FOREX_SYMBOLS)
            self.names = FOREX_NAMES
            self.sectors = {}
            self.suffix = "=X"
            self.is_open = _is_forex_open
        self._candle_cache: dict[str, pd.DataFrame] = {}
        self._meta_cache: dict[str, dict] = {}
        self._last_refresh = 0.0
        self.snapshot: dict | None = None

    def get_snapshot(self) -> dict:
        now = time.time()
        if self.snapshot and now - self._last_refresh < 15:
            return self.snapshot
        return self.refresh()

    def refresh(self) -> dict:
        global _host_idx
        now = datetime.now(timezone.utc)
        market_open = self.is_open(now)
        t0 = time.time()

        batches = [self.symbols[i:i+20] for i in range(0, len(self.symbols), 20)]
        all_spark: dict[str, pd.DataFrame] = {}

        for batch in batches:
            syms_param = ",".join(f"{s}{self.suffix}" for s in batch)
            host = YAHOO_HOSTS[_host_idx % len(YAHOO_HOSTS)]
            _host_idx += 1
            url = YAHOO_SPARK_URL.format(host=host, symbols=syms_param)
            data = _fetch_json(url, timeout=25)
            if not data or "spark" in data:
                continue
            for sym in batch:
                key = f"{sym}{self.suffix}"
                sdata = data.get(key)
                if not sdata or not sdata.get("close"):
                    continue
                timestamps = sdata.get("timestamp", [])
                closes = sdata.get("close", [])
                n = min(len(timestamps), len(closes))
                valid = [(timestamps[i], closes[i]) for i in range(n) if closes[i] is not None]
                if not valid:
                    continue
                rows = [{"timestamp": t, "open": c, "high": c, "low": c, "close": c, "volume": 0} for t, c in valid]
                all_spark[sym] = pd.DataFrame(rows)
                all_spark[sym]["_spark"] = True
                prev = sdata.get("previousClose") or sdata.get("chartPreviousClose", 0)
                ltp = valid[-1][1] if valid else 0
                self._meta_cache[sym] = {
                    "prev_close": prev or 0,
                    "ltp": ltp,
                    "change_pct": sdata.get("fulldayChangePercent", 0),
                    "change_pts": sdata.get("fulldayChange", 0),
                }
            time.sleep(0.3)

        stocks = []
        for sym in self.symbols:
            meta = self._meta_cache.get(sym, {})
            ltp = meta.get("ltp", 0)
            prev = meta.get("prev_close", 0)
            if not ltp and sym in all_spark:
                df = all_spark[sym]
                ltp = float(df["close"].iloc[-1]) if not df.empty else 0
            if not ltp:
                continue
            change_pct = meta.get("change_pct", 0)
            change_pts = meta.get("change_pts", 0)
            if not change_pct and prev and prev > 0:
                change_pts = ltp - prev
                change_pct = change_pts / prev * 100

            spark_data = []
            if sym in all_spark and not all_spark[sym].empty:
                spark_data = all_spark[sym]["close"].tolist()[-30:]
                self._candle_cache[sym] = all_spark[sym]

            ob_data = None
            cached = self._candle_cache.get(sym)
            if cached is not None and "_spark" not in cached.columns and len(cached) >= 20:
                ob, cf, cff = _detect_best_ob(cached)
                if ob and hasattr(ob, "entry") and ob.entry:
                    entry = ob.entry
                    sl = ob.stop_loss
                    risk_abs = abs(entry - sl)
                    rr = abs(ob.target_2 - entry) / max(risk_abs, 0.01)
                    ob_data = {
                        "z": [ob.zone_lo, ob.zone_hi],
                        "e": [ob.entry_lo, ob.entry_hi, entry],
                        "sl": sl,
                        "t": [ob.target_1, ob.target_2],
                        "rr": round(rr, 1),
                        "risk": round(risk_abs / max(entry, 1) * 100, 2),
                        "cf": cf,
                        "cff": cff,
                    }

            stocks.append({
                "s": sym,
                "n": self.names.get(sym, sym),
                "sec": self.sectors.get(sym, ""),
                "l": round(ltp, 5 if self.market_id == "forex" else 2),
                "c": round(change_pct, 2),
                "cp": round(change_pts, 5 if self.market_id == "forex" else 2),
                "g": "bull" if change_pct >= 0 else "bear",
                "spark": spark_data,
                "x": ob_data,
            })

        stocks.sort(key=lambda s: abs(s["c"]), reverse=True)

        if self.market_id == "us":
            et = now.astimezone(ET)
            clock = et.strftime("%H:%M:%S") + " ET"
        else:
            utc = now.astimezone(timezone.utc)
            clock = utc.strftime("%H:%M:%S") + " UTC"

        self.snapshot = {
            "meta": {
                "status": "live" if market_open else "closed",
                "clock": clock,
                "market": self.market_id,
                "count": len(stocks),
            },
            "stocks": stocks,
        }
        self._last_refresh = time.time()
        log.info("Global %s refresh: %d stocks in %.1fs", self.market_id, len(stocks), time.time() - t0)
        return self.snapshot

    def get_chart(self, symbol: str, strategy: str = "v2") -> dict | None:
        global _host_idx
        strat = STRATEGIES.get(strategy, STRATEGIES["v2"])

        df = self._candle_cache.get(symbol)
        if df is None or "_spark" in df.columns or len(df) < 3:
            yf_sym = f"{symbol}{self.suffix}"
            host = YAHOO_HOSTS[_host_idx % len(YAHOO_HOSTS)]
            _host_idx += 1
            url = YAHOO_CHART_URL.format(host=host, symbol=yf_sym, interval="5m", range="1mo")
            data = _fetch_json(url, timeout=30)
            if not data:
                return None
            result = data.get("chart", {}).get("result", [])
            if not result:
                return None
            chart_data = result[0]
            ts = chart_data.get("timestamp")
            quote = (chart_data.get("indicators", {}).get("quote") or [{}])[0]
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
                rows.append({"timestamp": ts[i], "open": o, "high": h, "low": l, "close": c, "volume": v})
            if not rows:
                return None
            df = pd.DataFrame(rows)
            self._candle_cache[symbol] = df

        if df is None or df.empty:
            return None

        is_spark = "_spark" in df.columns
        if is_spark:
            candles = []
            for _, row in df.iterrows():
                c = round(float(row["close"]), 5 if self.market_id == "forex" else 2)
                candles.append({"t": int(row["timestamp"]), "o": c, "h": c, "l": c, "c": c, "v": 0})
            return {"symbol": symbol, "candles": candles, "vwap": [], "ob": None}

        dec = 5 if self.market_id == "forex" else 2
        vwap_arr = compute_vwap(df)
        ob, cf, cff = _detect_best_ob(
            df,
            min_factors=strat.get("min_factors", 0),
            max_risk_pct=strat.get("max_risk_pct", 0),
            require_trend=strat.get("require_trend", False),
        )

        chart = {
            "symbol": symbol,
            "candles": [],
            "vwap": [round(v, dec) for v in vwap_arr.tolist()],
        }

        for _, row in df.iterrows():
            chart["candles"].append({
                "t": int(row["timestamp"]),
                "o": round(float(row["open"]), dec),
                "h": round(float(row["high"]), dec),
                "l": round(float(row["low"]), dec),
                "c": round(float(row["close"]), dec),
                "v": int(row.get("volume", 0)),
            })

        if ob and hasattr(ob, "entry") and ob.entry:
            entry = ob.entry
            sl = ob.stop_loss
            risk_abs = abs(entry - sl)
            chart["ob"] = {
                "side": ob.side,
                "candle": ob.candle_idx,
                "zone": [round(ob.zone_lo, dec), round(ob.zone_hi, dec)],
                "entry": round(entry, dec),
                "sl": round(sl, dec),
                "t1": round(ob.target_1, dec),
                "t2": round(ob.target_2, dec),
                "atr": round(compute_atr(df), dec),
                "cf": cf,
                "cff": cff,
            }
        else:
            chart["ob"] = None

        return chart
