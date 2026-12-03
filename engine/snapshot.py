"""
Snapshot builder: orchestrates data fetch -> OB detection -> scoring -> snapshot JSON.
Hybrid data strategy:
  - Spark endpoint for bulk close data (all 134 stocks in ~5 HTTP calls)
  - Chart endpoint for full OHLCV (on-demand for chart popup)
"""
import logging
import time
from datetime import datetime, timezone, timedelta
from typing import Any

import numpy as np
import pandas as pd

from .config import ALL_SYMBOLS, SYMBOL_SECTOR, MARKET_OPEN, MARKET_CLOSE
from .nse_fetcher import (
    fetch_spark_batch, fetch_charts_batch, fetch_chart_single,
    fetch_indices, _meta_cache as yahoo_meta_cache,
)
from . import nse_direct_fetcher
from .stock_names import get_stock_name
from .ob_detector import detect_latest_ob, compute_atr
from .vwap import compute_vwap, vwap_hold
from .scorer import (
    ScoredStock, compute_strength_score, classify_buildup,
    compute_pips, rank_stocks, select_picks,
)
from .sectors import aggregate_sectors, SectorData
from .depth import compute_depth

log = logging.getLogger(__name__)

IST = timezone(timedelta(hours=5, minutes=30))


class MarketEngine:

    def __init__(self):
        self.snapshot: dict | None = None
        self.stock_info: dict = {}
        self.last_refresh: float = 0
        self._last_candles: dict[str, pd.DataFrame] = {}
        self._refresh_count: int = 0
        self._nse_available: bool | None = None
        self._nse_live_cache: dict = {}

    def initialize(self):
        log.info("Initializing %d symbols with live Yahoo data...", len(ALL_SYMBOLS))
        for sym in ALL_SYMBOLS:
            self.stock_info[sym] = {"name": get_stock_name(sym), "prev_close": 0}

        # Fetch ALL stocks upfront via Chromium (bypasses rate limiting)
        all_data = fetch_spark_batch(ALL_SYMBOLS, full=True)
        for sym, df in all_data.items():
            self._last_candles[sym] = df

        for sym, meta in yahoo_meta_cache.items():
            if sym in self.stock_info and meta.get("prev_close", 0) > 0:
                self.stock_info[sym]["prev_close"] = meta["prev_close"]
                if meta.get("name"):
                    self.stock_info[sym]["name"] = meta["name"]

        log.info("Initialized %d stocks (%d with live data)",
                 len(self.stock_info), len(all_data))

    def _try_nse_direct(self) -> dict:
        """Try fetching live data from NSE directly. Returns {symbol: info} or empty."""
        if self._nse_available is False:
            return {}
        try:
            data = nse_direct_fetcher.fetch_fno_live()
            if data:
                self._nse_available = True
                log.info("NSE direct: got %d stocks", len(data))
                return data
        except Exception as e:
            if self._nse_available is None:
                log.info("NSE direct unavailable: %s (will use Yahoo)", e)
            self._nse_available = False
        return {}

    def _apply_nse_live(self, nse_data: dict):
        """Apply NSE direct data to stock_info and build synthetic candle rows."""
        self._nse_live_cache = nse_data
        for sym, info in nse_data.items():
            if sym in self.stock_info:
                si = self.stock_info[sym]
                if info.get("prev_close", 0) > 0:
                    si["prev_close"] = info["prev_close"]
                if info.get("name") and si["name"] == sym:
                    si["name"] = info["name"]

    def refresh(self) -> dict:
        t0 = time.time()
        now = datetime.now(IST)
        self._refresh_count += 1

        symbols = list(self.stock_info.keys()) or ALL_SYMBOLS

        nse_data = self._try_nse_direct() if self._is_market_open(now) else {}
        if nse_data:
            self._apply_nse_live(nse_data)

        new_candles = fetch_spark_batch(symbols, full=True)

        if new_candles:
            for sym, df in new_candles.items():
                existing = self._last_candles.get(sym)
                is_new_spark = "_spark" in df.columns
                has_existing_ohlcv = existing is not None and "_spark" not in existing.columns
                if has_existing_ohlcv and is_new_spark:
                    continue
                self._last_candles[sym] = df

            for sym, meta in yahoo_meta_cache.items():
                if sym in self.stock_info and meta.get("prev_close", 0) > 0:
                    if self.stock_info[sym]["prev_close"] == 0:
                        self.stock_info[sym]["prev_close"] = meta["prev_close"]
                    if meta.get("name") and self.stock_info[sym]["name"] == sym:
                        self.stock_info[sym]["name"] = meta["name"]
        else:
            log.warning("No new data - using cached (%d stocks)", len(self._last_candles))

        candles = self._last_candles
        if not candles:
            log.warning("No candle data at all")
            if self.snapshot:
                return self.snapshot
            return self._empty_snapshot(now)

        scored: list[ScoredStock] = []
        all_volumes = []

        for sym, df in candles.items():
            if df.empty:
                continue
            info = self.stock_info.get(sym, {"name": get_stock_name(sym), "prev_close": 0})
            if info["name"] == sym:
                info["name"] = get_stock_name(sym)
            prev_close = info["prev_close"]
            if not prev_close:
                ymeta = yahoo_meta_cache.get(sym, {})
                prev_close = ymeta.get("prev_close", 0)
                if ymeta.get("name"):
                    info["name"] = ymeta["name"]
            if not prev_close:
                prev_close = df["open"].iloc[0]

            nse_live = self._nse_live_cache.get(sym)
            if nse_live and nse_live.get("ltp", 0) > 0:
                ltp = nse_live["ltp"]
                open_price = nse_live.get("open", 0) or float(df["open"].iloc[0])
                day_high = nse_live.get("high", 0) or float(df["high"].max())
                day_low = nse_live.get("low", 0) or float(df["low"].min())
                total_vol = nse_live.get("volume", 0) or int(df["volume"].sum())
                change_pct = nse_live.get("change_pct", 0)
                change_pts = nse_live.get("change_pts", ltp - prev_close)
                if nse_live.get("prev_close", 0) > 0:
                    prev_close = nse_live["prev_close"]
                if nse_live.get("name") and info["name"] == sym:
                    info["name"] = nse_live["name"]
            else:
                ltp = float(df["close"].iloc[-1])
                open_price = float(df["open"].iloc[0])
                day_high = float(df["high"].max())
                day_low = float(df["low"].min())
                total_vol = int(df["volume"].sum())

                is_spark = "_spark" in df.columns
                if is_spark:
                    ymeta = yahoo_meta_cache.get(sym, {})
                    if ymeta.get("change_pct"):
                        change_pct = ymeta["change_pct"]
                        change_pts = ymeta.get("change_pts", ltp - prev_close)
                    else:
                        change_pct = ((ltp - prev_close) / prev_close * 100) if prev_close else 0
                        change_pts = ltp - prev_close
                else:
                    change_pct = ((ltp - prev_close) / prev_close * 100) if prev_close else 0
                    change_pts = ltp - prev_close

            all_volumes.append(total_vol)

            has_real_candles = len(df) >= 5 and not is_spark

            if has_real_candles:
                vwap_arr = compute_vwap(df)
                current_vwap = float(vwap_arr[-1]) if len(vwap_arr) > 0 else ltp
            else:
                current_vwap = ltp

            ob = detect_latest_ob(df) if has_real_candles else None

            sector = SYMBOL_SECTOR.get(sym, "Other")
            side = 1 if change_pct > 0 else -1

            stock = ScoredStock(
                symbol=sym,
                name=info["name"],
                sector=sector,
                ltp=round(ltp, 2),
                change_pct=round(change_pct, 2),
                change_pts=round(change_pts, 2),
                prev_close=round(prev_close, 2),
                open_price=round(open_price, 2),
                day_high=round(day_high, 2),
                day_low=round(day_low, 2),
                volume=total_vol,
                volume_weight=0,
                side=side,
                group="bull" if side > 0 else "bear",
                p=0,
                ob=ob,
                vwap=round(current_vwap, 2),
            )
            scored.append(stock)

        if not scored:
            return self._empty_snapshot(now)

        if all_volumes:
            vol_with_data = [v for v in all_volumes if v > 0]
            median_vol = float(np.median(vol_with_data)) if vol_with_data else 1
            for s in scored:
                s.volume_weight = round(s.volume / median_vol, 2) if median_vol > 0 else 1.0

        sectors = aggregate_sectors(scored)
        sec_chg_map = {sec.sector: sec.change_pct for sec in sectors}

        for s in scored:
            sec_chg = sec_chg_map.get(s.sector, 0)
            sector_aligned = (np.sign(sec_chg) == s.side) or abs(s.change_pct - sec_chg) >= 1.5
            ob_strength = s.ob.strength if s.ob else 0.3
            s.vwap_hold = vwap_hold(s.ltp, s.vwap, s.side)
            s.p = compute_strength_score(
                change_pct=s.change_pct,
                ob_strength=ob_strength,
                vwap_holding=s.vwap_hold,
                volume_weight=s.volume_weight,
                sector_aligned=sector_aligned,
            )

        for s in scored:
            s.buildup = classify_buildup(s.change_pct, s.side)

        rank_stocks(scored)

        for s in scored:
            sec_chg = sec_chg_map.get(s.sector, 0)
            s.pips = compute_pips(s, sec_chg)

        buy_picks, sell_picks = select_picks(scored)
        depth = compute_depth(scored)

        def pick_with_chart(s: ScoredStock) -> dict:
            d = s.as_dict
            df = self._last_candles.get(s.symbol)
            if df is not None and "_spark" not in df.columns and len(df) >= 5:
                vwap_arr = compute_vwap(df)
                has_ts = "timestamp" in df.columns
                candles = []
                for i, (_, row) in enumerate(df.iterrows()):
                    t_val = int(row["timestamp"]) if has_ts else i
                    candles.append({
                        "t": t_val,
                        "o": round(float(row["open"]), 2),
                        "h": round(float(row["high"]), 2),
                        "l": round(float(row["low"]), 2),
                        "c": round(float(row["close"]), 2),
                        "v": int(row["volume"]),
                    })
                vap = self._compute_vap(df)
                d["chart"] = {
                    "candles": candles,
                    "vwap": [round(v, 2) for v in vwap_arr.tolist()],
                    "vap": vap,
                }
            return d

        indices = {}
        if self._nse_available:
            try:
                indices = nse_direct_fetcher.fetch_indices_live()
            except Exception:
                pass
        if not indices:
            try:
                indices = fetch_indices()
            except Exception as e:
                log.warning("Index fetch failed: %s", e)

        walls = self._compute_walls(scored)

        elapsed_min = self._elapsed_minutes(now)
        feed_source = "nse" if nse_data else "yahoo"
        self.snapshot = {
            "meta": {
                "status": "live" if self._is_market_open(now) else "closed",
                "clock": now.strftime("%H:%M:%S"),
                "generated_at_ist": now.strftime("%Y-%m-%d %H:%M:%S"),
                "open": MARKET_OPEN,
                "el": min(elapsed_min, 375),
                "feed": feed_source,
            },
            "stocks": [self._stock_with_spark(s) for s in scored],
            "sectors": [sec.as_dict for sec in sectors],
            "depth": depth,
            "picks": {
                "buy": [pick_with_chart(s) for s in buy_picks],
                "sell": [pick_with_chart(s) for s in sell_picks],
            },
            "indices": indices,
            "walls": walls,
            "summary": {
                "nBull": sum(1 for s in scored if s.side > 0),
                "nBear": sum(1 for s in scored if s.side < 0),
                "total": len(scored),
            },
        }

        self.last_refresh = time.time()
        log.info(
            "Snapshot built: %d stocks, %d sectors, %d bull / %d bear in %.1fs",
            len(scored), len(sectors),
            self.snapshot["summary"]["nBull"],
            self.snapshot["summary"]["nBear"],
            time.time() - t0,
        )
        return self.snapshot

    def _stock_with_spark(self, s: 'ScoredStock') -> dict:
        d = s.as_dict
        df = self._last_candles.get(s.symbol)
        if df is not None and not df.empty:
            closes = df["close"].dropna().tolist()
            d["spark"] = [round(c, 2) for c in closes[-30:]]
        return d

    def get_stock_chart(self, symbol: str) -> dict | None:
        """On-demand full OHLCV chart for one stock."""
        df = self._last_candles.get(symbol)

        if df is None or "_spark" in df.columns or len(df) < 3:
            fresh = fetch_chart_single(symbol)
            if fresh is not None and not fresh.empty:
                df = fresh
                self._last_candles[symbol] = df

        if df is None or df.empty:
            return None

        is_spark = "_spark" in df.columns
        if is_spark:
            chart = {
                "symbol": symbol,
                "candles": [],
                "vwap": [],
            }
            has_ts = "timestamp" in df.columns
            for i, (_, row) in enumerate(df.iterrows()):
                t_val = int(row["timestamp"]) if has_ts else i
                c = round(float(row["close"]), 2)
                chart["candles"].append({
                    "t": t_val, "o": c, "h": c, "l": c, "c": c, "v": 0,
                })
            return chart

        vwap_arr = compute_vwap(df)
        ob = detect_latest_ob(df)

        chart = {
            "symbol": symbol,
            "candles": [],
            "vwap": [round(v, 2) for v in vwap_arr.tolist()],
        }

        has_ts = "timestamp" in df.columns
        for i, (_, row) in enumerate(df.iterrows()):
            t_val = int(row["timestamp"]) if has_ts else i
            chart["candles"].append({
                "t": t_val,
                "o": round(float(row["open"]), 2),
                "h": round(float(row["high"]), 2),
                "l": round(float(row["low"]), 2),
                "c": round(float(row["close"]), 2),
                "v": int(row["volume"]),
            })

        if ob:
            chart["ob"] = {
                "side": ob.side,
                "candle": ob.candle_idx,
                "zone": [ob.zone_lo, ob.zone_hi],
                "entry": ob.entry,
                "sl": ob.stop_loss,
                "t1": ob.target_1,
                "t2": ob.target_2,
                "atr": ob.atr,
                "strength": ob.strength,
            }

        chart["vap"] = self._compute_vap(df)
        return chart

    def _is_market_open(self, now: datetime) -> bool:
        if now.weekday() >= 5:
            return False
        t = now.time()
        from datetime import time as dtime
        return dtime(9, 15) <= t <= dtime(15, 30)

    def _elapsed_minutes(self, now: datetime) -> int:
        t = now.time()
        mins_since_open = (t.hour * 60 + t.minute) - (9 * 60 + 15)
        return max(0, min(375, mins_since_open))

    @staticmethod
    def _compute_walls(scored: list) -> list:
        """Price-change levels where stocks cluster - shown as blue wall lines."""
        changes = [s.change_pct for s in scored]
        if not changes:
            return []
        levels = [3, 2, 1, 0.5, -0.5, -0.75, -1, -1.5, -2, -3]
        walls = []
        total = len(changes)
        for lv in levels:
            count = sum(1 for c in changes if abs(c - lv) <= 0.3)
            density = count / total if total else 0
            if density >= 0.03:
                walls.append({"lv": lv, "n": count, "d": round(density, 3)})
        return walls

    @staticmethod
    def _compute_vap(df, n_bins: int = 18) -> list:
        """Volume-at-price profile from OHLCV DataFrame."""
        if df is None or df.empty or "_spark" in df.columns or len(df) < 3:
            return []
        highs = df["high"].values
        lows = df["low"].values
        volumes = df["volume"].values
        price_lo, price_hi = float(lows.min()), float(highs.max())
        rg = price_hi - price_lo
        if rg <= 0:
            return []
        bins = [0.0] * n_bins
        for i in range(len(df)):
            lo_frac = (float(lows[i]) - price_lo) / rg * n_bins
            hi_frac = (float(highs[i]) - price_lo) / rg * n_bins
            span = max(hi_frac - lo_frac, 1e-6)
            for k in range(max(0, int(lo_frac)), min(n_bins, int(hi_frac) + 1)):
                overlap = min(hi_frac, k + 1) - max(lo_frac, k)
                if overlap > 0:
                    bins[k] += float(volumes[i]) * overlap / span
        mx = max(bins) if bins else 1
        if mx > 0:
            bins = [round(b / mx, 3) for b in bins]
        return bins

    def _empty_snapshot(self, now: datetime) -> dict:
        return {
            "meta": {
                "status": "closed",
                "clock": now.strftime("%H:%M:%S"),
                "generated_at_ist": now.strftime("%Y-%m-%d %H:%M:%S"),
                "open": MARKET_OPEN,
                "el": 0,
            },
            "stocks": [],
            "sectors": [],
            "depth": {"bull": [], "bear": [], "binSize": 0.1, "nBins": 0, "nBull": 0, "nBear": 0},
            "picks": {"buy": [], "sell": []},
            "indices": {},
            "walls": [],
            "summary": {"nBull": 0, "nBear": 0, "total": 0},
        }
