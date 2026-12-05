"""
Backtester for the OB detection strategy.
v1: original (every OB trades, tight SL, high R:R targets)
v2: confluence-filtered (trend + BOS + FVG + sweep + wider SL + realistic R:R)
v3*: experimental filters (time, trend gate, fresh zone, entry volume, combined)
"""
import logging
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from .ob_detector import detect_order_blocks, OrderBlock, compute_atr
from .confluence import score_and_filter, ScoredOB
from .nse_fetcher import _fetch_json, YAHOO_HOSTS, YAHOO_CHART_URL
from .strategies import get_strategy, list_strategies, STRATEGIES
from .data_collector import load_symbol_data

IST = timezone(timedelta(hours=5, minutes=30))

log = logging.getLogger(__name__)

_host_idx = 0


@dataclass
class BacktestTrade:
    symbol: str
    date: str
    side: int
    ob_candle_idx: int
    entry: float
    stop_loss: float
    target_1: float
    target_2: float
    entry_time: str = ""
    exit_time: str = ""
    outcome: str = "NO_EXIT"
    pnl_r: float = 0.0
    risk: float = 0.0
    strength: float = 0.0
    zone_lo: float = 0.0
    zone_hi: float = 0.0
    confluence: float = 0.0
    factors: str = ""

    @property
    def as_dict(self):
        d = {
            "symbol": self.symbol,
            "date": self.date,
            "side": "BULL" if self.side == 1 else "BEAR",
            "entry": round(self.entry, 2),
            "sl": round(self.stop_loss, 2),
            "t1": round(self.target_1, 2),
            "t2": round(self.target_2, 2),
            "zone": [round(self.zone_lo, 2), round(self.zone_hi, 2)],
            "entry_time": self.entry_time,
            "exit_time": self.exit_time,
            "outcome": self.outcome,
            "pnl_r": round(self.pnl_r, 2),
            "risk_pct": round(self.risk / self.entry * 100, 2) if self.entry else 0,
            "strength": round(self.strength, 3),
        }
        if self.confluence > 0:
            d["confluence"] = round(self.confluence, 1)
            d["factors"] = self.factors
        return d


def _range_to_days(range_: str) -> int:
    """Convert range string to approximate number of calendar days."""
    if range_.endswith("d"):
        return int(range_[:-1])
    elif range_ == "1mo":
        return 30
    elif range_ == "3mo":
        return 90
    elif range_ == "6mo":
        return 180
    elif range_ == "1y":
        return 365
    return 60


def _fetch_historical(symbol: str, interval: str = "5m", range_: str = "1mo") -> Optional[pd.DataFrame]:
    days_needed = _range_to_days(range_)

    local_df = load_symbol_data(symbol)
    if local_df is not None and len(local_df) > 0:
        now_ts = datetime.now(IST).timestamp()
        cutoff_ts = now_ts - (days_needed * 86400)
        filtered = local_df[local_df["timestamp"] >= cutoff_ts].reset_index(drop=True)
        if len(filtered) >= 20:
            log.debug("Using local data for %s: %d candles", symbol, len(filtered))
            return filtered
        if len(local_df) >= 20:
            log.debug("Using all local data for %s: %d candles (requested %d days, have less)", symbol, len(local_df), days_needed)
            return local_df

    global _host_idx
    yf_sym = f"{symbol}.NS"
    host = YAHOO_HOSTS[_host_idx % len(YAHOO_HOSTS)]
    _host_idx += 1
    url = YAHOO_CHART_URL.format(host=host, symbol=yf_sym, interval=interval, range=range_)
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
        rows.append({"timestamp": ts[i], "open": o, "high": h, "low": l, "close": c, "volume": v})

    if not rows:
        return None
    return pd.DataFrame(rows)


def _split_by_day(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    dates = []
    for ts in df["timestamp"].values:
        dt = datetime.fromtimestamp(int(ts), tz=IST)
        dates.append(dt.strftime("%Y-%m-%d"))
    df = df.copy()
    df["_date"] = dates
    days = {}
    for date in sorted(set(dates)):
        mask = df["_date"] == date
        day_df = df.loc[mask].drop(columns=["_date"]).reset_index(drop=True)
        if len(day_df) >= 10:
            days[date] = day_df
    return days


# ---------------------------------------------------------------------------
# V1 trade simulation (original)
# ---------------------------------------------------------------------------

def _simulate_trade_v1(ob: OrderBlock, candles_after: pd.DataFrame, symbol: str, date: str) -> BacktestTrade:
    trade = BacktestTrade(
        symbol=symbol, date=date, side=ob.side,
        ob_candle_idx=ob.candle_idx,
        entry=ob.entry, stop_loss=ob.stop_loss,
        target_1=ob.target_1, target_2=ob.target_2,
        risk=abs(ob.entry - ob.stop_loss),
        strength=ob.strength,
        zone_lo=ob.zone_lo, zone_hi=ob.zone_hi,
    )
    if trade.risk < 0.01:
        trade.outcome = "NO_ENTRY"
        return trade

    entered = False
    t1_hit = False

    for _, row in candles_after.iterrows():
        h, l = float(row["high"]), float(row["low"])
        ts = int(row["timestamp"]) if "timestamp" in row.index else 0
        ts_str = datetime.fromtimestamp(ts, tz=IST).strftime("%H:%M") if ts else ""

        if not entered:
            if ob.side == 1:
                if l <= ob.entry:
                    entered = True
                    trade.entry_time = ts_str
            else:
                if h >= ob.entry:
                    entered = True
                    trade.entry_time = ts_str
            if not entered:
                continue

        if ob.side == 1:
            current_sl = ob.stop_loss if not t1_hit else ob.entry
            if l <= current_sl:
                trade.outcome = "PARTIAL_WIN" if t1_hit else "LOSS"
                trade.pnl_r = 0.8 if t1_hit else -1.0
                trade.exit_time = ts_str
                return trade
            if h >= ob.target_2:
                trade.outcome = "FULL_WIN"
                trade.pnl_r = 2.2
                trade.exit_time = ts_str
                return trade
            if not t1_hit and h >= ob.target_1:
                t1_hit = True
        else:
            current_sl = ob.stop_loss if not t1_hit else ob.entry
            if h >= current_sl:
                trade.outcome = "PARTIAL_WIN" if t1_hit else "LOSS"
                trade.pnl_r = 0.8 if t1_hit else -1.0
                trade.exit_time = ts_str
                return trade
            if l <= ob.target_2:
                trade.outcome = "FULL_WIN"
                trade.pnl_r = 2.2
                trade.exit_time = ts_str
                return trade
            if not t1_hit and l <= ob.target_1:
                t1_hit = True

    if entered:
        if t1_hit:
            trade.outcome = "PARTIAL_WIN"
            trade.pnl_r = 0.8
        else:
            trade.outcome = "NO_EXIT"
            last_close = float(candles_after["close"].iloc[-1])
            if ob.side == 1:
                trade.pnl_r = round((last_close - ob.entry) / trade.risk, 2) if trade.risk else 0
            else:
                trade.pnl_r = round((ob.entry - last_close) / trade.risk, 2) if trade.risk else 0
    else:
        trade.outcome = "NO_ENTRY"
    return trade


# ---------------------------------------------------------------------------
# V2 trade simulation (confluence)
# ---------------------------------------------------------------------------

def _simulate_trade_v2(ob: OrderBlock, candles_after: pd.DataFrame,
                       symbol: str, date: str, risk: float,
                       strat_cfg: dict | None = None) -> BacktestTrade:
    """
    V2+ simulation with optional v3 filters.
    Base: rejection candle entry with zone hold check.
    Optional filters (from strat_cfg):
      - time_filter: skip entries outside allowed time window
      - fresh_zone: skip if zone was already tested before entry window
      - entry_volume: rejection candle must have above-average volume
    """
    trade = BacktestTrade(
        symbol=symbol, date=date, side=ob.side,
        ob_candle_idx=ob.candle_idx,
        entry=ob.entry, stop_loss=ob.stop_loss,
        target_1=ob.target_1, target_2=ob.target_2,
        risk=risk, strength=ob.strength,
        zone_lo=ob.zone_lo, zone_hi=ob.zone_hi,
    )
    if risk < 0.01:
        trade.outcome = "NO_ENTRY"
        return trade

    cfg = strat_cfg or {}
    use_time_filter = cfg.get("time_filter", False)
    time_start = cfg.get("time_start", "09:30")
    time_end = cfg.get("time_end", "14:30")
    use_entry_volume = cfg.get("entry_volume", False)

    avg_vol = 1.0
    if use_entry_volume and "volume" in candles_after.columns:
        vols = candles_after["volume"].astype(float).values
        pos_vols = vols[vols > 0]
        avg_vol = float(np.mean(pos_vols)) if len(pos_vols) > 0 else 1.0

    t1_r = abs(ob.target_1 - ob.entry) / risk
    t2_r = abs(ob.target_2 - ob.entry) / risk

    entered = False
    t1_hit = False

    for _, row in candles_after.iterrows():
        h, l, o, c = float(row["high"]), float(row["low"]), float(row["open"]), float(row["close"])
        ts = int(row["timestamp"]) if "timestamp" in row.index else 0
        ts_str = datetime.fromtimestamp(ts, tz=IST).strftime("%H:%M") if ts else ""

        if not entered:
            if use_time_filter and ts_str:
                if ts_str < time_start or ts_str > time_end:
                    continue

            if ob.side == 1:
                if l <= ob.entry:
                    if c > o and c >= ob.zone_lo:
                        if use_entry_volume:
                            vol = float(row.get("volume", 0)) if "volume" in row.index else 0
                            if vol < avg_vol:
                                continue
                        entered = True
                        trade.entry_time = ts_str
                    elif c < ob.zone_lo - 0.5 * risk:
                        trade.outcome = "NO_ENTRY"
                        return trade
            else:
                if h >= ob.entry:
                    if c < o and c <= ob.zone_hi:
                        if use_entry_volume:
                            vol = float(row.get("volume", 0)) if "volume" in row.index else 0
                            if vol < avg_vol:
                                continue
                        entered = True
                        trade.entry_time = ts_str
                    elif c > ob.zone_hi + 0.5 * risk:
                        trade.outcome = "NO_ENTRY"
                        return trade
            if not entered:
                continue

        if ob.side == 1:
            current_sl = ob.stop_loss if not t1_hit else ob.entry
            if l <= current_sl:
                trade.outcome = "PARTIAL_WIN" if t1_hit else "LOSS"
                trade.pnl_r = round(0.5 * t1_r, 2) if t1_hit else -1.0
                trade.exit_time = ts_str
                return trade
            if h >= ob.target_2:
                trade.outcome = "FULL_WIN"
                trade.pnl_r = round(0.5 * t1_r + 0.5 * t2_r, 2)
                trade.exit_time = ts_str
                return trade
            if not t1_hit and h >= ob.target_1:
                t1_hit = True
        else:
            current_sl = ob.stop_loss if not t1_hit else ob.entry
            if h >= current_sl:
                trade.outcome = "PARTIAL_WIN" if t1_hit else "LOSS"
                trade.pnl_r = round(0.5 * t1_r, 2) if t1_hit else -1.0
                trade.exit_time = ts_str
                return trade
            if l <= ob.target_2:
                trade.outcome = "FULL_WIN"
                trade.pnl_r = round(0.5 * t1_r + 0.5 * t2_r, 2)
                trade.exit_time = ts_str
                return trade
            if not t1_hit and l <= ob.target_1:
                t1_hit = True

    if entered:
        if t1_hit:
            trade.outcome = "PARTIAL_WIN"
            trade.pnl_r = round(0.5 * t1_r, 2)
        else:
            trade.outcome = "NO_EXIT"
            last_close = float(candles_after["close"].iloc[-1])
            if ob.side == 1:
                trade.pnl_r = round((last_close - ob.entry) / risk, 2)
            else:
                trade.pnl_r = round((ob.entry - last_close) / risk, 2)
    else:
        trade.outcome = "NO_ENTRY"
    return trade


# ---------------------------------------------------------------------------
# V1 calc levels (original)
# ---------------------------------------------------------------------------

def _calc_levels_v1(ob: OrderBlock, price_level: float):
    min_risk = price_level * 0.003
    if ob.side == 1:
        entry = ob.zone_hi
        raw_risk = entry - (ob.zone_lo - 0.15 * ob.atr)
        risk = max(raw_risk, min_risk)
        return entry, entry - risk, entry + 1.6 * risk, entry + 2.8 * risk, risk
    else:
        entry = ob.zone_lo
        raw_risk = (ob.zone_hi + 0.15 * ob.atr) - entry
        risk = max(raw_risk, min_risk)
        return entry, entry + risk, entry - 1.6 * risk, entry - 2.8 * risk, risk


# ---------------------------------------------------------------------------
# V1 backtest (original strategy - kept for comparison)
# ---------------------------------------------------------------------------

def _run_v1(days: dict, sorted_dates: list, symbol: str, mode: str) -> list[BacktestTrade]:
    all_trades = []
    if mode == "nextday":
        for i in range(len(sorted_dates) - 1):
            signal_df = days[sorted_dates[i]]
            trade_df = days[sorted_dates[i + 1]]
            trade_date = sorted_dates[i + 1]

            o = signal_df["open"].values.astype(float)
            h = signal_df["high"].values.astype(float)
            l = signal_df["low"].values.astype(float)
            c = signal_df["close"].values.astype(float)
            v = signal_df["volume"].values.astype(float)

            blocks = detect_order_blocks(o, h, l, c, v)
            if not blocks:
                continue
            best_ob = blocks[0]
            entry, sl, t1, t2, risk = _calc_levels_v1(best_ob, c[-1])
            if risk <= 0:
                continue
            best_ob.entry = round(entry, 2)
            best_ob.stop_loss = round(sl, 2)
            best_ob.target_1 = round(t1, 2)
            best_ob.target_2 = round(t2, 2)

            trade = _simulate_trade_v1(best_ob, trade_df, symbol, trade_date)
            all_trades.append(trade)
    else:
        for date in sorted_dates:
            day_df = days[date]
            cutoff = max(10, int(len(day_df) * 0.4))
            if cutoff >= len(day_df) - 5:
                continue

            o = day_df["open"].values.astype(float)
            h = day_df["high"].values.astype(float)
            l = day_df["low"].values.astype(float)
            c = day_df["close"].values.astype(float)
            v = day_df["volume"].values.astype(float)

            blocks = detect_order_blocks(o[:cutoff], h[:cutoff], l[:cutoff], c[:cutoff], v[:cutoff])
            if not blocks:
                continue
            best_ob = blocks[0]
            entry, sl, t1, t2, risk = _calc_levels_v1(best_ob, c[cutoff - 1])
            if risk <= 0:
                continue
            best_ob.entry = round(entry, 2)
            best_ob.stop_loss = round(sl, 2)
            best_ob.target_1 = round(t1, 2)
            best_ob.target_2 = round(t2, 2)

            remaining = day_df.iloc[cutoff:].reset_index(drop=True)
            if len(remaining) < 3:
                continue
            trade = _simulate_trade_v1(best_ob, remaining, symbol, date)
            all_trades.append(trade)
    return all_trades


# ---------------------------------------------------------------------------
# V2 backtest (confluence strategy)
# ---------------------------------------------------------------------------

def _factors_str(factors: dict) -> str:
    return "+".join(k for k, v in factors.items() if v)


def _is_zone_fresh(ob: OrderBlock, opens, highs, lows, cutoff_idx: int) -> bool:
    """Check if the OB zone was NOT already tested between OB formation and cutoff."""
    for i in range(ob.candle_idx + 2, cutoff_idx):
        if ob.side == 1:
            if lows[i] <= ob.zone_hi and lows[i] >= ob.zone_lo:
                return False
        else:
            if highs[i] >= ob.zone_lo and highs[i] <= ob.zone_hi:
                return False
    return True


def _run_v2(days: dict, sorted_dates: list, symbol: str, mode: str,
            strat_cfg: dict | None = None) -> list[BacktestTrade]:
    cfg = strat_cfg or {}
    min_score = cfg.get("min_score", 4.5)
    require_trend = cfg.get("require_trend", False)
    fresh_zone = cfg.get("fresh_zone", False)
    min_factors = cfg.get("min_factors", 0)
    max_risk_pct = cfg.get("max_risk_pct", 0)

    all_trades = []
    if mode == "nextday":
        for i in range(len(sorted_dates) - 1):
            signal_df = days[sorted_dates[i]]
            trade_df = days[sorted_dates[i + 1]]
            trade_date = sorted_dates[i + 1]

            o = signal_df["open"].values.astype(float)
            h = signal_df["high"].values.astype(float)
            l = signal_df["low"].values.astype(float)
            c = signal_df["close"].values.astype(float)
            v = signal_df["volume"].values.astype(float)

            candidates = detect_order_blocks(o, h, l, c, v)
            if not candidates:
                continue
            scored = score_and_filter(candidates, h, l, c, v, min_score=min_score)
            if not scored:
                continue

            best = _pick_best(scored, require_trend, fresh_zone, min_factors,
                              o, h, l, len(c), max_risk_pct)
            if not best:
                continue

            ob = best.ob
            ob.entry = best.entry
            ob.stop_loss = best.stop_loss
            ob.target_1 = best.target_1
            ob.target_2 = best.target_2

            trade = _simulate_trade_v2(ob, trade_df, symbol, trade_date,
                                       best.risk, strat_cfg=cfg)
            trade.confluence = best.score
            trade.factors = _factors_str(best.factors)
            all_trades.append(trade)
    else:
        for date in sorted_dates:
            day_df = days[date]
            cutoff = max(10, int(len(day_df) * 0.4))
            if cutoff >= len(day_df) - 5:
                continue

            o = day_df["open"].values.astype(float)
            h = day_df["high"].values.astype(float)
            l = day_df["low"].values.astype(float)
            c = day_df["close"].values.astype(float)
            v = day_df["volume"].values.astype(float)

            candidates = detect_order_blocks(o[:cutoff], h[:cutoff], l[:cutoff],
                                             c[:cutoff], v[:cutoff])
            if not candidates:
                continue
            scored = score_and_filter(candidates, h[:cutoff], l[:cutoff],
                                      c[:cutoff], v[:cutoff], min_score=min_score)
            if not scored:
                continue

            best = _pick_best(scored, require_trend, fresh_zone, min_factors,
                              o[:cutoff], h[:cutoff], l[:cutoff], cutoff, max_risk_pct)
            if not best:
                continue

            ob = best.ob
            ob.entry = best.entry
            ob.stop_loss = best.stop_loss
            ob.target_1 = best.target_1
            ob.target_2 = best.target_2

            remaining = day_df.iloc[cutoff:].reset_index(drop=True)
            if len(remaining) < 3:
                continue
            trade = _simulate_trade_v2(ob, remaining, symbol, date,
                                       best.risk, strat_cfg=cfg)
            trade.confluence = best.score
            trade.factors = _factors_str(best.factors)
            all_trades.append(trade)
    return all_trades


def _pick_best(scored: list[ScoredOB], require_trend: bool, fresh_zone: bool,
               min_factors: int, opens, highs, lows, cutoff: int,
               max_risk_pct: float = 0) -> ScoredOB | None:
    """Apply strategy-level filters and return the best surviving OB."""
    for s in scored:
        if require_trend and not s.factors.get("trend", False):
            continue
        if min_factors > 0:
            count = sum(1 for v in s.factors.values() if v)
            if count < min_factors:
                continue
        if fresh_zone and not _is_zone_fresh(s.ob, opens, highs, lows, cutoff):
            continue
        if max_risk_pct > 0 and s.entry > 0:
            risk_pct = s.risk / s.entry * 100
            if risk_pct > max_risk_pct:
                continue
        return s
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def backtest_symbol(symbol: str, range_: str = "1mo", mode: str = "intraday",
                    strategy: str = "v2") -> dict:
    interval = "5m"
    strat_cfg = get_strategy(strategy)
    engine = strat_cfg.get("engine", strategy)
    log.info("Backtesting %s over %s (mode=%s, strategy=%s)...", symbol, range_, mode, strategy)

    df = _fetch_historical(symbol, interval=interval, range_=range_)
    if df is None or len(df) < 20:
        return {
            "symbol": symbol, "range": range_, "mode": mode, "strategy": strategy,
            "error": "Insufficient historical data", "trades": [], "stats": {},
        }

    days = _split_by_day(df)
    min_days = 1 if mode == "intraday" else 2
    if len(days) < min_days:
        return {
            "symbol": symbol, "range": range_, "mode": mode, "strategy": strategy,
            "error": f"Need at least {min_days} trading days", "trades": [], "stats": {},
        }

    sorted_dates = sorted(days.keys())

    if engine == "v1":
        all_trades = _run_v1(days, sorted_dates, symbol, mode)
    else:
        all_trades = _run_v2(days, sorted_dates, symbol, mode, strat_cfg=strat_cfg)

    stats = _compute_stats(all_trades)

    return {
        "symbol": symbol,
        "range": range_,
        "mode": mode,
        "strategy": strategy,
        "strategy_label": strat_cfg.get("label", strategy),
        "interval": interval,
        "days_tested": len(days),
        "trades": [t.as_dict for t in all_trades],
        "stats": stats,
    }


def compare_strategies(symbol: str, strategies: list[str] | None = None,
                       range_: str = "1mo", mode: str = "intraday") -> dict:
    """Run multiple strategies on the same data and return comparison."""
    if strategies is None:
        strategies = list(STRATEGIES.keys())

    interval = "5m"
    df = _fetch_historical(symbol, interval=interval, range_=range_)
    if df is None or len(df) < 20:
        return {"symbol": symbol, "error": "Insufficient data", "results": {}}

    days = _split_by_day(df)
    min_days = 1 if mode == "intraday" else 2
    if len(days) < min_days:
        return {"symbol": symbol, "error": "Not enough trading days", "results": {}}

    sorted_dates = sorted(days.keys())
    results = {}

    for strat_name in strategies:
        strat_cfg = get_strategy(strat_name)
        engine = strat_cfg.get("engine", strat_name)
        if engine == "v1":
            trades = _run_v1(days, sorted_dates, symbol, mode)
        else:
            trades = _run_v2(days, sorted_dates, symbol, mode, strat_cfg=strat_cfg)
        stats = _compute_stats(trades)
        results[strat_name] = {
            "label": strat_cfg.get("label", strat_name),
            "stats": stats,
        }

    return {
        "symbol": symbol,
        "range": range_,
        "mode": mode,
        "days_tested": len(days),
        "results": results,
    }


def _compute_stats(trades: list[BacktestTrade]) -> dict:
    if not trades:
        return {"total_trades": 0}

    completed = [t for t in trades if t.outcome in ("FULL_WIN", "PARTIAL_WIN", "LOSS")]
    no_entry = sum(1 for t in trades if t.outcome == "NO_ENTRY")
    no_exit = sum(1 for t in trades if t.outcome == "NO_EXIT")

    if not completed:
        return {
            "total_trades": len(trades),
            "completed": 0,
            "no_entry": no_entry,
            "no_exit": no_exit,
        }

    wins = [t for t in completed if t.outcome == "FULL_WIN"]
    partials = [t for t in completed if t.outcome == "PARTIAL_WIN"]
    losses = [t for t in completed if t.outcome == "LOSS"]

    pnls = [t.pnl_r for t in completed]
    total_pnl = sum(pnls)
    n = len(completed)

    equity = [0.0]
    for p in pnls:
        equity.append(round(equity[-1] + p, 2))

    peak = 0.0
    max_dd = 0.0
    for e in equity:
        if e > peak:
            peak = e
        dd = peak - e
        if dd > max_dd:
            max_dd = dd

    win_count = len(wins) + len(partials)
    win_rate = win_count / n * 100 if n else 0

    avg_win = float(np.mean([t.pnl_r for t in wins + partials])) if (wins or partials) else 0
    avg_loss = float(np.mean([abs(t.pnl_r) for t in losses])) if losses else 0
    expectancy = (win_rate / 100 * avg_win) - ((1 - win_rate / 100) * avg_loss) if n else 0

    win_sum = sum(t.pnl_r for t in wins + partials)
    loss_sum = sum(t.pnl_r for t in losses)
    profit_factor = abs(win_sum / loss_sum) if loss_sum != 0 else 999

    streak_w = streak_l = max_w = max_l = 0
    for t in completed:
        if t.outcome in ("FULL_WIN", "PARTIAL_WIN"):
            streak_w += 1
            streak_l = 0
        else:
            streak_l += 1
            streak_w = 0
        max_w = max(max_w, streak_w)
        max_l = max(max_l, streak_l)

    return {
        "total_trades": len(trades),
        "completed": n,
        "full_wins": len(wins),
        "partial_wins": len(partials),
        "losses": len(losses),
        "no_entry": no_entry,
        "no_exit": no_exit,
        "win_rate": round(win_rate, 1),
        "avg_pnl_r": round(total_pnl / n, 2) if n else 0,
        "total_pnl_r": round(total_pnl, 2),
        "expectancy": round(expectancy, 2),
        "profit_factor": round(profit_factor, 2),
        "best_trade": round(max(pnls), 2) if pnls else 0,
        "worst_trade": round(min(pnls), 2) if pnls else 0,
        "max_drawdown_r": round(max_dd, 2),
        "max_win_streak": max_w,
        "max_loss_streak": max_l,
        "equity_curve": equity,
        "avg_strength": round(float(np.mean([t.strength for t in completed])), 3),
    }
