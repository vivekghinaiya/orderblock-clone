"""
Backtester for the OB detection strategy.
Fetches historical data, detects OBs per day, simulates trades, tracks outcomes.
Answers the question: does this strategy actually work on real data?
"""
import logging
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from .ob_detector import detect_order_blocks, OrderBlock
from .nse_fetcher import _fetch_json, YAHOO_HOSTS, YAHOO_CHART_URL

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

    @property
    def as_dict(self):
        return {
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


def _fetch_historical(symbol: str, interval: str = "5m", range_: str = "1mo") -> Optional[pd.DataFrame]:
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


def _simulate_trade(ob: OrderBlock, candles_after: pd.DataFrame, symbol: str, date: str) -> BacktestTrade:
    """
    Simulate a trade from an OB on subsequent candles.

    Exit strategy (split position):
    - 50% exits at T1, SL moves to breakeven
    - 50% exits at T2 or breakeven

    P&L in R-multiples:
    - FULL_WIN (T1+T2):  0.5 * 1.6R + 0.5 * 2.8R = 2.2R
    - PARTIAL_WIN (T1+BE): 0.5 * 1.6R + 0.5 * 0R = 0.8R
    - LOSS (SL hit): -1.0R
    """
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


def _calc_levels(ob: OrderBlock, price_level: float):
    """Calculate entry/SL/T1/T2 with 0.3% minimum risk."""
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


def backtest_symbol(symbol: str, range_: str = "1mo", mode: str = "intraday") -> dict:
    """
    Two modes:
    - intraday: detect OBs in first 40% of day, test on remaining 60% (matches live system)
    - nextday: detect OBs on day N, trade on day N+1 (more conservative)
    """
    interval = "5m"

    log.info("Backtesting %s over %s (%s, mode=%s)...", symbol, range_, interval, mode)

    df = _fetch_historical(symbol, interval=interval, range_=range_)
    if df is None or len(df) < 20:
        return {"symbol": symbol, "range": range_, "mode": mode, "error": "Insufficient historical data", "trades": [], "stats": {}}

    days = _split_by_day(df)
    min_days = 1 if mode == "intraday" else 2
    if len(days) < min_days:
        return {"symbol": symbol, "range": range_, "mode": mode, "error": f"Need at least {min_days} trading days", "trades": [], "stats": {}}

    sorted_dates = sorted(days.keys())
    all_trades = []

    if mode == "nextday":
        for i in range(len(sorted_dates) - 1):
            signal_df = days[sorted_dates[i]]
            trade_df = days[sorted_dates[i + 1]]
            trade_date = sorted_dates[i + 1]

            opens = signal_df["open"].values.astype(float)
            highs = signal_df["high"].values.astype(float)
            lows = signal_df["low"].values.astype(float)
            closes = signal_df["close"].values.astype(float)
            volumes = signal_df["volume"].values.astype(float)

            blocks = detect_order_blocks(opens, highs, lows, closes, volumes)
            if not blocks:
                continue

            best_ob = blocks[0]
            entry, sl, t1, t2, risk = _calc_levels(best_ob, closes[-1])
            if risk <= 0:
                continue
            best_ob.entry = round(entry, 2)
            best_ob.stop_loss = round(sl, 2)
            best_ob.target_1 = round(t1, 2)
            best_ob.target_2 = round(t2, 2)

            trade = _simulate_trade(best_ob, trade_df, symbol, trade_date)
            all_trades.append(trade)
    else:
        for date in sorted_dates:
            day_df = days[date]
            cutoff = max(10, int(len(day_df) * 0.4))
            if cutoff >= len(day_df) - 5:
                continue

            opens = day_df["open"].values.astype(float)
            highs = day_df["high"].values.astype(float)
            lows = day_df["low"].values.astype(float)
            closes = day_df["close"].values.astype(float)
            volumes = day_df["volume"].values.astype(float)

            blocks = detect_order_blocks(
                opens[:cutoff], highs[:cutoff], lows[:cutoff],
                closes[:cutoff], volumes[:cutoff]
            )
            if not blocks:
                continue

            best_ob = blocks[0]
            entry, sl, t1, t2, risk = _calc_levels(best_ob, closes[cutoff - 1])
            if risk <= 0:
                continue
            best_ob.entry = round(entry, 2)
            best_ob.stop_loss = round(sl, 2)
            best_ob.target_1 = round(t1, 2)
            best_ob.target_2 = round(t2, 2)

            remaining = day_df.iloc[cutoff:].reset_index(drop=True)
            if len(remaining) < 3:
                continue

            trade = _simulate_trade(best_ob, remaining, symbol, date)
            all_trades.append(trade)

    stats = _compute_stats(all_trades)

    return {
        "symbol": symbol,
        "range": range_,
        "mode": mode,
        "interval": interval,
        "days_tested": len(days),
        "trades": [t.as_dict for t in all_trades],
        "stats": stats,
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

    profit_factor = abs(sum(t.pnl_r for t in wins + partials) / sum(t.pnl_r for t in losses)) if losses and sum(t.pnl_r for t in losses) != 0 else 999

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
