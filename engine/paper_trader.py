"""
Paper Trading Engine.
Stores trades in a JSON file, auto-manages SL/T1/T2 exits,
tracks P&L against live prices from the market engine.
"""
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from threading import Lock
from typing import Optional

log = logging.getLogger(__name__)

DATA_DIR = Path(os.environ.get("PAPER_DATA_DIR", os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")))
TRADES_FILE = DATA_DIR / "paper_trades.json"

_lock = Lock()
_trades: dict[str, dict] = {}


def _ensure_dir():
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def _save():
    _ensure_dir()
    with open(TRADES_FILE, "w") as f:
        json.dump(_trades, f, indent=2)


def _load():
    global _trades
    if TRADES_FILE.exists():
        try:
            with open(TRADES_FILE) as f:
                _trades = json.load(f)
            log.info("Loaded %d paper trades", len(_trades))
        except Exception as e:
            log.warning("Failed to load paper trades: %s", e)
            _trades = {}
    else:
        _trades = {}


def init():
    with _lock:
        _load()


def create_trade(
    symbol: str,
    side: str,
    entry: float,
    sl: float,
    t1: float,
    t2: float,
    zone_lo: float,
    zone_hi: float,
    cf: float = 0,
    cff: str = "",
    rr: float = 0,
    risk_pct: float = 0,
    capital: float = 0,
    risk_per_trade: float = 0,
) -> dict:
    tid = uuid.uuid4().hex[:12]
    qty = 0
    risk_amt = 0.0
    if capital > 0 and risk_per_trade > 0:
        per_share_risk = abs(entry - sl)
        if per_share_risk > 0:
            qty = int(risk_per_trade / per_share_risk)
            risk_amt = qty * per_share_risk

    trade = {
        "id": tid,
        "symbol": symbol,
        "side": side.upper(),
        "entry": entry,
        "sl": sl,
        "sl_original": sl,
        "t1": t1,
        "t2": t2,
        "zone": [zone_lo, zone_hi],
        "cf": cf,
        "cff": cff,
        "rr": rr,
        "risk_pct": risk_pct,
        "qty": qty,
        "capital": capital,
        "risk_per_trade": risk_per_trade,
        "risk_amt": risk_amt,
        "status": "OPEN",
        "t1_hit": False,
        "current_price": entry,
        "pnl_r": 0.0,
        "pnl_abs": 0.0,
        "opened_at": time.time(),
        "closed_at": None,
        "close_reason": None,
        "notes": "",
    }

    with _lock:
        _trades[tid] = trade
        _save()

    log.info("Paper trade created: %s %s %s @ %.2f", tid, side, symbol, entry)
    return trade


def close_trade(tid: str, reason: str = "MANUAL", price: float = 0) -> Optional[dict]:
    with _lock:
        trade = _trades.get(tid)
        if not trade or trade["status"] == "CLOSED":
            return None

        if price > 0:
            trade["current_price"] = price

        _finalize_close(trade, reason)
        _save()

    return trade


def _finalize_close(trade: dict, reason: str):
    trade["status"] = "CLOSED"
    trade["close_reason"] = reason
    trade["closed_at"] = time.time()
    _calc_pnl(trade)


def _calc_pnl(trade: dict):
    entry = trade["entry"]
    current = trade["current_price"]
    per_share_risk = abs(entry - trade["sl_original"])
    if per_share_risk == 0:
        per_share_risk = 1

    if trade["side"] == "LONG":
        move = current - entry
    else:
        move = entry - current

    r_move = move / per_share_risk

    if trade["t1_hit"] and trade["status"] == "CLOSED" and trade["close_reason"] != "T2_HIT":
        # T1 partial: 50% exited at T1 (1.5R), remaining 50% at current
        t1_r = abs(trade["t1"] - entry) / per_share_risk
        trade["pnl_r"] = round(0.5 * t1_r + 0.5 * r_move, 2)
    elif trade["t1_hit"] and trade["status"] == "OPEN":
        t1_r = abs(trade["t1"] - entry) / per_share_risk
        trade["pnl_r"] = round(0.5 * t1_r + 0.5 * r_move, 2)
    elif trade["close_reason"] == "T2_HIT":
        # Full win: 50% at T1 + 50% at T2
        t1_r = abs(trade["t1"] - entry) / per_share_risk
        t2_r = abs(trade["t2"] - entry) / per_share_risk
        trade["pnl_r"] = round(0.5 * t1_r + 0.5 * t2_r, 2)
    else:
        trade["pnl_r"] = round(r_move, 2)

    if trade["qty"]:
        trade["pnl_abs"] = round(trade["pnl_r"] * per_share_risk * trade["qty"], 2)
    else:
        trade["pnl_abs"] = 0


def update_prices(price_map: dict[str, float]):
    """Called during engine refresh with {symbol: ltp} for all stocks."""
    with _lock:
        changed = False
        for tid, trade in _trades.items():
            if trade["status"] == "CLOSED":
                continue
            sym = trade["symbol"]
            ltp = price_map.get(sym)
            if ltp is None or ltp <= 0:
                continue

            trade["current_price"] = ltp
            _calc_pnl(trade)

            is_long = trade["side"] == "LONG"

            # Check SL hit
            if is_long and ltp <= trade["sl"]:
                trade["current_price"] = trade["sl"]
                if trade["t1_hit"]:
                    _finalize_close(trade, "SL_BE")
                else:
                    _finalize_close(trade, "SL_HIT")
                changed = True
                log.info("Paper trade %s SL hit at %.2f", tid, trade["sl"])
                continue
            elif not is_long and ltp >= trade["sl"]:
                trade["current_price"] = trade["sl"]
                if trade["t1_hit"]:
                    _finalize_close(trade, "SL_BE")
                else:
                    _finalize_close(trade, "SL_HIT")
                changed = True
                log.info("Paper trade %s SL hit at %.2f", tid, trade["sl"])
                continue

            # Check T2 hit (full exit)
            if is_long and ltp >= trade["t2"]:
                trade["current_price"] = trade["t2"]
                _finalize_close(trade, "T2_HIT")
                changed = True
                log.info("Paper trade %s T2 hit at %.2f", tid, trade["t2"])
                continue
            elif not is_long and ltp <= trade["t2"]:
                trade["current_price"] = trade["t2"]
                _finalize_close(trade, "T2_HIT")
                changed = True
                log.info("Paper trade %s T2 hit at %.2f", tid, trade["t2"])
                continue

            # Check T1 hit (partial exit, move SL to breakeven)
            if not trade["t1_hit"]:
                if is_long and ltp >= trade["t1"]:
                    trade["t1_hit"] = True
                    trade["sl"] = trade["entry"]
                    changed = True
                    log.info("Paper trade %s T1 hit, SL moved to BE %.2f", tid, trade["entry"])
                elif not is_long and ltp <= trade["t1"]:
                    trade["t1_hit"] = True
                    trade["sl"] = trade["entry"]
                    changed = True
                    log.info("Paper trade %s T1 hit, SL moved to BE %.2f", tid, trade["entry"])

        if changed:
            _save()


def get_open_trades() -> list[dict]:
    with _lock:
        return [t for t in _trades.values() if t["status"] != "CLOSED"]


def get_all_trades() -> list[dict]:
    with _lock:
        return list(_trades.values())


def get_trade(tid: str) -> Optional[dict]:
    with _lock:
        return _trades.get(tid)


def get_summary() -> dict:
    with _lock:
        open_trades = [t for t in _trades.values() if t["status"] != "CLOSED"]
        closed_trades = [t for t in _trades.values() if t["status"] == "CLOSED"]

        total_pnl_r = sum(t["pnl_r"] for t in closed_trades)
        total_pnl_abs = sum(t["pnl_abs"] for t in closed_trades)
        open_pnl_r = sum(t["pnl_r"] for t in open_trades)
        open_pnl_abs = sum(t["pnl_abs"] for t in open_trades)

        wins = sum(1 for t in closed_trades if t["pnl_r"] > 0)
        losses = sum(1 for t in closed_trades if t["pnl_r"] < 0)
        wr = wins / len(closed_trades) * 100 if closed_trades else 0

        return {
            "open_count": len(open_trades),
            "closed_count": len(closed_trades),
            "total_trades": len(_trades),
            "open_pnl_r": round(open_pnl_r, 2),
            "open_pnl_abs": round(open_pnl_abs, 2),
            "closed_pnl_r": round(total_pnl_r, 2),
            "closed_pnl_abs": round(total_pnl_abs, 2),
            "wins": wins,
            "losses": losses,
            "win_rate": round(wr, 1),
        }


def modify_sl(tid: str, new_sl: float) -> Optional[dict]:
    with _lock:
        trade = _trades.get(tid)
        if not trade or trade["status"] == "CLOSED":
            return None
        trade["sl"] = new_sl
        _save()
    return trade


def delete_trade(tid: str) -> bool:
    with _lock:
        if tid in _trades:
            del _trades[tid]
            _save()
            return True
        return False


def clear_closed():
    with _lock:
        to_remove = [tid for tid, t in _trades.items() if t["status"] == "CLOSED"]
        for tid in to_remove:
            del _trades[tid]
        _save()
        return len(to_remove)
