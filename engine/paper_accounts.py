"""
Paper Trading Account System.
Per-user wallets with balance tracking, fund management, and trade history.
Data persisted to JSON file per user.
"""
import json
import logging
import os
import time
import uuid
from pathlib import Path
from threading import Lock
from typing import Optional

log = logging.getLogger(__name__)

DATA_DIR = Path(os.environ.get("PAPER_DATA_DIR", os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")))
ACCOUNTS_DIR = DATA_DIR / "accounts"

_lock = Lock()
_accounts: dict[str, dict] = {}


def _ensure_dir():
    ACCOUNTS_DIR.mkdir(parents=True, exist_ok=True)


def _account_file(username: str) -> Path:
    safe = username.lower().replace("/", "").replace("..", "").replace("\\", "")
    return ACCOUNTS_DIR / f"{safe}.json"


def _save_account(username: str):
    _ensure_dir()
    acc = _accounts.get(username)
    if not acc:
        return
    with open(_account_file(username), "w") as f:
        json.dump(acc, f, indent=2)


def _load_account(username: str) -> Optional[dict]:
    path = _account_file(username)
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        log.warning("Failed to load account %s: %s", username, e)
        return None


def init():
    _ensure_dir()
    with _lock:
        for f in ACCOUNTS_DIR.glob("*.json"):
            try:
                with open(f) as fh:
                    acc = json.load(fh)
                uname = acc.get("username")
                if uname:
                    _accounts[uname] = acc
            except Exception as e:
                log.warning("Failed to load account file %s: %s", f.name, e)
        log.info("Loaded %d paper trading accounts", len(_accounts))


def login_or_create(username: str) -> dict:
    username = username.strip().lower()
    if not username or len(username) < 2 or len(username) > 30:
        return {"error": "Username must be 2-30 characters"}
    if not username.replace("_", "").replace("-", "").isalnum():
        return {"error": "Username can only contain letters, numbers, hyphens, underscores"}

    with _lock:
        if username in _accounts:
            acc = _accounts[username]
            _recalc_stats(acc)
            return _public_profile(acc)

        acc = {
            "username": username,
            "created_at": time.time(),
            "balance": 0.0,
            "total_deposited": 0.0,
            "total_withdrawn": 0.0,
            "fund_history": [],
            "trades": {},
            "risk_per_trade_pct": 1.0,
        }
        _accounts[username] = acc
        _save_account(username)
        log.info("New paper account created: %s", username)
        return _public_profile(acc)


def get_profile(username: str) -> Optional[dict]:
    username = username.strip().lower()
    with _lock:
        acc = _accounts.get(username)
        if not acc:
            return None
        _recalc_stats(acc)
        return _public_profile(acc)


def add_funds(username: str, amount: float) -> Optional[dict]:
    username = username.strip().lower()
    if amount <= 0 or amount > 100_000_000:
        return {"error": "Amount must be between 1 and 10,00,00,000"}
    with _lock:
        acc = _accounts.get(username)
        if not acc:
            return None
        acc["balance"] = round(acc["balance"] + amount, 2)
        acc["total_deposited"] = round(acc["total_deposited"] + amount, 2)
        acc["fund_history"].append({
            "type": "DEPOSIT",
            "amount": amount,
            "balance_after": acc["balance"],
            "timestamp": time.time(),
        })
        _save_account(username)
        return _public_profile(acc)


def withdraw_funds(username: str, amount: float) -> Optional[dict]:
    username = username.strip().lower()
    if amount <= 0:
        return {"error": "Amount must be positive"}
    with _lock:
        acc = _accounts.get(username)
        if not acc:
            return None
        if amount > acc["balance"]:
            return {"error": f"Insufficient balance. Available: {acc['balance']:.2f}"}
        acc["balance"] = round(acc["balance"] - amount, 2)
        acc["total_withdrawn"] = round(acc["total_withdrawn"] + amount, 2)
        acc["fund_history"].append({
            "type": "WITHDRAW",
            "amount": amount,
            "balance_after": acc["balance"],
            "timestamp": time.time(),
        })
        _save_account(username)
        return _public_profile(acc)


def set_risk_pct(username: str, pct: float) -> Optional[dict]:
    username = username.strip().lower()
    if pct <= 0 or pct > 10:
        return {"error": "Risk % must be between 0.1 and 10"}
    with _lock:
        acc = _accounts.get(username)
        if not acc:
            return None
        acc["risk_per_trade_pct"] = round(pct, 2)
        _save_account(username)
        return _public_profile(acc)


def create_trade(
    username: str,
    symbol: str,
    side: str,
    entry: float,
    sl: float,
    t1: float,
    t2: float,
    zone_lo: float = 0,
    zone_hi: float = 0,
    cf: float = 0,
    cff: str = "",
    market: str = "nse",
) -> dict:
    username = username.strip().lower()
    with _lock:
        acc = _accounts.get(username)
        if not acc:
            return {"error": "Account not found"}
        if acc["balance"] <= 0:
            return {"error": "No funds. Add funds to start trading."}

        per_share_risk = abs(entry - sl)
        if per_share_risk <= 0:
            return {"error": "Entry and SL cannot be the same"}

        risk_amt = acc["balance"] * acc["risk_per_trade_pct"] / 100
        qty = int(risk_amt / per_share_risk)
        if qty <= 0:
            return {"error": f"Position too small. Risk amount ({risk_amt:.2f}) < per-share risk ({per_share_risk:.4f})"}

        actual_risk = round(qty * per_share_risk, 2)
        rr = abs(t1 - entry) / per_share_risk if per_share_risk > 0 else 0
        risk_pct = per_share_risk / entry * 100 if entry > 0 else 0
        position_value = round(qty * entry, 2)

        tid = uuid.uuid4().hex[:12]
        trade = {
            "id": tid,
            "username": username,
            "symbol": symbol,
            "market": market,
            "side": side.upper(),
            "entry": entry,
            "sl": sl,
            "sl_original": sl,
            "t1": t1,
            "t2": t2,
            "zone": [zone_lo, zone_hi],
            "cf": cf,
            "cff": cff,
            "rr": round(rr, 2),
            "risk_pct": round(risk_pct, 2),
            "qty": qty,
            "position_value": position_value,
            "risk_amt": actual_risk,
            "status": "OPEN",
            "t1_hit": False,
            "current_price": entry,
            "pnl_r": 0.0,
            "pnl_abs": 0.0,
            "opened_at": time.time(),
            "closed_at": None,
            "close_reason": None,
        }

        # Deduct margin (risk amount) from balance
        acc["balance"] = round(acc["balance"] - actual_risk, 2)
        acc["trades"][tid] = trade
        _save_account(username)

        log.info("Paper trade %s: %s %s %s @ %.4f qty=%d risk=%.2f", username, tid, side, symbol, entry, qty, actual_risk)
        return trade


def close_trade(username: str, tid: str, reason: str = "MANUAL", price: float = 0) -> Optional[dict]:
    username = username.strip().lower()
    with _lock:
        acc = _accounts.get(username)
        if not acc:
            return None
        trade = acc["trades"].get(tid)
        if not trade or trade["status"] == "CLOSED":
            return None

        if price > 0:
            trade["current_price"] = price

        _finalize_close(trade)
        trade["close_reason"] = reason
        trade["closed_at"] = time.time()

        # Return risk + P&L to balance
        acc["balance"] = round(acc["balance"] + trade["risk_amt"] + trade["pnl_abs"], 2)
        _save_account(username)

        log.info("Paper trade closed %s/%s reason=%s pnl=%.2f", username, tid, reason, trade["pnl_abs"])
        return trade


def modify_sl(username: str, tid: str, new_sl: float) -> Optional[dict]:
    username = username.strip().lower()
    with _lock:
        acc = _accounts.get(username)
        if not acc:
            return None
        trade = acc["trades"].get(tid)
        if not trade or trade["status"] == "CLOSED":
            return None
        trade["sl"] = new_sl
        _save_account(username)
    return trade


def delete_trade(username: str, tid: str) -> bool:
    username = username.strip().lower()
    with _lock:
        acc = _accounts.get(username)
        if not acc:
            return False
        trade = acc["trades"].get(tid)
        if not trade:
            return False
        # If open, return the locked risk amount
        if trade["status"] != "CLOSED":
            acc["balance"] = round(acc["balance"] + trade["risk_amt"], 2)
        del acc["trades"][tid]
        _save_account(username)
        return True


def get_trades(username: str, status: str = "all") -> list[dict]:
    username = username.strip().lower()
    with _lock:
        acc = _accounts.get(username)
        if not acc:
            return []
        trades = list(acc["trades"].values())
        if status == "open":
            return [t for t in trades if t["status"] != "CLOSED"]
        if status == "closed":
            return [t for t in trades if t["status"] == "CLOSED"]
        return trades


def get_fund_history(username: str) -> list[dict]:
    username = username.strip().lower()
    with _lock:
        acc = _accounts.get(username)
        if not acc:
            return []
        return list(acc.get("fund_history", []))


def update_prices(price_map: dict[str, float]):
    with _lock:
        for username, acc in _accounts.items():
            changed = False
            for tid, trade in acc["trades"].items():
                if trade["status"] == "CLOSED":
                    continue
                ltp = price_map.get(trade["symbol"])
                if ltp is None or ltp <= 0:
                    continue

                trade["current_price"] = ltp
                _calc_pnl(trade)
                is_long = trade["side"] == "LONG"

                # SL hit
                if (is_long and ltp <= trade["sl"]) or (not is_long and ltp >= trade["sl"]):
                    trade["current_price"] = trade["sl"]
                    reason = "SL_BE" if trade["t1_hit"] else "SL_HIT"
                    _finalize_close(trade)
                    trade["close_reason"] = reason
                    trade["closed_at"] = time.time()
                    acc["balance"] = round(acc["balance"] + trade["risk_amt"] + trade["pnl_abs"], 2)
                    changed = True
                    log.info("Paper %s/%s %s at %.4f", username, tid, reason, trade["sl"])
                    continue

                # T2 hit
                if (is_long and ltp >= trade["t2"]) or (not is_long and ltp <= trade["t2"]):
                    trade["current_price"] = trade["t2"]
                    _finalize_close(trade)
                    trade["close_reason"] = "T2_HIT"
                    trade["closed_at"] = time.time()
                    acc["balance"] = round(acc["balance"] + trade["risk_amt"] + trade["pnl_abs"], 2)
                    changed = True
                    log.info("Paper %s/%s T2_HIT at %.4f", username, tid, trade["t2"])
                    continue

                # T1 hit
                if not trade["t1_hit"]:
                    if (is_long and ltp >= trade["t1"]) or (not is_long and ltp <= trade["t1"]):
                        trade["t1_hit"] = True
                        trade["sl"] = trade["entry"]
                        changed = True

            if changed:
                _save_account(username)


def _finalize_close(trade: dict):
    trade["status"] = "CLOSED"
    _calc_pnl(trade)


def _calc_pnl(trade: dict):
    entry = trade["entry"]
    current = trade["current_price"]
    per_share_risk = abs(entry - trade["sl_original"])
    if per_share_risk == 0:
        per_share_risk = 0.01

    move = (current - entry) if trade["side"] == "LONG" else (entry - current)
    r_move = move / per_share_risk

    if trade.get("close_reason") == "T2_HIT":
        t1_r = abs(trade["t1"] - entry) / per_share_risk
        t2_r = abs(trade["t2"] - entry) / per_share_risk
        trade["pnl_r"] = round(0.5 * t1_r + 0.5 * t2_r, 2)
    elif trade["t1_hit"]:
        t1_r = abs(trade["t1"] - entry) / per_share_risk
        trade["pnl_r"] = round(0.5 * t1_r + 0.5 * r_move, 2)
    else:
        trade["pnl_r"] = round(r_move, 2)

    if trade["qty"]:
        trade["pnl_abs"] = round(trade["pnl_r"] * per_share_risk * trade["qty"], 2)
    else:
        trade["pnl_abs"] = 0


def _recalc_stats(acc: dict):
    """Recalculate open trade P&L (doesn't need lock - called within lock)."""
    for trade in acc["trades"].values():
        if trade["status"] != "CLOSED":
            _calc_pnl(trade)


def _public_profile(acc: dict) -> dict:
    trades = list(acc["trades"].values())
    open_trades = [t for t in trades if t["status"] != "CLOSED"]
    closed_trades = [t for t in trades if t["status"] == "CLOSED"]

    open_pnl = sum(t["pnl_abs"] for t in open_trades)
    closed_pnl = sum(t["pnl_abs"] for t in closed_trades)
    open_risk_locked = sum(t["risk_amt"] for t in open_trades)

    wins = sum(1 for t in closed_trades if t["pnl_abs"] > 0)
    losses = sum(1 for t in closed_trades if t["pnl_abs"] < 0)
    be = sum(1 for t in closed_trades if t["pnl_abs"] == 0)
    wr = wins / len(closed_trades) * 100 if closed_trades else 0

    best_trade = max(closed_trades, key=lambda t: t["pnl_abs"], default=None)
    worst_trade = min(closed_trades, key=lambda t: t["pnl_abs"], default=None)

    total_r = sum(t["pnl_r"] for t in closed_trades)
    avg_r = total_r / len(closed_trades) if closed_trades else 0

    return {
        "username": acc["username"],
        "created_at": acc["created_at"],
        "balance": round(acc["balance"], 2),
        "total_deposited": round(acc["total_deposited"], 2),
        "total_withdrawn": round(acc["total_withdrawn"], 2),
        "risk_per_trade_pct": acc["risk_per_trade_pct"],
        "equity": round(acc["balance"] + open_pnl + open_risk_locked, 2),
        "open_pnl": round(open_pnl, 2),
        "closed_pnl": round(closed_pnl, 2),
        "open_risk_locked": round(open_risk_locked, 2),
        "open_count": len(open_trades),
        "closed_count": len(closed_trades),
        "total_trades": len(trades),
        "wins": wins,
        "losses": losses,
        "breakeven": be,
        "win_rate": round(wr, 1),
        "total_r": round(total_r, 2),
        "avg_r": round(avg_r, 2),
        "best_trade": {"symbol": best_trade["symbol"], "pnl": best_trade["pnl_abs"], "r": best_trade["pnl_r"]} if best_trade else None,
        "worst_trade": {"symbol": worst_trade["symbol"], "pnl": worst_trade["pnl_abs"], "r": worst_trade["pnl_r"]} if worst_trade else None,
        "net_pnl": round(closed_pnl + open_pnl, 2),
    }
