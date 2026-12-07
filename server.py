"""
OrderBlock Clone - API Server
FastAPI + SSE for real-time market data delivery.

Endpoints mirror the original:
  GET  /api/snapshot          - full market snapshot
  GET  /api/chart/{symbol}    - single stock chart data
  GET  /api/market/status     - market open/close status
  GET  /api/stream            - SSE stream for live updates
  GET  /                      - serves the frontend
"""
import asyncio
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone, timedelta

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

from engine.snapshot import MarketEngine
from engine.backtester import backtest_symbol, compare_strategies
from engine.strategies import list_strategies, STRATEGIES
from engine import vl_fetcher, paper_trader, fyers_fetcher
from engine import paper_accounts
from engine.global_markets import GlobalEngine
from engine.vl_auth import ensure_token, refresh_token

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
log = logging.getLogger("server")

IST = timezone(timedelta(hours=5, minutes=30))

engine = MarketEngine()
# SSE subscribers
_subscribers: set[asyncio.Queue] = set()
_refresh_task: asyncio.Task | None = None
_vl_refresh_task: asyncio.Task | None = None


async def _refresh_loop():
    """Background loop: refresh engine during market hours, push to SSE.

    During market hours: refresh every 10s (near-real-time).
    Outside market hours: refresh every 300s (5 min).
    """
    now = datetime.now(IST)
    delay = 15 if engine._is_market_open(now) else 300
    await asyncio.sleep(delay)

    while True:
        try:
            now = datetime.now(IST)
            if engine._is_market_open(now) or engine.snapshot is None or not engine.snapshot.get("stocks"):
                log.info("Refreshing data...")
                snapshot = await asyncio.to_thread(engine.refresh)
                if snapshot.get("stocks"):
                    price_map = {s["s"]: s["l"] for s in snapshot["stocks"] if s.get("l")}
                    if price_map:
                        paper_trader.update_prices(price_map)
                        paper_accounts.update_prices(price_map)
                    await _broadcast({"event": "market", "data": snapshot["meta"]})
                    await _broadcast({"event": "ob", "data": {"ts": time.time()}})
                    await _broadcast({"event": "tick", "data": price_map})

            # Also refresh global markets and feed prices to paper trader
            for mkt_id, eng in _global_engines.items():
                try:
                    snap = await asyncio.to_thread(eng.get_snapshot)
                    if snap and snap.get("stocks"):
                        gpm = {s["s"]: s["l"] for s in snap["stocks"] if s.get("l")}
                        if gpm:
                            paper_trader.update_prices(gpm)
                            paper_accounts.update_prices(gpm)
                except Exception as ge:
                    log.debug("Global %s refresh error: %s", mkt_id, ge)
        except Exception as e:
            log.error("Refresh error: %s", e, exc_info=True)

        now = datetime.now(IST)
        stock_count = len(engine.snapshot.get("stocks", [])) if engine.snapshot else 0
        incomplete = stock_count < len(engine.stock_info) - 5
        if engine._is_market_open(now):
            delay = 10
        elif incomplete:
            delay = 15
        else:
            delay = 300
        await asyncio.sleep(delay)


async def _broadcast(msg: dict):
    global _subscribers
    dead = set()
    for q in _subscribers:
        try:
            q.put_nowait(msg)
        except asyncio.QueueFull:
            dead.add(q)
    if dead:
        _subscribers -= dead


async def _vl_token_refresh_loop():
    """Refresh VL JWT token every 6 days to prevent expiry (tokens last 7 days)."""
    while True:
        await asyncio.sleep(6 * 24 * 3600)  # 6 days
        try:
            token = await asyncio.to_thread(refresh_token)
            if token:
                log.info("VL token auto-refreshed successfully")
            else:
                log.warning("VL token auto-refresh failed - will retry next cycle")
        except Exception as e:
            log.error("VL token refresh error: %s", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _refresh_task, _vl_refresh_task
    log.info("Starting OrderBlock Clone engine...")
    # Try to get a VL token (from env or by logging in)
    await asyncio.to_thread(ensure_token)
    if fyers_fetcher.get_app_id() and not fyers_fetcher.is_authenticated():
        log.info("Attempting Fyers auto-login...")
        result = await asyncio.to_thread(fyers_fetcher.auto_login)
        if result.get("ok"):
            log.info("Fyers auto-login successful")
        else:
            log.warning("Fyers auto-login failed: %s", result.get("error", ""))
    paper_trader.init()
    paper_accounts.init()
    await asyncio.to_thread(engine.initialize)
    # do an initial refresh
    await asyncio.to_thread(engine.refresh)
    _refresh_task = asyncio.create_task(_refresh_loop())
    if vl_fetcher.is_available():
        _vl_refresh_task = asyncio.create_task(_vl_token_refresh_loop())
        log.info("VL token refresh scheduled (every 6 days)")
    log.info("Engine ready. Serving at http://localhost:8000")
    yield
    if _refresh_task:
        _refresh_task.cancel()
    if _vl_refresh_task:
        _vl_refresh_task.cancel()


app = FastAPI(title="OrderBlock Clone", lifespan=lifespan)


@app.get("/api/snapshot")
async def get_snapshot():
    if engine.snapshot is None or not engine.snapshot.get("stocks"):
        return JSONResponse({"error": "Loading data...", "summary": {"total": 0, "nBull": 0, "nBear": 0}}, status_code=200)
    return engine.snapshot


@app.post("/api/refresh")
async def force_refresh():
    snapshot = await asyncio.to_thread(engine.refresh)
    ob_count = sum(1 for s in snapshot.get("stocks", []) if s.get("x"))
    return {"ok": True, "stocks": len(snapshot.get("stocks", [])), "with_ob": ob_count}


@app.get("/api/chart/{symbol}")
async def get_chart(symbol: str, strategy: str = "v2"):
    if strategy not in STRATEGIES:
        strategy = "v2"
    chart = await asyncio.to_thread(engine.get_stock_chart, symbol.upper(), strategy)
    if chart is None:
        return JSONResponse({"error": "No data"}, status_code=404)
    return chart


@app.get("/api/ob-levels")
async def get_ob_levels(strategy: str = "v2"):
    if strategy not in STRATEGIES:
        strategy = "v2"
    levels = await asyncio.to_thread(engine.get_ob_levels, strategy)
    return {"strategy": strategy, "levels": levels}


@app.get("/api/strategies")
async def get_strategies():
    return {"strategies": list_strategies()}


@app.get("/api/backtest/universe")
async def run_universe_backtest(range: str = "1mo", mode: str = "intraday",
                                strategies: str = "v2,v4a,v4c"):
    from engine.config import ALL_SYMBOLS
    import time as _time
    allowed_ranges = {"5d", "1mo", "3mo"}
    if range not in allowed_ranges:
        return JSONResponse({"error": f"Range must be one of: {', '.join(allowed_ranges)}"}, status_code=400)
    strat_list = [s.strip() for s in strategies.split(",") if s.strip() in STRATEGIES]
    if not strat_list:
        strat_list = ["v2", "v4a", "v4c"]

    def _run():
        agg = {s: {"completed": 0, "wins": 0, "losses": 0, "pnl": 0.0,
                    "stocks_profitable": 0, "stocks_tested": 0, "no_entry": 0,
                    "total_trades": 0} for s in strat_list}
        for sym in ALL_SYMBOLS:
            r = compare_strategies(sym, strat_list, range, mode)
            if 'error' in r and r['error']:
                _time.sleep(1)
                r = compare_strategies(sym, strat_list, range, mode)
                if 'error' in r and r['error']:
                    continue
            for strat in strat_list:
                if strat not in r.get('results', {}):
                    continue
                stats = r['results'][strat].get('stats', {})
                c = stats.get('completed', 0)
                pnl = stats.get('total_pnl_r', 0)
                agg[strat]["total_trades"] += stats.get('total_trades', 0)
                agg[strat]["completed"] += c
                agg[strat]["wins"] += stats.get('full_wins', 0) + stats.get('partial_wins', 0)
                agg[strat]["losses"] += stats.get('losses', 0)
                agg[strat]["pnl"] += pnl
                agg[strat]["no_entry"] += stats.get('no_entry', 0)
                agg[strat]["stocks_tested"] += 1
                if pnl > 0:
                    agg[strat]["stocks_profitable"] += 1
            _time.sleep(0.3)
        results = {}
        for s in strat_list:
            a = agg[s]
            wr = a["wins"] / a["completed"] * 100 if a["completed"] else 0
            avg = a["pnl"] / a["completed"] if a["completed"] else 0
            prof_pct = a["stocks_profitable"] / a["stocks_tested"] * 100 if a["stocks_tested"] else 0
            ne_pct = a["no_entry"] / a["total_trades"] * 100 if a["total_trades"] else 0
            results[s] = {
                "label": STRATEGIES[s].get("label", s),
                "total_trades": a["total_trades"], "completed": a["completed"],
                "wins": a["wins"], "losses": a["losses"],
                "win_rate": round(wr, 1), "total_pnl_r": round(a["pnl"], 1),
                "avg_pnl_r": round(avg, 3), "stocks_profitable": a["stocks_profitable"],
                "stocks_tested": a["stocks_tested"], "profitable_pct": round(prof_pct, 1),
                "no_entry_pct": round(ne_pct, 1),
            }
        return {"range": range, "mode": mode, "total_symbols": len(ALL_SYMBOLS), "results": results}

    result = await asyncio.to_thread(_run)
    return result


@app.get("/api/compare/{symbol}")
async def run_compare(symbol: str, range: str = "1mo", mode: str = "intraday",
                      strategies: str = ""):
    allowed_ranges = {"5d", "1mo", "3mo"}
    if range not in allowed_ranges:
        return JSONResponse({"error": f"Range must be one of: {', '.join(allowed_ranges)}"}, status_code=400)
    strat_list = None
    if strategies:
        strat_list = [s.strip() for s in strategies.split(",") if s.strip() in STRATEGIES]
        if not strat_list:
            strat_list = None
    result = await asyncio.to_thread(compare_strategies, symbol.upper(), strat_list, range, mode)
    return result


@app.get("/api/backtest/{symbol}")
async def run_backtest(symbol: str, range: str = "1mo", mode: str = "intraday",
                       strategy: str = "v2"):
    allowed_ranges = {"5d", "1mo", "3mo"}
    allowed_modes = {"intraday", "nextday"}
    if range not in allowed_ranges:
        return JSONResponse({"error": f"Range must be one of: {', '.join(allowed_ranges)}"}, status_code=400)
    if mode not in allowed_modes:
        mode = "intraday"
    if strategy not in STRATEGIES:
        strategy = "v2"
    result = await asyncio.to_thread(backtest_symbol, symbol.upper(), range, mode, strategy)
    return result


@app.get("/api/market/sector-rotation")
async def sector_rotation():
    data = await asyncio.to_thread(vl_fetcher.fetch_sector_rotation)
    return {"sectors": data}


@app.get("/api/market/breadth")
async def market_breadth():
    data = await asyncio.to_thread(vl_fetcher.fetch_market_breadth)
    return data


@app.get("/api/market/top-movers")
async def top_movers():
    data = await asyncio.to_thread(vl_fetcher.fetch_top_movers)
    return data


# ---- Paper Trading ----

@app.get("/api/paper/trades")
async def paper_trades(status: str = "all"):
    if status == "open":
        return {"trades": paper_trader.get_open_trades()}
    return {"trades": paper_trader.get_all_trades()}


@app.get("/api/paper/summary")
async def paper_summary():
    return paper_trader.get_summary()


@app.post("/api/paper/trade")
async def paper_create(request: Request):
    body = await request.json()
    required = ["symbol", "side", "entry", "sl", "t1", "t2"]
    for k in required:
        if k not in body:
            return JSONResponse({"error": f"Missing field: {k}"}, status_code=400)
    trade = paper_trader.create_trade(
        symbol=body["symbol"],
        side=body["side"],
        entry=float(body["entry"]),
        sl=float(body["sl"]),
        t1=float(body["t1"]),
        t2=float(body["t2"]),
        zone_lo=float(body.get("zone_lo", 0)),
        zone_hi=float(body.get("zone_hi", 0)),
        cf=float(body.get("cf", 0)),
        cff=body.get("cff", ""),
        rr=float(body.get("rr", 0)),
        risk_pct=float(body.get("risk_pct", 0)),
        capital=float(body.get("capital", 0)),
        risk_per_trade=float(body.get("risk_per_trade", 0)),
    )
    return trade


@app.post("/api/paper/close/{tid}")
async def paper_close(tid: str, request: Request):
    body = await request.json() if request.headers.get("content-type") == "application/json" else {}
    price = float(body.get("price", 0))
    reason = body.get("reason", "MANUAL")
    trade = paper_trader.close_trade(tid, reason, price)
    if not trade:
        return JSONResponse({"error": "Trade not found or already closed"}, status_code=404)
    return trade


@app.delete("/api/paper/trade/{tid}")
async def paper_delete(tid: str):
    if paper_trader.delete_trade(tid):
        return {"ok": True}
    return JSONResponse({"error": "Trade not found"}, status_code=404)


@app.post("/api/paper/clear")
async def paper_clear():
    n = paper_trader.clear_closed()
    return {"cleared": n}


# ---- Paper Trading Accounts ----

@app.post("/api/account/login")
async def account_login(request: Request):
    body = await request.json()
    username = body.get("username", "").strip()
    if not username:
        return JSONResponse({"error": "Username required"}, status_code=400)
    result = paper_accounts.login_or_create(username)
    if "error" in result:
        return JSONResponse(result, status_code=400)
    return result


@app.get("/api/account/{username}/profile")
async def account_profile(username: str):
    profile = paper_accounts.get_profile(username)
    if not profile:
        return JSONResponse({"error": "Account not found"}, status_code=404)
    return profile


@app.post("/api/account/{username}/deposit")
async def account_deposit(username: str, request: Request):
    body = await request.json()
    amount = float(body.get("amount", 0))
    result = paper_accounts.add_funds(username, amount)
    if not result:
        return JSONResponse({"error": "Account not found"}, status_code=404)
    if "error" in result:
        return JSONResponse(result, status_code=400)
    return result


@app.post("/api/account/{username}/withdraw")
async def account_withdraw(username: str, request: Request):
    body = await request.json()
    amount = float(body.get("amount", 0))
    result = paper_accounts.withdraw_funds(username, amount)
    if not result:
        return JSONResponse({"error": "Account not found"}, status_code=404)
    if "error" in result:
        return JSONResponse(result, status_code=400)
    return result


@app.post("/api/account/{username}/risk")
async def account_set_risk(username: str, request: Request):
    body = await request.json()
    pct = float(body.get("risk_pct", 1.0))
    result = paper_accounts.set_risk_pct(username, pct)
    if not result:
        return JSONResponse({"error": "Account not found"}, status_code=404)
    if "error" in result:
        return JSONResponse(result, status_code=400)
    return result


@app.post("/api/account/{username}/trade")
async def account_create_trade(username: str, request: Request):
    body = await request.json()
    required = ["symbol", "side", "entry", "sl", "t1", "t2"]
    for k in required:
        if k not in body:
            return JSONResponse({"error": f"Missing: {k}"}, status_code=400)
    result = paper_accounts.create_trade(
        username=username,
        symbol=body["symbol"],
        side=body["side"],
        entry=float(body["entry"]),
        sl=float(body["sl"]),
        t1=float(body["t1"]),
        t2=float(body["t2"]),
        zone_lo=float(body.get("zone_lo", 0)),
        zone_hi=float(body.get("zone_hi", 0)),
        cf=float(body.get("cf", 0)),
        cff=body.get("cff", ""),
        market=body.get("market", "nse"),
    )
    if "error" in result:
        return JSONResponse(result, status_code=400)
    return result


@app.post("/api/account/{username}/close/{tid}")
async def account_close_trade(username: str, tid: str, request: Request):
    body = await request.json() if request.headers.get("content-type") == "application/json" else {}
    reason = body.get("reason", "MANUAL")
    price = float(body.get("price", 0))
    trade = paper_accounts.close_trade(username, tid, reason, price)
    if not trade:
        return JSONResponse({"error": "Trade not found"}, status_code=404)
    return trade


@app.post("/api/account/{username}/modify-sl/{tid}")
async def account_modify_sl(username: str, tid: str, request: Request):
    body = await request.json()
    new_sl = float(body.get("sl", 0))
    if new_sl <= 0:
        return JSONResponse({"error": "Invalid SL"}, status_code=400)
    trade = paper_accounts.modify_sl(username, tid, new_sl)
    if not trade:
        return JSONResponse({"error": "Trade not found"}, status_code=404)
    return trade


@app.delete("/api/account/{username}/trade/{tid}")
async def account_delete_trade(username: str, tid: str):
    if paper_accounts.delete_trade(username, tid):
        return {"ok": True}
    return JSONResponse({"error": "Trade not found"}, status_code=404)


@app.get("/api/account/{username}/trades")
async def account_trades(username: str, status: str = "all"):
    trades = paper_accounts.get_trades(username, status)
    return {"trades": trades}


@app.get("/api/account/{username}/fund-history")
async def account_fund_history(username: str):
    history = paper_accounts.get_fund_history(username)
    return {"history": history}


@app.post("/api/paper/modify-sl/{tid}")
async def paper_modify_sl(tid: str, request: Request):
    body = await request.json()
    new_sl = float(body.get("sl", 0))
    if new_sl <= 0:
        return JSONResponse({"error": "Invalid SL value"}, status_code=400)
    trade = paper_trader.modify_sl(tid, new_sl)
    if not trade:
        return JSONResponse({"error": "Trade not found or closed"}, status_code=404)
    return trade


@app.get("/api/fyers/status")
async def fyers_status():
    return {
        "configured": bool(fyers_fetcher.get_app_id()),
        "authenticated": fyers_fetcher.is_authenticated(),
    }


@app.get("/api/market/status")
async def market_status():
    now = datetime.now(IST)
    is_open = engine._is_market_open(now)
    opens_at = None
    if not is_open:
        # next trading day open
        next_day = now.replace(hour=9, minute=15, second=0, microsecond=0)
        if now.time() > datetime.strptime("15:30", "%H:%M").time():
            next_day += timedelta(days=1)
        while next_day.weekday() >= 5:
            next_day += timedelta(days=1)
        opens_at = next_day.timestamp()

    return {
        "state": "open" if is_open else "closed",
        "clock": now.strftime("%H:%M:%S"),
        "opens_at": opens_at,
        "feed": engine.data_source,
    }


@app.get("/api/stream")
async def sse_stream(request: Request):
    q: asyncio.Queue = asyncio.Queue(maxsize=50)
    _subscribers.add(q)

    async def event_gen():
        try:
            # send current state immediately
            if engine.snapshot:
                yield {"event": "market", "data": json.dumps(engine.snapshot["meta"])}

            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=30)
                    yield {"event": msg["event"], "data": json.dumps(msg["data"])}
                except asyncio.TimeoutError:
                    yield {"event": "ping", "data": "{}"}
        finally:
            _subscribers.discard(q)

    return EventSourceResponse(event_gen())


# serve frontend
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "frontend")
if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


# ---------------------------------------------------------------------------
# Global Markets (US + Forex) - completely separate from NSE engine
# ---------------------------------------------------------------------------
_global_engines = {"us": GlobalEngine("us"), "forex": GlobalEngine("forex")}


@app.get("/api/global/{market}/snapshot")
async def global_snapshot(market: str):
    eng = _global_engines.get(market)
    if not eng:
        return JSONResponse({"error": f"Unknown market: {market}"}, 400)
    snap = await asyncio.to_thread(eng.get_snapshot)
    return snap


@app.get("/api/global/{market}/chart/{symbol}")
async def global_chart(market: str, symbol: str, strategy: str = "v2"):
    eng = _global_engines.get(market)
    if not eng:
        return JSONResponse({"error": f"Unknown market: {market}"}, 400)
    chart = await asyncio.to_thread(eng.get_chart, symbol.upper(), strategy)
    if chart is None:
        return JSONResponse({"error": "No data"}, 404)
    return chart


@app.get("/api/global/{market}/backtest/universe")
async def global_universe_backtest(market: str, range: str = "1mo", mode: str = "intraday",
                                   strategies: str = "v2,v4a,v4c"):
    eng = _global_engines.get(market)
    if not eng:
        return JSONResponse({"error": f"Unknown market: {market}"}, 400)
    allowed_ranges = {"5d", "1mo", "3mo"}
    if range not in allowed_ranges:
        return JSONResponse({"error": f"Range must be one of: {', '.join(allowed_ranges)}"}, status_code=400)
    strat_list = [s.strip() for s in strategies.split(",") if s.strip() in STRATEGIES]
    if not strat_list:
        strat_list = ["v2", "v4a", "v4c"]
    symbols = eng.symbols

    def _run():
        import time as _time
        agg = {s: {"completed": 0, "wins": 0, "losses": 0, "pnl": 0.0,
                    "stocks_profitable": 0, "stocks_tested": 0, "no_entry": 0,
                    "total_trades": 0} for s in strat_list}
        for sym in symbols:
            r = compare_strategies(sym, strat_list, range, mode, market)
            if 'error' in r and r['error']:
                _time.sleep(1)
                r = compare_strategies(sym, strat_list, range, mode, market)
                if 'error' in r and r['error']:
                    continue
            for strat in strat_list:
                if strat not in r.get('results', {}):
                    continue
                stats = r['results'][strat].get('stats', {})
                c = stats.get('completed', 0)
                pnl = stats.get('total_pnl_r', 0)
                agg[strat]["total_trades"] += stats.get('total_trades', 0)
                agg[strat]["completed"] += c
                agg[strat]["wins"] += stats.get('full_wins', 0) + stats.get('partial_wins', 0)
                agg[strat]["losses"] += stats.get('losses', 0)
                agg[strat]["pnl"] += pnl
                agg[strat]["no_entry"] += stats.get('no_entry', 0)
                agg[strat]["stocks_tested"] += 1
                if pnl > 0:
                    agg[strat]["stocks_profitable"] += 1
            _time.sleep(0.3)
        results = {}
        for s in strat_list:
            a = agg[s]
            wr = a["wins"] / a["completed"] * 100 if a["completed"] else 0
            avg = a["pnl"] / a["completed"] if a["completed"] else 0
            prof_pct = a["stocks_profitable"] / a["stocks_tested"] * 100 if a["stocks_tested"] else 0
            ne_pct = a["no_entry"] / a["total_trades"] * 100 if a["total_trades"] else 0
            results[s] = {
                "label": STRATEGIES[s].get("label", s),
                "total_trades": a["total_trades"], "completed": a["completed"],
                "wins": a["wins"], "losses": a["losses"],
                "win_rate": round(wr, 1), "total_pnl_r": round(a["pnl"], 1),
                "avg_pnl_r": round(avg, 3), "stocks_profitable": a["stocks_profitable"],
                "stocks_tested": a["stocks_tested"], "profitable_pct": round(prof_pct, 1),
                "no_entry_pct": round(ne_pct, 1),
            }
        return {"range": range, "mode": mode, "market": market,
                "total_symbols": len(symbols), "results": results}

    result = await asyncio.to_thread(_run)
    return result


@app.get("/api/global/{market}/backtest/{symbol}")
async def global_backtest(market: str, symbol: str, range: str = "1mo",
                          mode: str = "intraday", strategy: str = "v2"):
    result = await asyncio.to_thread(backtest_symbol, symbol.upper(), range, mode, strategy, market)
    return result


@app.get("/api/global/{market}/compare/{symbol}")
async def global_compare(market: str, symbol: str, range: str = "1mo", mode: str = "intraday"):
    result = await asyncio.to_thread(compare_strategies, symbol.upper(), None, range, mode, market)
    return result


@app.get("/us")
async def us_page():
    path = os.path.join(FRONTEND_DIR, "us.html")
    if os.path.exists(path):
        with open(path) as f:
            return HTMLResponse(f.read())
    return HTMLResponse("<h1>US Market page not found</h1>", status_code=404)


@app.get("/forex")
async def forex_page():
    path = os.path.join(FRONTEND_DIR, "forex.html")
    if os.path.exists(path):
        with open(path) as f:
            return HTMLResponse(f.read())
    return HTMLResponse("<h1>Forex page not found</h1>", status_code=404)


@app.get("/paper")
async def paper_page():
    paper_path = os.path.join(FRONTEND_DIR, "paper.html")
    if os.path.exists(paper_path):
        with open(paper_path) as f:
            return HTMLResponse(f.read())
    return HTMLResponse("<h1>Paper Trading page not found</h1>", status_code=404)


@app.get("/{page}.html")
async def serve_page(page: str):
    safe_name = page.replace("/", "").replace("..", "") + ".html"
    path = os.path.join(FRONTEND_DIR, safe_name)
    if os.path.exists(path):
        with open(path) as f:
            return HTMLResponse(f.read())
    return HTMLResponse("Not found", status_code=404)


@app.get("/")
async def index():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        with open(index_path) as f:
            return HTMLResponse(f.read())
    return HTMLResponse("""
    <html><head><title>VOrderBlock - API Server</title></head>
    <body style="background:#04060A;color:#E8F1FF;font-family:Inter Tight,system-ui;padding:40px">
    <h1>VOrderBlock - API Server</h1>
    <p>Engine is running. API endpoints:</p>
    <ul>
        <li><a href="/api/snapshot" style="color:#19E58C">/api/snapshot</a> - Full market snapshot</li>
        <li><a href="/api/market/status" style="color:#19E58C">/api/market/status</a> - Market status</li>
        <li><a href="/api/stream" style="color:#19E58C">/api/stream</a> - SSE live stream</li>
        <li><code style="color:#6FA3FF">/api/chart/{symbol}</code> - Stock chart data</li>
    </ul>
    <p style="color:#3A4658">Data powered by Yahoo Finance + NSE Direct</p>
    </body></html>
    """)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
