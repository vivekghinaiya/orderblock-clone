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
from engine.backtester import backtest_symbol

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
                    await _broadcast({"event": "market", "data": snapshot["meta"]})
                    await _broadcast({"event": "ob", "data": {"ts": time.time()}})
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


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _refresh_task
    log.info("Starting OrderBlock Clone engine...")
    await asyncio.to_thread(engine.initialize)
    # do an initial refresh
    await asyncio.to_thread(engine.refresh)
    _refresh_task = asyncio.create_task(_refresh_loop())
    log.info("Engine ready. Serving at http://localhost:8000")
    yield
    if _refresh_task:
        _refresh_task.cancel()


app = FastAPI(title="OrderBlock Clone", lifespan=lifespan)


@app.get("/api/snapshot")
async def get_snapshot():
    if engine.snapshot is None or not engine.snapshot.get("stocks"):
        return JSONResponse({"error": "Loading data...", "summary": {"total": 0, "nBull": 0, "nBear": 0}}, status_code=200)
    return engine.snapshot


@app.get("/api/chart/{symbol}")
async def get_chart(symbol: str):
    chart = await asyncio.to_thread(engine.get_stock_chart, symbol.upper())
    if chart is None:
        return JSONResponse({"error": "No data"}, status_code=404)
    return chart


@app.get("/api/backtest/{symbol}")
async def run_backtest(symbol: str, range: str = "1mo", mode: str = "intraday"):
    allowed_ranges = {"5d", "1mo", "3mo"}
    allowed_modes = {"intraday", "nextday"}
    if range not in allowed_ranges:
        return JSONResponse({"error": f"Range must be one of: {', '.join(allowed_ranges)}"}, status_code=400)
    if mode not in allowed_modes:
        mode = "intraday"
    result = await asyncio.to_thread(backtest_symbol, symbol.upper(), range, mode)
    return result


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
        "feed": "",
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
