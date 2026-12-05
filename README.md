<p align="center">
  <img src="https://img.shields.io/badge/VOrderBlock-Trading%20Terminal-04060A?style=for-the-badge&labelColor=04060A&color=19E58C" alt="VOrderBlock" />
</p>

<h1 align="center">VOrderBlock</h1>

<p align="center">
  <strong>ICT/SMC Order Block Trading Terminal for NSE F&O Stocks</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/NSE-134%20F%26O%20Stocks-FF9F1C?style=flat-square" />
  <img src="https://img.shields.io/badge/Strategy-V2%20Confluence-6FA3FF?style=flat-square" />
  <img src="https://img.shields.io/badge/Backtest-+130R%2Fmonth-19E58C?style=flat-square" />
</p>

---

## What is VOrderBlock?

A real-time trading terminal that detects **ICT Order Blocks** across all 134 NSE F&O stocks, scores them using a 7-factor confluence system, and generates actionable trade setups with precise entry, stop-loss, and target levels.

Built for **intraday F&O traders** who follow Smart Money Concepts (SMC) / Inner Circle Trader (ICT) methodology.

### Key Features

- **Real-time Order Block Detection** - Scans all 134 F&O stocks continuously
- **7-Factor Confluence Scoring** - BOS, Trend, FVG, Sweep, Impulse, Volume, Tight zone
- **Multi-Source Live Data** - Fyers API > VolumeLens > NSE Direct > Yahoo Finance
- **14 Backtested Strategies** - From base V1 to precision V4e, all battle-tested
- **Paper Trading** - Practice with virtual trades, track P&L, manage positions
- **Interactive Charts** - Candlestick charts with OB zones, VWAP, volume profile
- **OB Finder** - Browse all detected order blocks sorted by confluence score
- **Multi-Timeframe** - 1m, 5m, 15m, 1h, Daily charts via Fyers API

---

## Strategy Performance

The V2 Confluence strategy was backtested across all 134 F&O stocks over 1 month of intraday data:

| Metric | V2 Confluence | V4c 5-Factor | V3g Full Stack |
|--------|:---:|:---:|:---:|
| **Trades** | 800 | 364 | 118 |
| **Win Rate** | 47.3% | 54.4% | 63.6% |
| **Total PnL** | +130.0R | +112.7R | +59.5R |
| **Per Trade** | +0.163R | +0.310R | +0.504R |
| **Profit Factor** | 1.29 | 1.68 | 2.38 |
| **Stocks Profitable** | 62% | 58% | -- |

> **R** = risk unit. With Rs 1,000 risk per trade, +130R = Rs 1,30,000/month profit across the universe.

### How Trades Work

| Outcome | Payout | Mechanism |
|---------|--------|-----------|
| Full Win | +2.0R | 50% exits at T1 (1.5R) + 50% at T2 (2.5R) |
| Partial Win | +0.75R | 50% exits at T1, SL moves to breakeven, stopped out |
| Loss | -1.0R | SL hit before T1 |

---

## Confluence Scoring (7 Factors)

Every detected Order Block is scored on these factors. Minimum 3.0 to generate a trade setup:

| Points | Factor | What It Checks |
|--------|--------|----------------|
| +3.0 | **BOS** | Impulse from this OB broke a previous swing high/low |
| +1.5 | **Trend** | OB direction matches the structural trend |
| +1.5 | **FVG** | Fair Value Gap exists in the impulse candles |
| +1.5 | **Sweep** | Liquidity was swept at a swing level before OB formed |
| +1.0 | **Impulse** | Impulse move > 2x ATR |
| +0.75 | **Volume** | OB candle volume > 1.5x average |
| +0.75 | **Tight** | OB body < 0.5x ATR (tight, precise zone) |

---

## Architecture

```
server.py                FastAPI + SSE, serves API + frontend
engine/
  snapshot.py            MarketEngine: data fetch -> OB detect -> score -> JSON
  ob_detector.py         Order Block detection (opposing candle + 1.5x ATR impulse)
  confluence.py          7-factor confluence scoring (min 3.0 to trade)
  structure.py           Swing points, BOS/CHoCH, trend detection
  fvg.py                 Fair Value Gap detection
  backtester.py          Backtest engine (v1-v4 strategies, intraday + nextday)
  strategies.py          14-strategy registry with filter configurations
  scorer.py              Stock ranking, conviction scoring, pick selection
  fyers_fetcher.py       Fyers API v3 (live quotes + OHLCV candles)
  vl_fetcher.py          VolumeLens API (backup data source)
  nse_fetcher.py         Yahoo Finance spark (bulk) + chart (single) fetch
  nse_direct_fetcher.py  NSE Direct API for live overlay
  paper_trader.py        Paper trading engine with position management
  config.py              134 F&O symbols, sectors, market hours
  vwap.py                VWAP computation + hold detection
  sectors.py             Sector aggregation and rotation stages
frontend/
  index.html             Main trading terminal (single-file SPA)
  paper.html             Paper trading interface with TradingView charts
```

### Data Pipeline

| Source | Data | Priority |
|--------|------|----------|
| **Fyers API** | Live quotes (134 stocks) + OHLCV candles | 1st (primary) |
| **VolumeLens** | Batch quotes + 5m candles | 2nd (fallback) |
| **NSE Direct** | Live LTP/OHLV overlay | 3rd |
| **Yahoo Finance** | Spark close prices + chart OHLCV | 4th (always-on base) |

Refresh interval: **10s** during market hours, **5min** outside.

---

## Setup

### Prerequisites

- Python 3.12+
- Fyers API account (free) for live data
- Docker (optional, for deployment)

### Local Development

```bash
# Clone
git clone https://github.com/vivekghinaiya/orderblock-clone.git
cd orderblock-clone

# Install dependencies
pip install -r requirements.txt

# Set environment variables
export FYERS_APP_ID=your_app_id
export FYERS_SECRET=your_secret
export FYERS_FY_ID=your_fyers_id
export FYERS_PIN=your_pin
export FYERS_TOTP_SECRET=your_totp_secret

# Run
python server.py
# Open http://localhost:8000
```

### Docker Deployment

```bash
# Set credentials in .env file
cat > .env << 'EOF'
FYERS_APP_ID=your_app_id
FYERS_SECRET=your_secret
FYERS_FY_ID=your_fyers_id
FYERS_PIN=your_pin
FYERS_TOTP_SECRET=your_totp_secret
EOF

# Build and run
docker compose up -d --build

# Check health
docker ps  # Should show (healthy) after ~30s
```

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Main trading terminal |
| `/paper` | GET | Paper trading interface |
| `/api/snapshot` | GET | Full market snapshot (all 134 stocks) |
| `/api/chart/{symbol}` | GET | Stock chart with OB detection |
| `/api/chart/{symbol}?tf=1m` | GET | Multi-timeframe chart (1m/5m/15m/1h/1d) |
| `/api/ob-levels` | GET | All detected OB levels |
| `/api/backtest/{symbol}` | GET | Backtest a strategy on one stock |
| `/api/backtest/universe` | GET | Backtest across all 134 stocks |
| `/api/compare/{symbol}` | GET | Compare all strategies on one stock |
| `/api/strategies` | GET | List available strategies |
| `/api/fyers/status` | GET | Fyers connection status |
| `/api/market/status` | GET | Market open/closed status |
| `/api/stream` | GET | SSE stream for live updates |
| `/api/paper/trades` | GET | Paper trading positions |
| `/api/paper/trade` | POST | Open a paper trade |
| `/api/refresh` | POST | Force data refresh |

---

## Available Strategies

| Strategy | Label | Description |
|----------|-------|-------------|
| `v1` | Original | Base OB detection, no filters |
| `v2` | Confluence | 7-factor scoring, min 3.0 score |
| `v3a` | Time Filter | Skip entries outside 09:30-14:30 |
| `v3b` | Trend Gate | Require trend alignment |
| `v3c` | Fresh Zone | First-touch zones only |
| `v3e` | Entry Volume | Above-average volume on rejection candle |
| `v3g` | Full Stack | All filters combined |
| `v4a` | Session Filter | Skip 10:xx entries (poison hour) |
| `v4c` | 5-Factor Gate | Require 5+ confluence factors |
| `v4d` | Precision | 5-Factor + max 0.3% risk |
| `v4e` | Precision+ | 5-Factor + 0.3% risk + session filter |

---

## Tech Stack

- **Backend**: Python 3.12, FastAPI, NumPy, Pandas
- **Frontend**: Vanilla HTML/CSS/JS (single-file SPA)
- **Charts**: TradingView Lightweight Charts v4.2.0
- **Data**: Fyers API v3, Yahoo Finance, NSE Direct
- **Deployment**: Docker, Oracle Cloud Free Tier ARM VM
- **Real-time**: Server-Sent Events (SSE)

---

## License

Private project. Not for redistribution.
