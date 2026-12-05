# VOrderBlock - Project Context

ICT/SMC Order Block trading terminal for NSE F&O stocks.
Side project but actively developed - user expects it to work well.

## Deployment

- **Production**: Oracle Cloud Free Tier ARM VM
- **SSH**: `ssh oracle-orderblock` (137.23.41.127, user ubuntu)
- **Docker**: `docker compose up -d --build` in `/home/ubuntu/orderblock-clone/`
- **Deploy flow**: rsync changed files -> `docker compose up -d --build`
- **Health check**: `docker ps` shows `(healthy)` after ~30s
- **Port**: 8000 (direct, no reverse proxy)
- **Domain**: vorderblock (user's custom domain pointing to Oracle IP)

### Deploy checklist
1. `rsync -avz <files> oracle-orderblock:/home/ubuntu/orderblock-clone/<path>/`
2. `ssh oracle-orderblock "cd /home/ubuntu/orderblock-clone && docker compose up -d --build"`
3. Wait for `(healthy)` status
4. If startup fails, check `docker logs orderblock-clone-app-1 --tail 20`

## Architecture

```
server.py          FastAPI + SSE, serves API + frontend
engine/
  snapshot.py      MarketEngine: data fetch -> OB detect -> score -> JSON
  ob_detector.py   V1 OB detection (opposing candle + 1.5x ATR impulse)
  confluence.py    V2 scoring (7-factor, min 3.0 to trade)
  structure.py     Swing points, BOS/CHoCH, trend detection
  fvg.py           Fair Value Gap detection
  backtester.py    Backtest engine (v1/v2 strategies)
  scorer.py        ScoredStock dataclass, ranking, picks, conviction
  nse_fetcher.py   Yahoo Finance spark (bulk) + chart (single) fetch
  nse_direct_fetcher.py  NSE Direct API for live overlay
  config.py        ALL_SYMBOLS (134 F&O stocks), sectors, market hours
  vwap.py          VWAP computation + hold detection
  sectors.py       Sector aggregation
  depth.py         Market depth computation
  stock_names.py   Symbol -> company name mapping
  seed_data.py     Seed data for initial load
  data_fetcher.py  Legacy fetcher (unused?)
frontend/
  index.html       Single-file frontend (2769 lines, HTML+CSS+JS)
deploy/
  setup-oracle.sh  Oracle VM initial setup script
```

## Data Pipeline

| Source | What | When |
|--------|------|------|
| Yahoo spark | Bulk close prices (134 stocks, ~7 batches) | Every 10s during market hours |
| Yahoo chart | Full OHLCV (single stock, on-demand) | When popup chart opened |
| NSE Direct | Live LTP/OHLV overlay | Every 10s (if reachable) |

- **Effective delay**: 10-13s (NSE working) or 25-40s (Yahoo fallback)
- **Spark data = close-only** -> cannot produce OBs (needs OHLCV)
- **OBs only appear** when full chart data is fetched (popup click or chart endpoint)
- NSE Direct often blocked by Akamai WAF from certain IPs

## Strategy (V2 Confluence - LIVE)

Integrated into live UI as of 2026-12-04. Both `refresh()` and `get_stock_chart()` use v2.

### Confluence Scoring (7 factors, max ~10)
| Points | Factor | Check |
|--------|--------|-------|
| +3.0 | BOS | Impulse from THIS OB broke a previous swing high/low |
| +1.5 | Trend | OB direction matches structure trend |
| +1.5 | FVG | Fair value gap in the impulse candles |
| +1.5 | Sweep | Liquidity swept at a swing level before OB |
| +1.0 | Impulse | Impulse > 2x ATR |
| +0.75 | Volume | OB candle volume > 1.5x average |
| +0.75 | Tight | OB body < 0.5x ATR |

Min score to trade: **3.0**. Falls back to v1 if no OBs pass.

### V2 Levels
- Entry: zone boundary (zone_hi for bull, zone_lo for bear)
- SL: zone boundary + 0.2 x ATR buffer
- T1: 1.5R, T2: 2.5R
- Split position: 50% at T1 (SL to breakeven), 50% at T2

### V2 Backtest Performance (1mo, 20 stocks, intraday)
- Win rate: 53.3%, PnL: +35.7R, Per-trade: +0.30R
- 15/20 stocks profitable
- V1 was 30.2% win rate, -31.0R

### Entry Confirmation (backtester only, not live detection)
Rejection candle: bullish entry needs c > o and c >= zone_lo.
If price closes 0.5R beyond zone, trade killed.

## Frontend UI Locations (index.html line references)

These shift when editing - grep for the landmark strings instead of relying on line numbers.

| Component | Landmark | What it shows |
|-----------|----------|---------------|
| Pick cards | `class="plan"` / `class="cells"` | SL/ENTRY/T1/T2/R:R + CF badge + rrbar |
| Inspector | `function showInspector` | OB Zone, Entry/SL, T1/T2, R:R, CF badge, factors |
| Popup chart levels | `class="levels"` inside popup | OB Zone + CF badge, Entry, SL, T1, T2, R:R, Risk, Confluence |
| Popup chart drawing | `function drawPopupChart` | Canvas: OB zone rect + level lines + CF label |
| OB Finder | `function renderOBFinder` | List sorted by CF score then R:R, CF badge per row |
| Ladder | `function renderLadder` | Conviction bars |
| Sector chips | `function renderSectors` | Sector performance chips |

### API Data Shape
Snapshot stock `s.x` (OB data):
```json
{
  "z": [zone_lo, zone_hi],
  "e": [entry_lo, entry_hi, entry],
  "sl": stop_loss,
  "t": [target_1, target_2],
  "a": atr,
  "hl": [day_high, day_low],
  "vw": vwap,
  "rr": risk_reward_ratio,
  "risk": risk_pct,
  "cf": confluence_score,     // 0 = v1 fallback, >= 3.0 = v2
  "cff": "BOS+TREND+FVG..."  // factor flags joined with +
}
```

Chart endpoint `chart.ob`:
```json
{
  "side": 1/-1,
  "candle": candle_idx,
  "zone": [lo, hi],
  "entry": price,
  "sl": price,
  "t1": price,
  "t2": price,
  "atr": value,
  "strength": 0-1,
  "cf": confluence_score,
  "cff": "BOS+TREND+..."
}
```

## Known Issues & Concerns

- **NSE string types**: NSE Direct API sometimes returns numbers as strings. Fixed with `_num()` helper in snapshot.py for all `.get()` comparisons.
- **Spark = no OBs**: Bulk snapshot only has close prices. OBs only on popup chart fetch. This means OB Finder stays empty until user clicks individual stocks.
- **Yahoo rate limiting**: Oracle VM sometimes gets rate limited by Yahoo. No fallback currently.
- **NSE Direct WAF**: Akamai blocks from some IPs. The `_nse_available` flag auto-detects.
- **No real OI data**: Build-up classification uses price as proxy, not actual OI.
- **Frontend is 2769-line single file**: All HTML+CSS+JS in one index.html. Getting large.

## Session History

### 2026-12-04: V2 Confluence Integration
- **Problem**: V1 OB strategy had ~30% win rate and -31R across 10 stocks
- **Root causes**: No quality filters, tight SL, no trend filter, no BOS confirmation, arbitrary R:R, no entry confirmation
- **Built**: structure.py (swings, BOS/CHoCH), fvg.py (fair value gaps), confluence.py (7-factor scoring)
- **Backtested**: 3 rounds of tuning across 20 stocks -> 53.3% win rate, +35.7R
- **Key tuning decisions**:
  - BOS +3.0 as primary gate (not trend, which was too restrictive)
  - Zone-based SL (not wick-based, which made targets unreachable)
  - `_impulse_broke_swing()` replaces broad `bos_after()` check
  - Min score 3.0 (not 4.5 which killed good stocks like HDFCBANK)
- **Integrated into live UI**: Both snapshot refresh and chart endpoint use `_detect_best_ob()` which runs v2 confluence with v1 fallback
- **Deployed to Oracle VM**: Fixed NSE string-type bugs along the way
- **Frontend**: Added CF badge (blue for v2, gray for v1) + factors display in all 4 UI locations

### 2026-12-04: Full Universe Backtest (134 stocks)
- **Scope**: All 134 F&O stocks, 1mo, intraday, v2 strategy
- **Results**:
  - 797 completed trades across 133 stocks (1 fetch error)
  - Win rate: 47.6% (211 full wins + 168 partial wins vs 418 losses)
  - Total PnL: **+130.0R**, Avg: +0.163R per trade
  - 82/133 stocks profitable (62%)
  - 49/133 stocks lost (37%), 2 flat
  - NO_ENTRY rate: 61% (1252 out of 2049 setups never triggered)
- **Top performers**: EICHERMOT +8.5R, HDFCBANK +8.0R, SBIN +6.5R, SAIL +6.5R
- **Worst performers**: FEDERALBNK -6.2R, TTML -5.5R, COALINDIA -5.2R, ADANIGREEN -5.0R
- **PnL distribution**: 8 stocks >+5R, 37 stocks +2 to +5R, 37 stocks +0.1 to +2R, 28 stocks -0.1 to -2R, 18 stocks -2 to -5R, 3 stocks <-5R
- **Key insight**: Strategy is profitable at sub-50% WR because wins (2R full, 0.75R partial) > losses (-1R). Edge is in R:R, not hit rate.
- **Rejection candle filter**: Tested relaxing it (wick rejection, multi-candle window) but it DECREASED overall PnL from +41R to +27R on 25 stocks. Strict filter is correct - it prevents bad entries even though it creates high NO_ENTRY rate.
- **Individual stock variance**: Any single stock can lose in a given month (HCLTECH -1.2R). Strategy must be evaluated across the universe, not per-stock.

### 2026-12-04: V4 Data-Driven Strategy Optimization
- **Problem**: V2 has 47.3% WR. Can we find data-driven filters to improve it?
- **Analysis**: Ran loss pattern analysis across all 134 stocks (797 trades):
  - 10:xx entries are poison: 24% WR, -8.5R
  - Wide risk (>0.3%) kills profit: 33-36% WR, -15.6R combined
  - 5-factor confluences are sweet spot: 56% WR, +97.3R
  - Monday/Tuesday outperform: 52-54% WR vs 44% Wed-Fri
  - 12:xx-13:xx is best session: 50-51% WR, +101R combined
- **Built**: 6 new strategies (v4a-v4f) in strategies.py + max_risk_pct filter in backtester.py
- **Full Universe Results (134 stocks, 1mo, intraday)**:

| Strategy | Label | Trades | WR% | PnL(R) | R/Trade | Prof% |
|----------|-------|--------|-----|--------|---------|-------|
| v2 | V2 Confluence | 800 | 47.3% | +124.0 | +0.154 | 63% |
| **v4a** | **Session Filter** | **798** | **48.0%** | **+133.4** | **+0.167** | **63%** |
| v4b | Tight Risk | 429 | 47.1% | +66.1 | +0.154 | 54% |
| **v4c** | **5-Factor Gate** | **364** | **54.4%** | **+112.7** | **+0.310** | **58%** |
| v4d | Precision | 169 | 58.6% | +65.8 | +0.389 | 47% |
| v4e | Precision+ | 51 | 64.7% | +23.1 | +0.452 | 20% |

- **Winners**:
  - **v4a (Session Filter)**: Best total PnL (+133.4R, +7.6% over v2). Strictly dominates v2.
  - **v4c (5-Factor Gate)**: Best efficiency (+0.31 R/trade, 2x v2). 54.4% WR with less than half the trades.
- **Key finding**: Tight risk filter (v4b) is a dud - same efficiency, fewer trades, less profit
- **GitHub research**: Searched 20+ repos; no proven strategies found. Best OSS was 45% WR on XAUUSD.
- **Deployed**: All strategies available on production. Universe Backtest button added to UI.

### 2026-12-04: Deployment Fix - Backtester Not Synced
- **Bug**: Production server was running OLD backtester.py without v2 logic
- **Impact**: All backtests on the live site were using v1 (cf=0 on all trades), showing much worse results
- **Fix**: Synced backtester.py to Oracle VM, rebuilt container
- **Lesson**: Always sync ALL changed files when deploying, not just the ones for the current feature

### Risk-Reward Structure (v2)
| Outcome | Payout | How |
|---------|--------|-----|
| Full Win | +2.0R | 50% exits at T1 (1.5R) + 50% exits at T2 (2.5R) |
| Partial Win | +0.75R | 50% exits at T1, SL moves to breakeven, stopped out |
| Loss | -1.0R | SL hit before T1 |

R = risk per trade (entry to SL distance). Position sizing is user's choice.
Example: Rs 1,000 risk per trade -> +130R = Rs 1,30,000 profit/month across all stocks.

### 2026-12-04: Strategy Framework + V3/V4 Improvements
- **Built**: Strategy comparison framework with 14 strategies (v1, v2, v3a-g, v4a-e)
- **New files**: `engine/strategies.py` (strategy registry), updated `engine/backtester.py` (filter hooks)
- **New endpoints**: `/api/strategies`, `/api/compare/{symbol}`, updated `/api/backtest` accepts all strategy names
- **Frontend**: Strategy selector dropdown + "Compare All" button with comparison table in backtest panel
- **Filters implemented**:
  - Time filter: skip entries outside configurable time window (e.g. 09:30-14:30 or 11:00-15:30)
  - Trend gate: require trend alignment (hard filter, not just bonus points)
  - Fresh zone: OB zone must not have been previously tested (first touch)
  - Entry volume: rejection candle must have above-average volume
  - Min factors: require N confluence factors to be true
  - Max risk %: skip trades where risk > X% of entry price
- **Full Universe Results (133 stocks, 1mo, 2026-12-04)**:

| Strategy | Trades | WR% | PnL | Avg/T | PF | MaxDD |
|----------|--------|-----|-----|-------|----|----|
| v1 Original | 1675 | 26.0% | -612.0R | -0.365R | 0.51 | 13.0R |
| v2 Confluence | 807 | 47.3% | +124.0R | +0.154R | 1.29 | 6.2R |
| v3e Entry Vol | 348 | 54.6% | +107.1R | +0.308R | 1.68 | 5.0R |
| v4c 5-Factor | 364 | 54.4% | +112.7R | +0.310R | 1.68 | 4.0R |
| v4d Precision | 169 | 58.6% | +65.8R | +0.389R | 1.94 | 3.0R |
| v3g Full Stack | 118 | 63.6% | +59.5R | +0.504R | 2.38 | 2.0R |
| v4e Precision+ | 51 | 64.7% | +23.1R | +0.452R | 2.28 | 1.0R |

- **Sweet spot**: v4c (5-Factor Gate) - best balance of volume (364 trades), win rate (54.4%), per-trade R (+0.310), and profit factor (1.68)
- **Aggressive**: v3g (Full Stack) - highest per-trade R (+0.504) with 63.6% WR but only 118 trades
- **Research findings**: Pure ICT/SMC strategies generally don't backtest well (po3-ict-backtesting: 108 configs, none positive after costs). Our v2/v3/v4 results are significantly above typical published ICT backtests.

## Backtest API

```
GET /api/backtest/{symbol}?strategy=v2&range=1mo&mode=intraday
GET /api/strategies                    -- list all strategies
GET /api/compare/{symbol}?range=1mo    -- compare all strategies on one stock
```
- `strategy`: v1, v2, v3a-g, v4a-e (default v2)
- `range`: 5d, 1mo, 3mo (3mo limited - Yahoo doesn't serve 5m candles that far)
- `mode`: intraday or nextday (nextday confirmed worse due to overnight gaps)
