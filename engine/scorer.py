"""
Stock scoring, ranking, and classification engine.

Mirrors OrderBlock's scoring system:
- p: 0-1 strength score used for ranking (higher = stronger)
- side: 1 (bullish) or -1 (bearish)
- rank: position within its side (1 = strongest)
- pips: 5 boolean conviction indicators
- bu: build-up classification (LONG BUILD-UP, SHORT COVERING, etc.)
"""
import numpy as np
from dataclasses import dataclass, field
from .ob_detector import OrderBlock
from .vwap import vwap_hold


@dataclass
class ScoredStock:
    symbol: str
    name: str
    sector: str
    ltp: float
    change_pct: float
    change_pts: float
    prev_close: float
    open_price: float
    day_high: float
    day_low: float
    volume: int
    volume_weight: float  # relative volume (0-2 scale)
    side: int             # 1 = bull, -1 = bear
    group: str            # "bull" or "bear"
    p: float              # 0-1 strength score
    rank: int = 0
    ob: OrderBlock | None = None
    confluence_score: float = 0.0
    confluence_factors: str = ""
    vwap: float = 0.0
    vwap_hold: bool = False
    buildup: str = ""
    oi_change: float = 0.0
    pips: list[bool] = field(default_factory=lambda: [False] * 5)
    conviction: int = 0   # 0-97 conviction percentage
    is_pick: bool = False  # top-3 on its side
    pick_rank: int = 0
    is_event: bool = False  # extreme move (>10%)

    @property
    def as_dict(self) -> dict:
        """Serialize for the API snapshot."""
        d = {
            "s": self.symbol,
            "n": self.name,
            "sec": self.sector,
            "l": self.ltp,
            "c": self.change_pct,
            "cp": self.change_pts,
            "o": self.open_price,
            "g": self.group,
            "p": round(self.p, 4),
            "w": round(self.volume_weight, 2),
            "top": self.is_pick,
            "rank": self.rank,
            "vwap": round(self.vwap, 2),
            "bu": self.buildup,
            "oi": round(self.oi_change, 2),
            "pips": [bool(p) for p in self.pips],
            "conv": self.conviction,
            "dayH": self.day_high,
            "dayL": self.day_low,
            "ev": self.is_event,
        }
        if self.ob:
            d["x"] = {
                "z": [self.ob.zone_lo, self.ob.zone_hi],
                "e": [self.ob.entry_lo, self.ob.entry_hi, self.ob.entry],
                "sl": self.ob.stop_loss,
                "t": [self.ob.target_1, self.ob.target_2],
                "a": self.ob.atr,
                "hl": [self.day_high, self.day_low],
                "vw": round(self.vwap, 2),
                "rr": round(abs(self.ob.target_2 - self.ob.entry) / max(abs(self.ob.entry - self.ob.stop_loss), 0.01), 1),
                "risk": round(abs(self.ob.entry - self.ob.stop_loss) / max(self.ob.entry, 1) * 100, 2),
                "cf": self.confluence_score,
                "cff": self.confluence_factors,
            }
        return d


def compute_strength_score(
    change_pct: float,
    ob_strength: float,
    vwap_holding: bool,
    volume_weight: float,
    sector_aligned: bool,
) -> float:
    """
    Compute p score (0-1) from multiple factors.
    Higher = stronger setup on its side.
    """
    # magnitude of the move (capped at 8%)
    move_score = min(abs(change_pct) / 8.0, 1.0)

    # OB quality
    ob_score = ob_strength

    # VWAP support
    vwap_score = 1.0 if vwap_holding else 0.3

    # volume confirmation
    vol_score = min(volume_weight / 1.5, 1.0)

    # sector alignment bonus
    sec_score = 1.0 if sector_aligned else 0.5

    p = (
        0.30 * move_score
        + 0.25 * ob_score
        + 0.20 * vwap_score
        + 0.15 * vol_score
        + 0.10 * sec_score
    )
    return round(min(max(p, 0.01), 0.99), 4)


def classify_buildup(change_pct: float, side: int) -> str:
    """
    Classify the OI build-up type.
    Real OI data needs a broker API; this uses price action as proxy.
    """
    if side == 1:
        if change_pct > 0:
            return "LONG BUILD-UP"
        return "SHORT COVERING"
    else:
        if change_pct < 0:
            return "SHORT BUILD-UP"
        return "LONG UNWINDING"


def compute_pips(stock: ScoredStock, sector_chg: float) -> list[bool]:
    """
    5 boolean pips matching OrderBlock's conviction system:
    1. Extreme strength: |2*p - 1| >= 0.9
    2. Build-up aligned with side
    3. VWAP hold
    4. Sector aligned OR independent move
    5. Volume strong
    """
    p1 = abs(2 * stock.p - 1) >= 0.9
    p2 = (stock.side > 0 and stock.buildup == "LONG BUILD-UP") or \
         (stock.side < 0 and stock.buildup == "SHORT BUILD-UP")
    p3 = stock.vwap_hold
    p4 = (np.sign(sector_chg) == stock.side) or abs(stock.change_pct - sector_chg) >= 1.5
    p5 = stock.volume_weight >= 0.9
    return [p1, p2, p3, p4, p5]


def rank_stocks(stocks: list[ScoredStock]) -> None:
    """
    Sort stocks into lanes (by p score descending), assign ranks within each side.
    Modifies stocks in place.
    """
    stocks.sort(key=lambda s: s.p, reverse=True)
    for i, s in enumerate(stocks):
        s.side = 1 if s.change_pct > 0 else -1
        s.group = "bull" if s.side > 0 else "bear"

    bulls = [s for s in stocks if s.side > 0]
    bears = [s for s in stocks if s.side < 0]
    bears.reverse()  # strongest bear (lowest p after sorting) first

    for i, s in enumerate(bulls):
        s.rank = i + 1
        s.is_event = False

    br = 0
    for s in bears:
        s.is_event = abs(s.change_pct) > 10
        if s.is_event:
            s.rank = 0
        else:
            br += 1
            s.rank = br

    # conviction
    for s in stocks:
        if s.rank:
            s.conviction = max(0, round(97 - 1.4 * (s.rank - 1)))
        else:
            s.conviction = 0


def select_picks(stocks: list[ScoredStock]) -> tuple[list[ScoredStock], list[ScoredStock]]:
    """
    Top-3 buys and top-3 sells, max 2 per sector.
    """
    bulls = [s for s in stocks if s.side > 0]
    bears = [s for s in stocks if s.side < 0 and not s.is_event]
    bears.sort(key=lambda s: s.rank)

    def pick_side(lst):
        out = []
        cnt = {}
        for s in lst:
            if (cnt.get(s.sector, 0)) >= 2:
                continue
            out.append(s)
            cnt[s.sector] = cnt.get(s.sector, 0) + 1
            if len(out) == 3:
                break
        return out

    buy_picks = pick_side(bulls)
    sell_picks = pick_side(bears)

    for i, s in enumerate(buy_picks):
        s.is_pick = True
        s.pick_rank = i + 1
    for i, s in enumerate(sell_picks):
        s.is_pick = True
        s.pick_rank = i + 1

    return buy_picks, sell_picks
