"""
Sector aggregation: computes sector-level stats from individual stocks.
"""
from dataclasses import dataclass
from .scorer import ScoredStock


@dataclass
class SectorData:
    sector: str
    change_pct: float    # average % change of stocks in sector
    advance: int         # stocks going up
    decline: int         # stocks going down
    total: int           # total stocks
    lead_stock: str      # strongest stock in this sector
    lead_change: float   # its % change
    stage: str = ""      # RRG stage: LEADING, IMPROVING, WEAKENING, LAGGING

    @property
    def as_dict(self) -> dict:
        d = {
            "sec": self.sector,
            "chg": round(self.change_pct, 2),
            "adv": self.advance,
            "dec": self.decline,
            "n": self.total,
            "lead": self.lead_stock,
            "leadChg": round(self.lead_change, 2),
        }
        if self.stage:
            d["stage"] = self.stage
        return d


def aggregate_sectors(stocks: list[ScoredStock]) -> list[SectorData]:
    """
    Group stocks by sector and compute aggregate metrics.
    Returns list sorted by absolute change (strongest movers first).
    """
    sec_map: dict[str, list[ScoredStock]] = {}
    for s in stocks:
        sec_map.setdefault(s.sector, []).append(s)

    sectors = []
    for sec_name, sec_stocks in sec_map.items():
        if not sec_stocks:
            continue

        changes = [s.change_pct for s in sec_stocks]
        avg_chg = sum(changes) / len(changes)
        adv = sum(1 for c in changes if c > 0)
        dec = sum(1 for c in changes if c < 0)

        lead = max(sec_stocks, key=lambda s: abs(s.change_pct))

        sectors.append(SectorData(
            sector=sec_name,
            change_pct=avg_chg,
            advance=adv,
            decline=dec,
            total=len(sec_stocks),
            lead_stock=lead.symbol,
            lead_change=lead.change_pct,
        ))

    sectors.sort(key=lambda s: abs(s.change_pct), reverse=True)
    return sectors


def classify_stages(sectors: list[SectorData], nifty_chg: float) -> None:
    """Add RRG-style stage classification to each sector in-place.
    RS = sector performance relative to NIFTY 50.
    Momentum = breadth ratio (advancing / total) centered at 0.5."""
    for s in sectors:
        breadth = s.advance / s.total if s.total > 0 else 0.5
        rs = s.change_pct - nifty_chg
        momentum = breadth - 0.5

        if rs > 0 and momentum > 0:
            s.stage = "LEADING"
        elif rs < 0 and momentum > 0:
            s.stage = "IMPROVING"
        elif rs < 0 and momentum <= 0:
            s.stage = "LAGGING"
        else:
            s.stage = "WEAKENING"
