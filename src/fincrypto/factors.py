"""Extended crypto factor zoo for Numerai Crypto — exact Decimal, additive.

The standard pack in :mod:`fincrypto.features` (momentum_{7,30,90}d,
volatility_30d, volume_trend_30d) stays byte-stable; this module adds the
factors that carry real cross-sectional edge in crypto — multi-horizon and
downside volatility, the lottery (MAX) factor, moving-average gaps, return
skewness, and Amihud illiquidity from close x volume — all from the same
per-day ``finfield:close`` / ``finfield:volume`` facts already in the field.

Crypto trades every calendar day, so — like :mod:`fincrypto.features` — windows
count rows (dense daily series), preferring ``finfield-consensus`` facts. All
arithmetic is Decimal at a fixed 28-digit precision; every factor mints a
scale-6 ``pure`` FinFact whose ``derived_from`` lists exactly its input CIDs.
"""
from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from typing import Optional, Sequence

from finfacts.model import FinFact, Period, Source

from .features import closes, volumes

FACTOR_SOURCE = Source(kind="fincrypto-feature", ref="fincrypto.factors")
FEATURE_SCALE = 6
QUANTUM = Decimal("0.000001")
PREC = 28
# Amihud ILLIQ is ~1e-12..1e-9 in raw 1/USD; report x 1e9 so a scale-6 fact
# carries signal instead of underflowing to zero. Rank (all Numerai submits)
# is invariant to any positive monotonic scaling, so this is presentation only.
AMIHUD_SCALE = Decimal(10) ** 9


def _daily_returns(series: Sequence[FinFact], days: int) -> Optional[list[Decimal]]:
    """The last ``days`` consecutive simple returns (None if too short / zero base)."""
    if len(series) < days + 1:
        return None
    window = [f.decimal for f in series[-days - 1:]]
    out = []
    for prev, cur in zip(window, window[1:]):
        if prev == 0:
            return None
        out.append(cur / prev - 1)
    return out


def downside_volatility(facts: Sequence[FinFact], days: int) -> Optional[Decimal]:
    """Semideviation: sqrt(mean(min(r,0)^2)) over the last ``days`` returns."""
    with localcontext() as ctx:
        ctx.prec = PREC
        returns = _daily_returns(closes(facts), days)
        if returns is None:
            return None
        n = Decimal(len(returns))
        downside = sum((r ** 2 for r in returns if r < 0), Decimal(0))
        return (downside / n).sqrt()


def max_return(facts: Sequence[FinFact], days: int) -> Optional[Decimal]:
    """Largest single-day return over the last ``days`` (the lottery/MAX factor)."""
    with localcontext() as ctx:
        ctx.prec = PREC
        returns = _daily_returns(closes(facts), days)
        if not returns:
            return None
        return max(returns)


def ma_gap(facts: Sequence[FinFact], days: int) -> Optional[Decimal]:
    """close[t] / mean(last ``days`` closes) - 1 (distance from moving average)."""
    series = closes(facts)
    if len(series) < days:
        return None
    with localcontext() as ctx:
        ctx.prec = PREC
        window = [f.decimal for f in series[-days:]]
        mean = sum(window, Decimal(0)) / Decimal(len(window))
        if mean == 0:
            return None
        return window[-1] / mean - 1


def skew(facts: Sequence[FinFact], days: int) -> Optional[Decimal]:
    """Sample skewness of the last ``days`` daily returns (None if flat/too short)."""
    with localcontext() as ctx:
        ctx.prec = PREC
        returns = _daily_returns(closes(facts), days)
        if returns is None or len(returns) < 3:
            return None
        n = Decimal(len(returns))
        mean = sum(returns, Decimal(0)) / n
        m2 = sum(((r - mean) ** 2 for r in returns), Decimal(0)) / n
        m3 = sum(((r - mean) ** 3 for r in returns), Decimal(0)) / n
        if m2 == 0:
            return None
        return m3 / (m2.sqrt() ** 3)


def amihud_illiquidity(facts: Sequence[FinFact], days: int) -> Optional[Decimal]:
    """Amihud (2002) illiquidity, x 1e9: mean over the window of
    ``|daily return| / dollar_volume``, dollar_volume = close x volume.

    A higher value means price moves more per dollar traded — the illiquidity
    premium. Computed only on days that carry BOTH a close and a volume fact,
    on consecutive close days; None without at least 2 usable days.
    """
    cs = {f.period.end: f.decimal for f in closes(facts)}
    vs = {f.period.end: f.decimal for f in volumes(facts)}
    days_both = sorted(d for d in cs if d in vs)
    if len(days_both) < 2:
        return None
    tail = days_both[-(days + 1):] if days + 1 <= len(days_both) else days_both
    with localcontext() as ctx:
        ctx.prec = PREC
        ratios = []
        for prev, cur in zip(tail, tail[1:]):
            p, c = cs[prev], cs[cur]
            dollar_vol = c * vs[cur]
            if p == 0 or dollar_vol == 0:
                continue
            ret = c / p - 1
            ratios.append(abs(ret) / dollar_vol)
        if not ratios:
            return None
        return (sum(ratios, Decimal(0)) / Decimal(len(ratios))) * AMIHUD_SCALE


def factor_facts(entity_id: str, facts: Sequence[FinFact], asof_day: str) -> list[FinFact]:
    """Extended crypto factor pack as scale-6 ``pure`` facts dated ``asof_day``.

    Only facts for ``entity_id`` with ``period.end <= asof_day`` feed the
    windows (no lookahead). Emits, data permitting:
      fincrypto:momentum_14d, fincrypto:momentum_180d,
      fincrypto:volatility_7d, fincrypto:volatility_90d,
      fincrypto:downside_vol_30d, fincrypto:max_return_14d,
      fincrypto:ma_gap_30, fincrypto:ma_gap_90, fincrypto:skew_30d,
      fincrypto:volume_trend_7d, fincrypto:amihud_illiq_30d
    """
    from .features import momentum, volatility, volume_trend

    usable = [f for f in facts if f.entity_id == entity_id and f.period.end <= asof_day]
    cs, vs = closes(usable), volumes(usable)
    all_inputs = tuple(sorted(f.cid for f in cs + vs))

    values = {
        "fincrypto:momentum_14d": momentum(usable, 14),
        "fincrypto:momentum_180d": momentum(usable, 180),
        "fincrypto:volatility_7d": volatility(usable, 7),
        "fincrypto:volatility_90d": volatility(usable, 90),
        "fincrypto:downside_vol_30d": downside_volatility(usable, 30),
        "fincrypto:max_return_14d": max_return(usable, 14),
        "fincrypto:ma_gap_30": ma_gap(usable, 30),
        "fincrypto:ma_gap_90": ma_gap(usable, 90),
        "fincrypto:skew_30d": skew(usable, 30),
        "fincrypto:volume_trend_7d": volume_trend(usable, 7),
        "fincrypto:amihud_illiq_30d": amihud_illiquidity(usable, 30),
    }

    out: list[FinFact] = []
    for concept in sorted(values):
        value = values[concept]
        if value is None:
            continue
        q = value.quantize(QUANTUM, rounding=ROUND_HALF_EVEN)
        out.append(FinFact(
            entity_id=entity_id, concept=concept,
            value=int(q.scaleb(FEATURE_SCALE)), scale=FEATURE_SCALE, unit="pure",
            period=Period(end=asof_day), source=FACTOR_SOURCE,
            derived_from=all_inputs,
        ))
    return out
