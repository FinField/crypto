"""Crypto features from daily FinFacts — exact math only.

Inputs are per-day ``finfield:close`` / ``finfield:volume`` facts for one
"SYM CRYPTO" entity — ideally ``finfield-consensus`` facts, because crypto
prices are continuous, venue-dependent quantities that converge through vank
voting (``finknit.vote.float_consensus``), never through float equality.

Crypto trades 365 days a year, so windows count calendar rows, not sessions:
7/30/90-day momentum, 30-day return volatility, 30-day volume trend. All
arithmetic is Decimal under a fixed 28-digit context; features are emitted at
scale 6 (unit "pure") with ``derived_from`` carrying the CIDs of exactly the
input facts each number was computed from.
"""
from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from typing import Optional, Sequence

from finfacts.model import FinFact, Period, Source

FEATURE_SOURCE = Source(kind="fincrypto-feature", ref="fincrypto.features")
FEATURE_SCALE = 6
QUANTUM = Decimal("0.000001")
PREC = 28
MOMENTUM_WINDOWS = (7, 30, 90)
VOLATILITY_WINDOW = 30
VOLUME_WINDOW = 30


def _preference(f: FinFact) -> tuple[int, str]:
    return (0 if f.source.kind == "finfield-consensus" else 1, f.cid)


def _series(facts: Sequence[FinFact], concept: str) -> list[FinFact]:
    """One fact per day, sorted by day.

    If a day carries several observations the consensus fact wins; remaining
    ties break on CID — deterministic, but resolve real disagreements upstream
    via vank before featurizing.
    """
    by_day: dict[str, FinFact] = {}
    for f in facts:
        if f.concept != concept:
            continue
        cur = by_day.get(f.period.end)
        if cur is None or _preference(f) < _preference(cur):
            by_day[f.period.end] = f
    return [by_day[day] for day in sorted(by_day)]


def closes(facts: Sequence[FinFact]) -> list[FinFact]:
    return _series(facts, "finfield:close")


def volumes(facts: Sequence[FinFact]) -> list[FinFact]:
    return _series(facts, "finfield:volume")


def momentum(facts: Sequence[FinFact], days: int) -> Optional[Decimal]:
    """close[t] / close[t-days] - 1; None if the series is too short or the
    base close is zero."""
    series = closes(facts)
    if len(series) < days + 1:
        return None
    base, last = series[-1 - days].decimal, series[-1].decimal
    if base == 0:
        return None
    with localcontext() as ctx:
        ctx.prec = PREC
        return last / base - 1


def volatility(facts: Sequence[FinFact], days: int) -> Optional[Decimal]:
    """Population standard deviation of the last ``days`` daily returns."""
    series = closes(facts)
    if len(series) < days + 1:
        return None
    window = [f.decimal for f in series[-days - 1:]]
    if any(c == 0 for c in window[:-1]):
        return None
    with localcontext() as ctx:
        ctx.prec = PREC
        returns = [window[i] / window[i - 1] - 1 for i in range(1, len(window))]
        mean = sum(returns) / len(returns)
        var = sum((r - mean) ** 2 for r in returns) / len(returns)
        return var.sqrt()


def volume_trend(facts: Sequence[FinFact], days: int) -> Optional[Decimal]:
    """Mean volume of the last ``days`` days over the mean of the ``days``
    before that; None without 2*days of volume history or a zero prior mean."""
    series = volumes(facts)
    if len(series) < 2 * days:
        return None
    with localcontext() as ctx:
        ctx.prec = PREC
        recent = sum(f.decimal for f in series[-days:]) / days
        prior = sum(f.decimal for f in series[-2 * days:-days]) / days
        if prior == 0:
            return None
        return recent / prior


def feature_facts(entity_id: str, facts: Sequence[FinFact], asof_day: str) -> list[FinFact]:
    """Standard crypto feature pack as scale-6 'pure' facts dated ``asof_day``.

    Only facts for ``entity_id`` with ``period.end <= asof_day`` feed the
    windows, so backfills never leak the future. Emits (data permitting)
    fincrypto:momentum_{7,30,90}d, fincrypto:volatility_30d and
    fincrypto:volume_trend_30d.
    """
    usable = [f for f in facts if f.entity_id == entity_id and f.period.end <= asof_day]
    cs, vs = closes(usable), volumes(usable)
    out: list[FinFact] = []

    def emit(concept: str, value: Optional[Decimal], inputs: Sequence[FinFact]) -> None:
        if value is None:
            return
        q = value.quantize(QUANTUM, rounding=ROUND_HALF_EVEN)
        out.append(FinFact(
            entity_id=entity_id, concept=concept,
            value=int(q.scaleb(FEATURE_SCALE)), scale=FEATURE_SCALE, unit="pure",
            period=Period(end=asof_day), source=FEATURE_SOURCE,
            derived_from=tuple(f.cid for f in inputs),
        ))

    for days in MOMENTUM_WINDOWS:
        if len(cs) >= days + 1:
            emit(f"fincrypto:momentum_{days}d", momentum(usable, days),
                 (cs[-1 - days], cs[-1]))
    if len(cs) >= VOLATILITY_WINDOW + 1:
        emit(f"fincrypto:volatility_{VOLATILITY_WINDOW}d",
             volatility(usable, VOLATILITY_WINDOW), cs[-VOLATILITY_WINDOW - 1:])
    if len(vs) >= 2 * VOLUME_WINDOW:
        emit(f"fincrypto:volume_trend_{VOLUME_WINDOW}d",
             volume_trend(usable, VOLUME_WINDOW), vs[-2 * VOLUME_WINDOW:])
    return out
