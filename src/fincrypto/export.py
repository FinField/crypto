"""Numerai Crypto submission export — Decimal end-to-end.

The tournament takes a CSV with exactly two columns, ``symbol,signal``, one
row per bare symbol, signal a decimal strictly inside (0, 1). fincrypto gets
there in two steps:

* ``compose_score`` — blend the feature pack into one raw score per symbol.
  Recipe: ``momentum_30d - 0.5 * volatility_30d`` (risk-adjusted momentum;
  missing volatility counts as 0, missing momentum yields no score).
* ``rank_signal`` — rank-normalize raw scores into (0, 1): sort ascending by
  (score, symbol) — the symbol tie-break keeps ranking deterministic — and
  give rank i of n the signal (i + 1) / (n + 1), quantized to six decimal
  places. The rank transform makes signals scale-free and the (0, 1) bound
  holds by construction.

Everything is Decimal; the output bytes are a pure function of the input.
"""
from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from pathlib import Path
from typing import Optional, Sequence

from finfacts.model import FinFact

from .features import PREC, QUANTUM

MOMENTUM = "fincrypto:momentum_30d"
VOLATILITY = "fincrypto:volatility_30d"
VOLATILITY_WEIGHT = Decimal("0.5")
HEADER = "symbol,signal"


def feature_map(facts: Sequence[FinFact]) -> dict[str, Decimal]:
    """{concept: decimal value} for one entity's feature facts."""
    return {f.concept: f.decimal for f in facts}


def compose_score(features: dict[str, Decimal]) -> Optional[Decimal]:
    """Blend one symbol's features into a raw score (see module recipe)."""
    mom = features.get(MOMENTUM)
    if mom is None:
        return None
    vol = features.get(VOLATILITY, Decimal(0))
    with localcontext() as ctx:
        ctx.prec = PREC
        return mom - VOLATILITY_WEIGHT * vol


def rank_signal(scores: dict[str, Decimal]) -> dict[str, Decimal]:
    """Rank-normalize {symbol: score} into {symbol: signal in (0, 1)}."""
    ordered = sorted(scores, key=lambda sym: (scores[sym], sym))
    n = len(ordered)
    with localcontext() as ctx:
        ctx.prec = PREC
        return {
            sym: (Decimal(i + 1) / Decimal(n + 1)).quantize(QUANTUM, rounding=ROUND_HALF_EVEN)
            for i, sym in enumerate(ordered)
        }


def write_submission(path, signals: dict[str, Decimal]) -> Path:
    """Write the Numerai Crypto CSV: header ``symbol,signal``, rows sorted by
    symbol, plain decimal strings. Rejects signals outside (0, 1)."""
    lines = [HEADER]
    for sym in sorted(signals):
        sig = signals[sym]
        if not Decimal(0) < sig < Decimal(1):
            raise ValueError(f"signal out of (0, 1) for {sym}: {sig}")
        lines.append(f"{sym},{format(sig, 'f')}")
    p = Path(path)
    p.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return p
