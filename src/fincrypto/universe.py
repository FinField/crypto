"""Numerai Crypto universe helpers.

Numerai's crypto tournament keys everything on the bare symbol (BTC, ETH, …)
while FinField keys crypto entities on the composite ticker "BTC CRYPTO".
This module is the deterministic bridge between the two.

Builtin coverage mirrors ``finscrapers.coingecko.BUILTIN_IDS`` — the liquid
core the CoinGecko adapter scrapes out of the box. A user-supplied symbol CSV
(``load_universe``) extends coverage to the long tail.
"""
from __future__ import annotations

from pathlib import Path
from typing import Union

from finfacts.model import Entity
from finscrapers.coingecko import BUILTIN_IDS


def symbols() -> list[str]:
    """Bare symbols of the builtin coverage, sorted."""
    return sorted(BUILTIN_IDS)


def entity_for(symbol: str) -> Entity:
    """FinField entity for a bare Numerai symbol ('BTC' -> ticker 'BTC CRYPTO')."""
    return Entity(ticker=f"{symbol.strip().upper()} CRYPTO", asset="crypto")


def symbol_of(entity_or_id: Union[Entity, str]) -> str:
    """Bare symbol from an Entity or entity id ('ticker:BTC CRYPTO' -> 'BTC')."""
    eid = entity_or_id.entity_id if isinstance(entity_or_id, Entity) else entity_or_id
    parts = eid.removeprefix("ticker:").split()
    if len(parts) != 2 or parts[1] != "CRYPTO":
        raise ValueError(f"not a crypto entity: {entity_or_id!r}")
    return parts[0].upper()


def load_universe(path) -> list[str]:
    """Sorted unique symbols from a user CSV.

    One symbol per row, first column; an optional header row saying 'symbol'
    is skipped; extra columns are ignored.
    """
    rows = [ln for ln in Path(path).read_text("utf-8").splitlines() if ln.strip()]
    out = set()
    for i, row in enumerate(rows):
        sym = row.split(",")[0].strip().upper()
        if not sym or (i == 0 and sym == "SYMBOL"):
            continue
        out.add(sym)
    return sorted(out)
