"""Submission export: score recipe, rank bounds, byte determinism, symbol bridge."""
from datetime import date, timedelta
from decimal import Decimal

import pytest

from finfacts.model import Entity, FinFact, Period, Source, to_scaled

from fincrypto.export import compose_score, feature_map, rank_signal, write_submission
from fincrypto.features import feature_facts
from fincrypto.universe import entity_for, load_universe, symbol_of, symbols


def day(i: int) -> str:
    return (date(2026, 1, 1) + timedelta(days=i)).isoformat()


def series(symbol: str, close_strs: list) -> list:
    eid = f"ticker:{symbol} CRYPTO"
    src = Source(kind="finfield-consensus", ref="test")
    facts = []
    for i, c in enumerate(close_strs):
        v, s = to_scaled(c)
        facts.append(FinFact(entity_id=eid, concept="finfield:close", value=v,
                             scale=s, unit="USD", period=Period(end=day(i)), source=src))
    return facts


# 31 daily closes each: BTC up, ETH flat, SOL down
FACTS = {
    "BTC": series("BTC", ["100"] * 30 + ["125"]),
    "ETH": series("ETH", ["100"] * 31),
    "SOL": series("SOL", ["100"] * 30 + ["80"]),
}


def test_compose_score_recipe():
    feats = {"fincrypto:momentum_30d": Decimal("0.2"),
             "fincrypto:volatility_30d": Decimal("0.1")}
    assert compose_score(feats) == Decimal("0.15")
    assert compose_score({"fincrypto:momentum_30d": Decimal("0.2")}) == Decimal("0.2")
    assert compose_score({"fincrypto:volatility_30d": Decimal("0.1")}) is None


def test_rank_signal_values_and_bounds():
    sig = rank_signal({"BTC": Decimal("0.3"), "ETH": Decimal("-0.1"), "SOL": Decimal("0.1")})
    assert sig == {"ETH": Decimal("0.25"), "SOL": Decimal("0.5"), "BTC": Decimal("0.75")}
    for s in sig.values():
        assert Decimal(0) < s < Decimal(1)


def test_rank_signal_tie_breaks_on_symbol():
    sig = rank_signal({"B": Decimal(0), "A": Decimal(0)})
    assert sig["A"] < sig["B"]


def test_write_submission_bytes(tmp_path):
    path = write_submission(tmp_path / "sub.csv", {
        "ETH": Decimal("0.250000"), "BTC": Decimal("0.750000"), "SOL": Decimal("0.500000")})
    assert path.read_bytes() == b"symbol,signal\nBTC,0.750000\nETH,0.250000\nSOL,0.500000\n"


def test_write_submission_rejects_out_of_range(tmp_path):
    for bad in (Decimal(0), Decimal(1), Decimal("-0.1"), Decimal("1.5")):
        with pytest.raises(ValueError):
            write_submission(tmp_path / "bad.csv", {"BTC": bad})


def run_pipeline(tmp_path, name):
    scores = {}
    for sym, facts in FACTS.items():
        feats = feature_facts(entity_for(sym).entity_id, facts, day(30))
        score = compose_score(feature_map(feats))
        assert score is not None
        scores[sym] = score
    return write_submission(tmp_path / name, rank_signal(scores)).read_bytes()


def test_end_to_end_deterministic(tmp_path):
    first = run_pipeline(tmp_path, "a.csv")
    second = run_pipeline(tmp_path, "b.csv")
    assert first == second
    # SOL falls, ETH is flat, BTC rises -> ranks 0.25 / 0.5 / 0.75
    assert first == b"symbol,signal\nBTC,0.750000\nETH,0.500000\nSOL,0.250000\n"
    for line in first.decode().splitlines()[1:]:
        assert Decimal(0) < Decimal(line.split(",")[1]) < Decimal(1)


def test_symbol_mapping_round_trips():
    assert entity_for("btc") == Entity(ticker="BTC CRYPTO", asset="crypto")
    assert entity_for("BTC").entity_id == "ticker:BTC CRYPTO"
    assert symbol_of(entity_for("BTC")) == "BTC"
    assert symbol_of("ticker:ETH CRYPTO") == "ETH"
    with pytest.raises(ValueError):
        symbol_of("ticker:AAPL US")


def test_builtin_symbols_sorted_and_covered():
    syms = symbols()
    assert syms == sorted(syms)
    assert {"BTC", "ETH", "SOL"} <= set(syms)


def test_load_universe(tmp_path):
    csv = tmp_path / "universe.csv"
    csv.write_text("symbol,name\nbtc,Bitcoin\nETH,Ether\nbtc,Bitcoin again\n", "utf-8")
    assert load_universe(csv) == ["BTC", "ETH"]
