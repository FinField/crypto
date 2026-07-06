"""Feature math on synthetic daily crypto series — exact expectations, offline."""
from datetime import date, timedelta
from decimal import Decimal

from finfacts.model import FinFact, Period, Source, to_scaled

from fincrypto.features import closes, feature_facts, momentum, volatility, volume_trend

CONSENSUS = "finfield-consensus"


def day(i: int) -> str:
    return (date(2026, 1, 1) + timedelta(days=i)).isoformat()


def series(symbol: str, close_strs: list, volume_strs: list = None,
           kind: str = CONSENSUS) -> list:
    """Per-day close (and optional volume) FinFacts for one crypto entity."""
    eid = f"ticker:{symbol} CRYPTO"
    src = Source(kind=kind, ref="test")
    facts = []
    for i, c in enumerate(close_strs):
        v, s = to_scaled(c)
        facts.append(FinFact(entity_id=eid, concept="finfield:close", value=v,
                             scale=s, unit="USD", period=Period(end=day(i)), source=src))
        if volume_strs is not None:
            v2, s2 = to_scaled(volume_strs[i])
            facts.append(FinFact(entity_id=eid, concept="finfield:volume", value=v2,
                                 scale=s2, unit="USD", period=Period(end=day(i)), source=src))
    return facts


# 100 days: flat 100, jump to 125 on the last day; volume steps 1000 -> 1500
# for the trailing 30 days.
BTC = series("BTC", ["100"] * 99 + ["125"],
             ["1000"] * 70 + ["1500"] * 30)


def test_momentum_exact():
    for days in (7, 30, 90):
        assert momentum(BTC, days) == Decimal("0.25")


def test_momentum_needs_days_plus_one():
    short = series("ETH", ["100"] * 89 + ["125"])  # 90 points: one short for 90d
    assert momentum(short, 90) is None
    assert momentum(short, 89) == Decimal("0.25")


def test_volatility_zero_when_flat():
    flat = series("ETH", ["100"] * 31)
    assert volatility(flat, 30) == Decimal(0)


def test_volatility_known_value():
    # 30 returns: one 0.25, the rest 0 -> stdev = sqrt(29)/120 = 0.0448763…
    vol = volatility(BTC, 30)
    assert vol.quantize(Decimal("0.000001")) == Decimal("0.044876")


def test_volume_trend_exact():
    assert volume_trend(BTC, 30) == Decimal("1.5")
    assert volume_trend(BTC, 40) == Decimal("1.375")  # (10*1000+30*1500)/40 over flat 1000


def test_volume_trend_needs_two_windows():
    assert volume_trend(series("SOL", ["1"] * 59, ["10"] * 59), 30) is None


def test_series_prefers_consensus_then_cid():
    obs = series("SOL", ["100"], kind="coingecko-market")
    cons = series("SOL", ["110"], kind=CONSENSUS)
    picked = closes(obs + cons)
    assert len(picked) == 1
    assert picked[0].decimal == Decimal("110")


def test_feature_facts_pack():
    eid = "ticker:BTC CRYPTO"
    asof = day(99)
    feats = {f.concept: f for f in feature_facts(eid, BTC, asof)}
    assert sorted(feats) == [
        "fincrypto:momentum_30d", "fincrypto:momentum_7d", "fincrypto:momentum_90d",
        "fincrypto:volatility_30d", "fincrypto:volume_trend_30d",
    ]
    assert feats["fincrypto:momentum_7d"].value == 250000
    assert feats["fincrypto:momentum_30d"].value == 250000
    assert feats["fincrypto:momentum_90d"].value == 250000
    assert feats["fincrypto:volatility_30d"].value == 44876
    assert feats["fincrypto:volume_trend_30d"].value == 1500000
    input_cids = {f.cid for f in BTC}
    for f in feats.values():
        assert f.scale == 6 and f.unit == "pure"
        assert f.source.kind == "fincrypto-feature"
        assert f.period.end == asof
        assert f.derived_from and set(f.derived_from) <= input_cids


def test_feature_facts_asof_excludes_future():
    eid = "ticker:BTC CRYPTO"
    feats = {f.concept: f for f in feature_facts(eid, BTC, day(98))}
    # the 125 close on day 99 is in the future of this asof
    assert feats["fincrypto:momentum_7d"].value == 0
    future_cid = [f for f in BTC if f.period.end == day(99)][0].cid
    for f in feats.values():
        assert future_cid not in f.derived_from


def test_feature_facts_ignores_other_entities():
    eth = series("ETH", ["1"] * 100)
    feats = feature_facts("ticker:BTC CRYPTO", BTC + eth, day(99))
    eth_cids = {f.cid for f in eth}
    for f in feats:
        assert not set(f.derived_from) & eth_cids


def test_feature_cids_deterministic():
    a = [f.cid for f in feature_facts("ticker:BTC CRYPTO", BTC, day(99))]
    b = [f.cid for f in feature_facts("ticker:BTC CRYPTO", list(reversed(BTC)), day(99))]
    assert a == b
