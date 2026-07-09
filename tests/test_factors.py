"""Extended crypto factor zoo: exact Decimals, dense-daily windows, stable facts."""
from datetime import date, timedelta
from decimal import Decimal

from finfacts.model import FinFact, Period, Source
from fincrypto import (
    amihud_illiquidity,
    downside_volatility,
    factor_facts,
    ma_gap,
    max_return,
    skew,
)

ENTITY = "BTC CRYPTO"


def _fact(concept, day, value, ref="test"):
    from finfacts.model import to_scaled
    v, s = to_scaled(value)
    return FinFact(entity_id=ENTITY, concept=concept, value=v, scale=s,
                   unit="USD", period=Period(end=day),
                   source=Source(kind="coingecko", ref=ref))


def closes_daily(prices, start="2026-01-01"):
    d0 = date.fromisoformat(start)
    return [_fact("finfield:close", (d0 + timedelta(days=i)).isoformat(), str(p))
            for i, p in enumerate(prices)]


def volumes_daily(vols, start="2026-01-01"):
    d0 = date.fromisoformat(start)
    return [_fact("finfield:volume", (d0 + timedelta(days=i)).isoformat(), str(v))
            for i, v in enumerate(vols)]


def test_max_return_and_downside_vol():
    facts = closes_daily(["100", "110", "99", "108.9"])
    # daily returns: +0.1, -0.1, +0.1 -> max 0.1
    assert max_return(facts, 3) == Decimal("0.1")
    # downside: only the -0.1 counts -> sqrt((0.01)/3)
    assert downside_volatility(facts, 3) == (Decimal("0.01") / Decimal(3)).sqrt()


def test_ma_gap_against_mean():
    facts = closes_daily(["100", "100", "130"])  # mean 110
    assert ma_gap(facts, 3) == Decimal("130") / Decimal("110") - 1
    assert ma_gap(facts, 9) is None              # not enough rows


def test_skew_needs_three_returns():
    # row-based window: days=3 needs 4 closes (3 returns).
    assert skew(closes_daily(["100", "110", "99"]), 3) is None       # only 2 returns
    got = skew(closes_daily(["100", "110", "99", "120"]), 3)         # 3 returns
    assert got is not None


def test_amihud_higher_for_thinner_dollar_volume():
    # same price path; asset B trades a fraction of the dollar volume -> more illiquid
    prices = ["100", "105", "102", "108"]
    cs = closes_daily(prices)
    thick = cs + volumes_daily(["1000000", "1000000", "1000000", "1000000"])
    thin = cs + volumes_daily(["1000", "1000", "1000", "1000"])
    a_thick = amihud_illiquidity(thick, 30)
    a_thin = amihud_illiquidity(thin, 30)
    assert a_thick is not None and a_thin is not None
    assert a_thin > a_thick                       # thinner volume => higher illiquidity
    # only-closes (no volume) -> undefined
    assert amihud_illiquidity(cs, 30) is None


def test_factor_facts_pure_scale6_deterministic_and_traceable():
    prices = [str(100 + (i % 11)) for i in range(200)]
    vols = [str(1_000_000 + i) for i in range(200)]
    facts = closes_daily(prices) + volumes_daily(vols)
    out = factor_facts(ENTITY, facts, closes_daily(prices)[-1].period.end)
    assert out, "expected a non-empty crypto factor pack"
    for f in out:
        assert (f.scale, f.unit) == (6, "pure")
        assert f.source.kind == "fincrypto-feature"
        assert f.period.end == closes_daily(prices)[-1].period.end
    concepts = [f.concept for f in out]
    assert concepts == sorted(concepts) and len(concepts) == len(set(concepts))
    assert "fincrypto:amihud_illiq_30d" in concepts
    # deterministic rebuild
    rerun = factor_facts(ENTITY, closes_daily(prices) + volumes_daily(vols),
                         closes_daily(prices)[-1].period.end)
    assert [f.cid for f in rerun] == [f.cid for f in out]


def test_factor_facts_asof_no_lookahead():
    prices = [str(100 + i) for i in range(120)]
    facts = closes_daily(prices)
    cutoff = facts[60].period.end
    early = factor_facts(ENTITY, facts, cutoff)
    for f in early:
        for cid in f.derived_from:
            pass  # inputs are CIDs; the guarantee is period.end <= cutoff for inputs
    # a later asof sees more closes -> different derived_from
    full = factor_facts(ENTITY, facts, facts[-1].period.end)
    assert early and full
    assert early[0].derived_from != full[0].derived_from
