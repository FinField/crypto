# fincrypto

FinField p2p crypto facts → Numerai **Crypto** tournament submissions.

- **Universe bridge** — Numerai keys on the bare symbol (BTC, ETH, …); FinField keys on
  the composite ticker (`BTC CRYPTO`). `symbols` / `entity_for` / `symbol_of` translate
  losslessly; `load_universe` reads a user CSV for the long tail.
- **Features** — 7/30/90-day momentum, 30-day return volatility, 30-day volume trend from
  per-day `finfield:close` / `finfield:volume` facts. Exact Decimal only (crypto trades
  365 days a year, so windows count calendar rows); every feature is a scale-6 `pure`
  fact whose `derived_from` lists the CIDs of exactly the inputs it was computed from.
- **Submission** — `compose_score` (momentum_30d − 0.5 · volatility_30d) →
  `rank_signal` (rank-normalized into (0, 1)) → `write_submission`
  (`symbol,signal` CSV, rows sorted, plain decimal strings, byte-deterministic).

Crypto prices are continuous, venue-dependent quantities: honest nodes legitimately
observe different numbers. Observations therefore converge through
[vank](https://github.com/Knitweb/vank) weighted-median voting
(`finknit.vote.float_consensus`), never float equality — feed fincrypto the resulting
`finfield-consensus` facts.

```bash
pip install "fincrypto @ git+https://github.com/FinField/crypto"
```

End-to-end (scrape → consensus → features → submission):

```python
from fincrypto import (entity_for, symbols, feature_facts, feature_map,
                       compose_score, rank_signal, write_submission)

# consensus_facts: {symbol: [FinFact, ...]} — per-day finfield-consensus close
# facts, produced upstream by finknit.vote.float_consensus over the observation
# facts that finagents' CoinGecko scraper knits into the field.
scores = {}
for sym in symbols():
    entity = entity_for(sym)                           # 'BTC' -> ticker 'BTC CRYPTO'
    facts = consensus_facts[sym]
    feats = feature_facts(entity.entity_id, facts, asof_day="2026-07-05")
    score = compose_score(feature_map(feats))
    if score is not None:
        scores[sym] = score

write_submission("submission.csv", rank_signal(scores))
# symbol,signal — sorted rows, every signal strictly inside (0, 1)
```

## Live example: CoinGecko to submission in one command

`examples/live_to_submission.py` runs the whole chain against the real
(free, keyless) CoinGecko API — one request per coin, cache-friendly:

```bash
python examples/live_to_submission.py --out submission.csv --cache /tmp/cg-cache
# BTC: 200 facts, score 0.0438465
# ...
# wrote submission.csv with 20 symbols
```

Repeat runs with `--cache` are offline and byte-identical. On the p2p field
the same observation facts are knit by many nodes and the canonical series
comes from vank consensus (`finknit.vote.float_consensus`); this example is
one node's view.

Part of the [FinField](https://github.com/FinField) field: [facts](https://github.com/FinField/facts) ·
[scrapers](https://github.com/FinField/scrapers) · [knit](https://github.com/FinField/knit) ·
[agents](https://github.com/FinField/agents) · [signals](https://github.com/FinField/signals)

## Extended factor zoo — the edge features

`fincrypto.factors` adds the cross-sectional factors that carry real edge in crypto,
all from the same per-day `finfield:close` / `finfield:volume` facts, exact-Decimal,
mintable via `factor_facts` (scale-6 `pure`, `derived_from` CID chains):

| factor | concept | why it has edge |
|---|---|---|
| multi-horizon momentum | `fincrypto:momentum_14d` / `_180d` | short + long trend |
| multi-horizon volatility | `fincrypto:volatility_7d` / `_90d` | risk normalization |
| downside volatility | `fincrypto:downside_vol_30d` | semideviation / crash risk |
| lottery (MAX) | `fincrypto:max_return_14d` | high-max coins under-perform |
| moving-average gap | `fincrypto:ma_gap_30` / `_90` | trend / distance from MA |
| return skewness | `fincrypto:skew_30d` | skew premium |
| short volume trend | `fincrypto:volume_trend_7d` | flow acceleration |
| Amihud illiquidity | `fincrypto:amihud_illiq_30d` | illiquidity premium from close×volume |

```python
from fincrypto import factor_facts
feats = factor_facts(entity.entity_id, consensus_facts[sym], asof_day="2026-07-05")
```

The standard `feature_facts` pack is unchanged and byte-stable; `factor_facts` is
purely additive. Amihud is reported ×1e9 so it survives scale-6; rank (all Numerai
submits) is invariant to any positive scaling.

## Architecture search — which factors, at what weight, and does it survive?

`compose_score` fixes a recipe *and* a weight — `momentum_30d - 0.5 * volatility_30d` —
while the zoo above mints eleven more factors. Which subset, in which direction, at what
relative weight, is an *architecture*, and `fincrypto.itas` searches it rather than
guessing, following [Archon](https://arxiv.org/abs/2409.15254): declare the architecture
as a config, search the space against a held-out objective, gate the winner on a
falsifiable test.

| Archon component | here |
|---|---|
| generator | one factor + sign → a candidate ranking (`candidate`) |
| fuser | mean rank across candidates (`fuse`) — rank space, since only order is scored |
| ranker | `rank_signal`, unchanged |
| critic | per-round rank correlation with the target (`round_corr`) |
| verifier | expanding round splits that never train on a round they score, embargoed by the 30-round target horizon (`expanding_round_splits`) |
| unit test | probability of backtest overfitting, CSCV (`pbo`) |

**The `0.5` becomes searchable.** Greedy selection runs *with replacement*, so picking
momentum twice against volatility once expresses a 2:1 weight without fitting a
coefficient. On a synthetic target that really is `momentum × 2 − volatility`, the search
recovers exactly that ratio:

```
weight recovery — target is momentum x2 minus volatility
  architecture   ['momentum_30d +1', 'volatility_30d -1', 'momentum_30d +1']
  momentum only  +0.8687
  1:1 blend      +0.9309
  searched       +1.0000
```

Ratios of small integers are all the resolution a signal this noisy supports; fitting a
continuous weight on crypto cross sections is fitting the sample.

**Read PBO before shipping.** Crypto sharpens this: rounds arrive daily, the cross
section is a few hundred symbols, and the venue history is short — more chances to win on
noise, less data to expose it. `examples/architecture_search.py` shows both outcomes on
worlds where the right answer is known in advance:

```
signal world — factor_0 predicts the target
  in-sample      +0.2983
  out-of-sample  +0.2917   (per fold +0.2757 .. +0.3106)
  PBO            0.000   SHIP

null world — nothing predicts anything
  in-sample      +0.0730
  out-of-sample  -0.0396   (per fold -0.0872 .. -0.0087)
  PBO            0.657   DO NOT SHIP
```

The null world still hands you a positive in-sample score off a 20-architecture sweep.
That number is precisely what the gate is for. A gate that cannot be computed (`pbo`
returns `None`) reads as DO NOT SHIP (`gate_verdict`).

**Embargo the folds.** Numerai Crypto's target is the token's return over the next 30
days and rounds are daily, so adjacent rounds share most of their target window. Ordering
the folds is not enough: `cross_validate` drops `TARGET_HORIZON_ROUNDS` (30) rounds from
the end of every training block before scoring the next one, and skips any fold left with
no training rounds. The synthetic example passes `embargo=0` only because its rounds draw independent
targets; on sampled rounds, scale the embargo to the sampling stride.

```python
from fincrypto import search, cross_validate, pbo, to_config

pool = [(f"fincrypto:{f}", s) for f in ("momentum_14d", "ma_gap_90", "amihud_illiq_30d")
        for s in (1, -1)]
arch = search(pool, panels, targets, train_rounds)  # panels: {round: {symbol: {concept: Decimal}}}
folds = cross_validate(pool, panels, targets)       # searched per fold, 30-round embargo, scored on unseen rounds
json.dump(to_config(arch), open("architecture.json", "w"))  # commit next to the submission
```

Everything stays Decimal, so a chosen architecture reproduces to the byte and the signals
it mints keep stable CIDs; only `pbo` uses float, needing a logit and never becoming a fact.
