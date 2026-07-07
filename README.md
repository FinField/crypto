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
