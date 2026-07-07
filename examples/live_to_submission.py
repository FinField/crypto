"""Live CoinGecko -> FinField facts -> Numerai Crypto submission.

The full fincrypto chain against the real (free, keyless) CoinGecko API:

    CoinGeckoSource.fetch          # daily close/volume as scaled-int facts
      -> feature_facts             # momentum/volatility/volume-trend, exact math
      -> compose_score/rank_signal # cross-sectional rank into (0,1)
      -> submission.csv            # symbol,signal

On the p2p field the same observation facts are knit by many nodes and the
canonical series comes from vank consensus (finknit.vote.float_consensus);
this example runs single-observer, so its facts are exactly one node's view.

Usage:

    python examples/live_to_submission.py --out submission.csv [--days 120]
    python examples/live_to_submission.py --symbols BTC,ETH,SOL --cache /tmp/cg-cache

Network: one request per coin (respect CoinGecko's free-tier limits; the
built-in universe is 20 coins). With --cache repeat runs are offline.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

for sibling in ("facts", "scrapers"):  # sibling-checkout fallback; harmless when pip-installed
    p = Path(__file__).resolve().parents[2] / sibling / "src"
    if p.is_dir():
        sys.path.insert(0, str(p))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finscrapers.coingecko import CoinGeckoSource
from fincrypto import (compose_score, entity_for, feature_facts, feature_map,
                       rank_signal, symbols, write_submission)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="submission.csv", type=Path)
    ap.add_argument("--days", type=int, default=120, help="history window to fetch")
    ap.add_argument("--symbols", help="comma-separated subset (default: built-in universe)")
    ap.add_argument("--cache", type=Path, help="cache dir; repeat runs become offline")
    ap.add_argument("--asof", help="ISO date for point-in-time features (default: latest)")
    args = ap.parse_args()

    universe = args.symbols.split(",") if args.symbols else symbols()
    source = CoinGeckoSource(cache_dir=args.cache, days=args.days)
    scores = {}
    for sym in universe:
        entity = entity_for(sym)
        fs = source.fetch(entity)
        if fs is None:
            print(f"{sym}: no data (rate limit? unknown id?)", file=sys.stderr)
            continue
        asof = args.asof or max(f.period.end for f in fs.facts)
        feats = feature_facts(entity.entity_id, fs.facts, asof_day=asof)
        score = compose_score(feature_map(feats))
        if score is not None:
            scores[sym] = score
        print(f"{sym}: {len(fs.facts)} facts, score {'none' if score is None else score}",
              file=sys.stderr)

    if not scores:
        print("no scores — nothing fetched", file=sys.stderr)
        return 1
    write_submission(args.out, rank_signal(scores))
    print(f"wrote {args.out} with {len(scores)} symbols", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
