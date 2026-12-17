"""fincrypto — FinField p2p crypto facts → Numerai Crypto submissions.

Pipeline: agents scrape CoinGecko into per-day ``finfield:close`` /
``finfield:volume`` observations → observations converge to
``finfield-consensus`` facts through vank voting (crypto prices are
continuous quantities, see ``finknit.vote``) → ``feature_facts`` derives the
momentum/volatility/volume pack (exact Decimal, ``derived_from`` CID chains)
→ ``compose_score`` + ``rank_signal`` + ``write_submission`` produce a
submit-ready ``symbol,signal`` CSV, every signal strictly inside (0, 1).
No floats anywhere; same inputs mint byte-identical outputs on every node.
"""
from .export import compose_score, feature_map, rank_signal, write_submission
from .features import (
    closes,
    feature_facts,
    momentum,
    volatility,
    volume_trend,
    volumes,
)
from .factors import (
    amihud_illiquidity,
    downside_volatility,
    factor_facts,
    ma_gap,
    max_return,
    skew,
)
from .itas import (
    architecture_ranking,
    candidate,
    cross_validate,
    TARGET_HORIZON_ROUNDS,
    expanding_round_splits,
    from_config,
    fuse,
    gate_verdict,
    pbo,
    round_corr,
    score_rounds,
    search,
    to_config,
)
from .universe import entity_for, load_universe, symbol_of, symbols

__version__ = "0.1.0"

__all__ = [
    "TARGET_HORIZON_ROUNDS",
    "amihud_illiquidity",
    "architecture_ranking",
    "candidate",
    "closes",
    "compose_score",
    "cross_validate",
    "downside_volatility",
    "entity_for",
    "expanding_round_splits",
    "factor_facts",
    "feature_facts",
    "feature_map",
    "from_config",
    "fuse",
    "gate_verdict",
    "load_universe",
    "ma_gap",
    "max_return",
    "momentum",
    "pbo",
    "rank_signal",
    "round_corr",
    "score_rounds",
    "search",
    "skew",
    "symbol_of",
    "symbols",
    "to_config",
    "volatility",
    "volume_trend",
    "volumes",
    "write_submission",
]
