"""Inference-Time Architecture Search for Crypto scoring architectures.

:func:`fincrypto.export.compose_score` hard-codes both a recipe and a weight —
``momentum_30d - 0.5 * volatility_30d`` — while :mod:`fincrypto.factors` mints
eleven more factors nobody chose between. Which subset, in which direction, at
what relative weight, is an *architecture*, and this module searches it instead
of guessing, following Archon (arXiv:2409.15254): declare the architecture as a
config, search the space against a held-out objective, gate the winner on a
falsifiable test.

The component mapping, Archon term on the left:

===============  =========================================================
generator        one factor concept + sign, producing a candidate ranking
fuser            :func:`fuse` — mean rank across candidates (rank space,
                 because the tournament scores cross-sectional order only)
ranker           :func:`fincrypto.export.rank_signal`, unchanged
critic           :func:`round_corr` — rank correlation with the round target
verifier         :func:`expanding_round_splits` — forward-only splits that
                 never train on a round at or after the one they score, nor
                 on one whose target window overlaps it (the embargo)
unit test        :func:`pbo` — probability of backtest overfitting (CSCV);
                 an architecture that fails the gate does not ship
===============  =========================================================

That fixed ``0.5`` is not lost in translation: greedy selection runs *with
replacement*, so picking momentum twice against volatility once expresses a 2:1
weight without ever fitting one. Weights the search can reach are ratios of
small integers, which is all the resolution a signal this noisy supports —
fitting a continuous weight on crypto cross sections is fitting the sample.

Crypto sharpens the case for the gate rather than softening it. Rounds arrive
daily instead of weekly, the cross section is a few hundred symbols rather than
a few thousand, and the venue history is short — so a sweep has more chances to
win on noise and less data to expose it. Read :func:`pbo` before shipping.

Exactness boundary: scores, fusion and correlations stay Decimal at
``fincrypto.features.PREC``, so a chosen architecture reproduces byte-identically
and the signals it mints keep stable CIDs. :func:`pbo` alone uses float — it
needs a logit, it is a search-time diagnostic, and nothing it returns is ever
minted as a fact.
"""
from __future__ import annotations

import itertools
import math
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from typing import Iterable, Optional, Sequence

from .features import PREC, QUANTUM

# A panel is one round: {symbol: {concept: Decimal}}. A target map is
# {symbol: Decimal} for the same round. Rounds are keyed by an ordered label
# (an ISO day, matching Numerai Crypto's daily rounds).
Panel = dict[str, dict[str, Decimal]]
Targets = dict[str, Decimal]

# How many rounds one round's target spans. Numerai Crypto has a single target,
# "the returns of the token after 30 days" (docs.numer.ai/numerai-crypto/data),
# and rounds are daily, so a round's target window overlaps those of the next
# 29 rounds. Splits must leave at least that many rounds between the last one
# trained on and the first one scored; the default embargo leaves 30, one to
# spare for the publication lag.
TARGET_HORIZON_ROUNDS = 30


def candidate(panel: Panel, concept: str, sign: int) -> dict[str, Decimal]:
    """One generator's ranking: symbols ranked on ``sign * panel[concept]``.

    Symbols missing the concept are dropped rather than defaulted, so a factor
    is never credited for coverage it does not have — coverage varies a lot in
    crypto, where a listing may be weeks old. Ranks land in (0,1) quantized to
    six places, as :func:`fincrypto.export.rank_signal` produces them, but
    **tied values share the average rank** instead of being split on symbol.

    Splitting them is what the submission path does, and has to: a CSV needs a
    total order. Inside the search it is poison, because it writes alphabetical
    symbol order into the signal where the critic cannot tell it apart from
    information. The clearest symptom is a factor paired with its own inverse,
    which should fuse to a flat line carrying nothing and instead scored a
    *perfect* correlation on real Numerai Crypto data — both halves smuggled
    the same symbol order through the fusion. Break ties once, at submission,
    and never before.
    """
    raw = {
        symbol: features[concept] * sign
        for symbol, features in panel.items()
        if concept in features
    }
    return {
        symbol: rank.quantize(QUANTUM, rounding=ROUND_HALF_EVEN)
        for symbol, rank in _average_ranks(raw).items()
    }


def fuse(rankings: Sequence[dict[str, Decimal]]) -> dict[str, Decimal]:
    """Archon's fuser in rank space: mean rank over the candidate rankings.

    A symbol absent from a ranking scores a neutral ``1/2`` there, so partial
    coverage neither rewards nor punishes it. Returns the fused score per
    symbol; rank it with :func:`fincrypto.export.rank_signal` to submit.
    Empty input gives an empty result.
    """
    if not rankings:
        return {}
    symbols = sorted({s for r in rankings for s in r})
    half = Decimal(1) / Decimal(2)
    n = Decimal(len(rankings))
    with localcontext() as ctx:
        ctx.prec = PREC
        return {
            symbol: sum((r.get(symbol, half) for r in rankings), Decimal(0)) / n
            for symbol in symbols
        }


def architecture_ranking(
    panel: Panel, arch: Sequence[tuple[str, int]]
) -> dict[str, Decimal]:
    """Run a whole architecture over one round: generators, then the fuser.

    ``arch`` is the generator list — ``(concept, sign)`` pairs, repeats allowed,
    a repeat being how the search expresses a weight. Order does not change the
    result; the fuser is a mean.
    """
    return fuse([candidate(panel, concept, sign) for concept, sign in arch])


def _average_ranks(values: dict[str, Decimal]) -> dict[str, Decimal]:
    """Ranks in (0,1) where equal values share the mean of the ranks they span.

    Standard rank-with-ties. The property that matters here is what it does to a
    signal with no dispersion: every entry gets the same rank, so the variance
    downstream is zero and :func:`round_corr` correctly reports None. Assigning
    distinct ranks to tied values would instead hand back whatever order the
    symbols happen to sort in.
    """
    keys = sorted(values, key=lambda k: (values[k], k))
    n = len(keys)
    out: dict[str, Decimal] = {}
    with localcontext() as ctx:
        ctx.prec = PREC
        start = 0
        while start < n:
            stop = start
            while stop + 1 < n and values[keys[stop + 1]] == values[keys[start]]:
                stop += 1
            shared = (Decimal(start + 1) + Decimal(stop + 1)) / Decimal(2) / Decimal(n + 1)
            for i in range(start, stop + 1):
                out[keys[i]] = shared
            start = stop + 1
    return out


def round_corr(signal: dict[str, Decimal], targets: Targets) -> Optional[Decimal]:
    """The critic: rank correlation between a signal and the round's target.

    Both sides are rank-transformed and then correlated (Spearman as Pearson on
    ranks), which is what the tournament's correlation rewards and which no
    monotone rescaling of the signal can move. Scored on the symbols present in
    both. None when fewer than three overlap or either side has no dispersion —
    and dispersion is judged after tie-aware ranking, so a flat signal reads as
    the nothing it is instead of borrowing an order from the symbol names.
    """
    shared = sorted(set(signal) & set(targets))
    if len(shared) < 3:
        return None
    x = _average_ranks({s: signal[s] for s in shared})
    y = _average_ranks({s: targets[s] for s in shared})
    with localcontext() as ctx:
        ctx.prec = PREC
        n = Decimal(len(shared))
        mx = sum((x[s] for s in shared), Decimal(0)) / n
        my = sum((y[s] for s in shared), Decimal(0)) / n
        cov = sum(((x[s] - mx) * (y[s] - my) for s in shared), Decimal(0))
        vx = sum(((x[s] - mx) ** 2 for s in shared), Decimal(0))
        vy = sum(((y[s] - my) ** 2 for s in shared), Decimal(0))
        if vx == 0 or vy == 0:
            return None
        return cov / (vx * vy).sqrt()


def expanding_round_splits(
    rounds: Sequence[str], folds: int, embargo: int = TARGET_HORIZON_ROUNDS
) -> list[tuple[list[str], list[str]]]:
    """The verifier: round-wise splits that only ever test forward in time.

    An expanding window — the training block grows, the test block is the next
    slice — because it ends at the size the final model is fitted on, unlike a
    sliding window. Never shuffle rounds here: a shuffle leaks a later cross
    section into training, and crypto's regime shifts make that leak large.

    Ordering alone is not enough. A round's target is a forward return that
    resolves :data:`TARGET_HORIZON_ROUNDS` rounds later, so the last rounds of
    an adjacent training block share most of their target window with the first
    test rounds, and the search is scored partly on returns it trained on.
    ``embargo`` rounds are therefore dropped from the end of every training
    block, leaving that gap before the test block; the test blocks themselves
    are unchanged. A fold whose training block the embargo empties is skipped.
    ``embargo`` counts positions in the sorted round list, so scale it when the
    rounds passed in are a sample rather than consecutive days. ``embargo=0``
    gives the unpurged splits and is only honest when targets do not overlap.

    Returns ``folds`` ``(train, test)`` pairs, or fewer when there are too few
    rounds to cut that many.
    """
    if embargo < 0:
        raise ValueError(f"embargo must be >= 0, got {embargo}")
    ordered = sorted(rounds)
    n = len(ordered)
    if folds < 1 or n < folds + 1:
        return []
    block = n // (folds + 1)
    if block < 1:
        return []
    out = []
    for k in range(1, folds + 1):
        train = ordered[: max(0, block * k - embargo)]
        test = ordered[block * k: block * (k + 1)] if k < folds else ordered[block * k:]
        if train and test:
            out.append((train, test))
    return out


def score_rounds(
    arch: Sequence[tuple[str, int]],
    panels: dict[str, Panel],
    targets: dict[str, Targets],
    rounds: Iterable[str],
) -> list[Decimal]:
    """Per-round correlations for one architecture (unscorable rounds skipped)."""
    out = []
    for label in sorted(rounds):
        panel, target = panels.get(label), targets.get(label)
        if not panel or not target:
            continue
        corr = round_corr(architecture_ranking(panel, arch), target)
        if corr is not None:
            out.append(corr)
    return out


def mean(values: Sequence[Decimal]) -> Optional[Decimal]:
    """Arithmetic mean, None on empty — the aggregate the search maximises."""
    if not values:
        return None
    with localcontext() as ctx:
        ctx.prec = PREC
        return sum(values, Decimal(0)) / Decimal(len(values))


def search(
    generators: Sequence[tuple[str, int]],
    panels: dict[str, Panel],
    targets: dict[str, Targets],
    rounds: Sequence[str],
    size: int = 8,
) -> list[tuple[str, int]]:
    """Greedy ensemble selection with replacement over the generator pool.

    Starts empty and repeatedly appends whichever generator most improves the
    mean round correlation of the fused architecture, up to ``size`` slots,
    stopping early when nothing improves it. Selection with replacement lets a
    strong factor be picked twice, which is how the fuser expresses a weight
    without ever fitting one.

    Not stacking and not fitted weights: on cross sections this noisy both fit
    the validation split. Archon's Bayesian surrogate pays off past roughly
    twenty evaluations, and a pool this small is swept exactly by greedy, so the
    dependency buys nothing yet — reach for one when the space outgrows the
    sweep.

    Pass only training rounds. Ties break on ``(concept, sign)`` so the search
    is deterministic. The bar the first pick must clear is a mean correlation
    above zero, not merely the best of a bad pool: an architecture that is
    anti-correlated with the target on the training rounds is worse than
    submitting nothing, so it is never the seed, and an empty result is an
    honest "this pool has no signal here".
    """
    pool = sorted(set(generators))
    chosen: list[tuple[str, int]] = []
    best = Decimal(0)
    for _ in range(max(0, size)):
        contender, contender_score = None, None
        for generator in pool:
            score = mean(score_rounds(chosen + [generator], panels, targets, rounds))
            if score is None:
                continue
            if contender_score is None or score > contender_score:
                contender, contender_score = generator, score
        if contender is None or contender_score <= best:
            break
        chosen.append(contender)
        best = contender_score
    return chosen


def cross_validate(
    generators: Sequence[tuple[str, int]],
    panels: dict[str, Panel],
    targets: dict[str, Targets],
    folds: int = 4,
    size: int = 8,
    embargo: int = TARGET_HORIZON_ROUNDS,
) -> list[tuple[list[tuple[str, int]], Optional[Decimal]]]:
    """Search on each training block, score the winner on the rounds that follow.

    The honest estimate of what a searched architecture is worth: the search
    never sees the rounds it is judged on, nor — through ``embargo``, see
    :func:`expanding_round_splits` — any round whose target window overlaps
    theirs. A pick that is strong in-sample and weak here is the search fitting
    round noise, which is the failure mode this module exists to catch.
    Architectures that swing wildly between folds are the same tell. Returns one
    ``(architecture, oos_mean)`` per fold the embargo leaves standing.
    """
    out = []
    for train, test in expanding_round_splits(sorted(panels), folds, embargo=embargo):
        arch = search(generators, panels, targets, train, size=size)
        out.append((arch, mean(score_rounds(arch, panels, targets, test)) if arch else None))
    return out


def pbo(performance: Sequence[Sequence[float]], blocks: int = 8) -> Optional[float]:
    """Probability of backtest overfitting (Bailey et al., CSCV).

    ``performance[i][j]`` is architecture ``i``'s score in round ``j``. The
    rounds are cut into ``blocks`` contiguous chunks; for every way of splitting
    the chunks half in-sample and half out, the in-sample winner is looked up in
    the out-of-sample ranking. PBO is how often that winner lands in the bottom
    half out of sample — the rate at which "best on the backtest" means nothing.

    Sweep enough architectures and one tops the backtest on noise alone, so a
    single hold-out cannot tell selection skill from selection luck; this can,
    because it re-runs the selection across every partition. Read it as a gate,
    not a score: high PBO means ship nothing from this sweep. Returns None when
    there are too few architectures or rounds.

    Float, deliberately — it needs a logit and it never becomes a fact.
    """
    rows = [list(map(float, row)) for row in performance]
    if len(rows) < 2 or blocks < 2 or blocks % 2:
        return None
    rounds = len(rows[0])
    if any(len(row) != rounds for row in rows) or rounds < blocks:
        return None

    edges = [round(rounds * k / blocks) for k in range(blocks + 1)]
    chunks = [list(range(edges[k], edges[k + 1])) for k in range(blocks)]
    if any(not chunk for chunk in chunks):
        return None

    logits = []
    for combo in itertools.combinations(range(blocks), blocks // 2):
        ins = [i for k in combo for i in chunks[k]]
        outs = [i for k in range(blocks) if k not in combo for i in chunks[k]]
        best = max(range(len(rows)), key=lambda i: (_slice_mean(rows[i], ins), -i))
        ranked = sorted(range(len(rows)), key=lambda i: (_slice_mean(rows[i], outs), -i))
        # Relative rank of the in-sample winner within the out-of-sample order,
        # mapped into (0,1) and logit-transformed as the paper prescribes.
        omega = (ranked.index(best) + 1) / (len(rows) + 1)
        logits.append(math.log(omega / (1 - omega)))
    if not logits:
        return None
    return sum(1 for lam in logits if lam <= 0) / len(logits)


def _slice_mean(row: Sequence[float], index: Sequence[int]) -> float:
    return sum(row[i] for i in index) / len(index) if index else 0.0


def gate_verdict(gate: Optional[float], threshold: float = 0.2) -> str:
    """Render a :func:`pbo` reading as ``"<value>   SHIP"`` or ``DO NOT SHIP``.

    Fails closed: :func:`pbo` returns None when it cannot judge — too few
    architectures or rounds, or ragged rows because :func:`score_rounds` skipped
    an unscorable round for some architectures and not others — and a sweep the
    gate could not judge does not ship.
    """
    if gate is None:
        return f"{'n/a':<5}   DO NOT SHIP"
    return f"{gate:.3f}   {'SHIP' if gate < threshold else 'DO NOT SHIP'}"


def to_config(arch: Sequence[tuple[str, int]]) -> dict:
    """The architecture as an Archon-style JSON config (layers of components).

    Declarative on purpose: an architecture that lives in a config file can be
    diffed, reviewed, committed next to the submission it produced, and rerun
    to the byte, which a recipe buried in code cannot.
    """
    return {
        "layers": [
            {
                "type": "generator",
                "factors": [{"concept": c, "sign": s} for c, s in arch],
            },
            {"type": "fuser", "method": "rank_mean"},
            {"type": "ranker", "method": "cross_sectional"},
        ]
    }


def from_config(config: dict) -> list[tuple[str, int]]:
    """Inverse of :func:`to_config` — the generator list from a stored config."""
    for layer in config.get("layers", []):
        if layer.get("type") == "generator":
            return [(f["concept"], int(f["sign"])) for f in layer.get("factors", [])]
    return []
