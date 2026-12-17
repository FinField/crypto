"""Search a scoring architecture instead of hard-coding one — and prove the gate works.

``fincrypto.export.compose_score`` fixes both a recipe and a weight:
``momentum_30d - 0.5 * volatility_30d``. ``fincrypto.itas`` searches the factor
zoo for a better arrangement, then refuses to hand it over unless it survives
rounds the search never saw. Three demonstrations on synthetic data, because
only synthetic data lets you know the right answer in advance:

    weight recovery  the target really is momentum against a volatility drag,
                     at a 2:1 ratio -> the search rediscovers 2:1 by picking
                     momentum twice, without ever fitting a coefficient
    signal world     one factor predicts, the rest are noise
                     -> the search isolates it and the gate stays open
    null world       nothing predicts anything at all
                     -> the search still finds an in-sample winner (any search
                        will), out of sample it collapses, and the gate shuts

The null world is the one to watch. A sweep over twenty architectures always
produces a leader; whether the leader means anything is a separate question, and
one a single hold-out cannot answer. PBO can, by re-running the selection across
every way of splitting history in half.

    python examples/architecture_search.py
"""
from __future__ import annotations

import random
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from fincrypto.itas import (  # noqa: E402
    cross_validate,
    gate_verdict,
    mean,
    pbo,
    score_rounds,
    search,
    to_config,
)

MOM = "fincrypto:momentum_30d"
VOL = "fincrypto:volatility_30d"
CONCEPTS = [f"factor_{i}" for i in range(10)]
POOL = [(c, s) for c in CONCEPTS for s in (1, -1)]
ROUNDS, SYMBOLS = 40, 60


def weight_recovery() -> None:
    """The 2:1 blend the fixed 0.5 was standing in for, found by counting slots."""
    panels, targets, n = {}, {}, 24
    for r in range(16):
        label = f"2026-02-{r + 1:02d}"
        panel, target = {}, {}
        for i in range(n):
            momentum, volatility = Decimal(i), Decimal((i * 7) % n)
            panel[f"SYM{i}"] = {MOM: momentum, VOL: volatility}
            target[f"SYM{i}"] = momentum * 2 - volatility
        panels[label], targets[label] = panel, target

    rounds = sorted(panels)
    pool = [(MOM, 1), (MOM, -1), (VOL, 1), (VOL, -1)]
    arch = search(pool, panels, targets, rounds, size=4)

    print("\nweight recovery — target is momentum x2 minus volatility")
    print(f"  architecture   {[f'{c.split(':')[1]} {s:+d}' for c, s in arch]}")
    for label, candidate_arch in (
        ("momentum only", [(MOM, 1)]),
        ("1:1 blend    ", [(MOM, 1), (VOL, -1)]),
        ("searched     ", arch),
    ):
        score = mean(score_rounds(candidate_arch, panels, targets, rounds))
        print(f"  {label}  {float(score):+.4f}")


def world(predictive: bool, seed: int):
    """Panels and targets where ``factor_0`` either carries signal or does not.

    ``noise=3`` against a unit signal is a deliberately poor ratio — roughly
    what crypto cross sections offer, and low enough that a search will happily
    fit noise if nothing stops it.
    """
    rng = random.Random(seed)
    panels, targets = {}, {}
    for r in range(ROUNDS):
        label = f"round{r:03d}"
        panel, target = {}, {}
        for i in range(SYMBOLS):
            symbol = f"SYM{i}"
            latent = rng.gauss(0, 1)
            target[symbol] = _d(latent + rng.gauss(0, 3) if predictive else rng.gauss(0, 1))
            features = {"factor_0": _d(latent) if predictive else _d(rng.gauss(0, 1))}
            for concept in CONCEPTS[1:]:
                features[concept] = _d(rng.gauss(0, 1))
            panel[symbol] = features
        panels[label], targets[label] = panel, target
    return panels, targets


def _d(x: float) -> Decimal:
    return Decimal(str(round(x, 6)))


def report(label: str, predictive: bool, seed: int) -> None:
    panels, targets = world(predictive, seed)
    rounds = sorted(panels)

    chosen = search(POOL, panels, targets, rounds, size=6)
    in_sample = mean(score_rounds(chosen, panels, targets, rounds)) if chosen else None

    # embargo=0 only because these synthetic rounds draw independent targets, so
    # no two target windows overlap. Real rounds keep the default embargo of
    # TARGET_HORIZON_ROUNDS: a 30-day target leaks across adjacent daily rounds.
    folds = cross_validate(POOL, panels, targets, folds=4, size=6, embargo=0)
    out_of_sample = [float(o) for _, o in folds if o is not None]

    # Every single-factor architecture, scored per round: the candidate set the
    # gate is asked about. Sweeping more architectures raises PBO, as it should.
    rows = [[float(x) for x in score_rounds([g], panels, targets, rounds)] for g in POOL]
    gate = pbo(rows, blocks=8)

    print(f"\n{label}")
    print(f"  architecture   {[f'{c} {s:+d}' for c, s in chosen] or 'none — search declined'}")
    print(f"  in-sample      {float(in_sample):+.4f}" if in_sample is not None
          else "  in-sample      n/a")
    if out_of_sample:
        spread = f"{min(out_of_sample):+.4f} .. {max(out_of_sample):+.4f}"
        print(f"  out-of-sample  {sum(out_of_sample) / len(out_of_sample):+.4f}"
              f"   (per fold {spread})")
    print(f"  PBO            {gate_verdict(gate)}")
    if chosen and predictive:
        print(f"  config         {to_config(chosen)['layers'][0]['factors']}")


if __name__ == "__main__":
    weight_recovery()
    print("\nArchitecture search over a 20-generator pool (10 factors x 2 signs).")
    report("signal world — factor_0 predicts the target", predictive=True, seed=7)
    report("null world — nothing predicts anything", predictive=False, seed=11)
    print("\nThe null world still yields a positive in-sample score. That number is"
          "\nthe reason the gate exists: it is selection luck, and PBO prices it.")
