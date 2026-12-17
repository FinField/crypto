"""Architecture search: rank-space fusion, forward-only folds, and the PBO gate.

The tests that matter are the negative ones. A search harness that always
returns an architecture is worthless — the point is that it declines when the
pool is noise, refuses to train on rounds it scores, and reports a high PBO when
a sweep's winner is a coin flip. One test also pins the claim that motivates
this module for crypto specifically: the hard-coded ``0.5`` in ``compose_score``
becomes searchable, expressed as generator multiplicity rather than a fitted
number.
"""
from decimal import Decimal

import pytest

import fincrypto.itas as itas
from fincrypto import (
    TARGET_HORIZON_ROUNDS,
    architecture_ranking,
    candidate,
    cross_validate,
    expanding_round_splits,
    from_config,
    fuse,
    gate_verdict,
    pbo,
    rank_signal,
    round_corr,
    score_rounds,
    search,
    to_config,
)
from fincrypto.itas import mean

MOM = "fincrypto:momentum_30d"
VOL = "fincrypto:volatility_30d"
NOISE = "fincrypto:skew_30d"


def linear_world(n_rounds: int = 12, n_symbols: int = 8):
    """A world where MOM predicts the target exactly and NOISE alternates sign.

    NOISE is not random: it flips direction every round, so it is useless on
    average while being locally perfect — the trap a search run on a single
    split walks straight into.
    """
    panels, targets = {}, {}
    for r in range(n_rounds):
        label = f"2026-01-{r + 1:02d}"
        flip = 1 if r % 2 == 0 else -1
        panels[label] = {
            f"SYM{i}": {
                MOM: Decimal(i),
                VOL: Decimal(n_symbols - i),
                NOISE: Decimal(i * flip),
            }
            for i in range(n_symbols)
        }
        targets[label] = {f"SYM{i}": Decimal(i) for i in range(n_symbols)}
    return panels, targets


def test_candidate_ranks_in_unit_interval_and_respects_sign():
    panel = {
        "AAA": {MOM: Decimal("1")},
        "BBB": {MOM: Decimal("2")},
        "CCC": {MOM: Decimal("3")},
    }
    up = candidate(panel, MOM, 1)
    assert up == {"AAA": Decimal("0.250000"), "BBB": Decimal("0.500000"),
                  "CCC": Decimal("0.750000")}
    assert candidate(panel, MOM, -1) == {"CCC": Decimal("0.250000"),
                                         "BBB": Decimal("0.500000"),
                                         "AAA": Decimal("0.750000")}
    assert all(Decimal(0) < v < Decimal(1) for v in up.values())


def test_candidate_drops_symbols_missing_the_concept():
    panel = {"AAA": {MOM: Decimal("1")}, "BBB": {VOL: Decimal("2")}}
    assert set(candidate(panel, MOM, 1)) == {"AAA"}
    assert candidate(panel, "fincrypto:absent", 1) == {}


def test_ties_share_a_rank_instead_of_borrowing_symbol_order():
    panel = {"AAA": {MOM: Decimal("5")}, "BBB": {MOM: Decimal("5")},
             "CCC": {MOM: Decimal("9")}}
    ranked = candidate(panel, MOM, 1)
    assert ranked["AAA"] == ranked["BBB"]          # tied input, tied output
    assert ranked["CCC"] > ranked["AAA"]
    assert all(Decimal(0) < v < Decimal(1) for v in ranked.values())


def test_a_factor_paired_with_its_own_inverse_carries_nothing():
    """The defect real data exposed: this scored a perfect correlation.

    ``+1`` and ``-1`` on one factor are mirror images, so fusing them is a flat
    line — no ordering, no information. Splitting tied ranks on symbol made both
    halves carry the same alphabetical order, which survived the fusion and read
    to the critic as signal. Greedy then picked exactly this pair
    (``volatility_60d -1`` with ``volatility_60d +1``) as its best architecture
    on live Numerai Crypto training data, scoring +0.31 out of thin air.
    """
    panel = {f"S{i}": {MOM: Decimal(i)} for i in range(6)}
    flat = fuse([candidate(panel, MOM, 1), candidate(panel, MOM, -1)])
    assert len(set(flat.values())) == 1, flat
    target = {f"S{i}": Decimal(i * i) for i in range(6)}
    assert round_corr(flat, target) is None


def test_search_refuses_the_degenerate_pair():
    panels, targets = linear_world()
    # MOM +1 is perfect here, so the mirror pair can only win if the critic is
    # still crediting tie-break order.
    arch = search([(MOM, 1), (MOM, -1)], panels, targets, sorted(panels), size=2)
    assert (MOM, -1) not in arch


def test_fuse_is_a_mean_and_neutralises_missing_coverage():
    a = {"AAA": Decimal("0.25"), "BBB": Decimal("0.75")}
    b = {"AAA": Decimal("0.75"), "BBB": Decimal("0.25")}
    assert fuse([a, b]) == {"AAA": Decimal("0.5"), "BBB": Decimal("0.5")}
    assert fuse([a, {"CCC": Decimal("0.5")}])["CCC"] == Decimal("0.5")
    assert fuse([]) == {}
    assert fuse([a, b]) == fuse([b, a])


def test_round_corr_is_monotone_invariant_and_signed():
    signal = {"AAA": Decimal("1"), "BBB": Decimal("2"), "CCC": Decimal("3")}
    target = {"AAA": Decimal("10"), "BBB": Decimal("20"), "CCC": Decimal("30")}
    assert round_corr(signal, target) == Decimal(1)
    assert round_corr({s: v ** 3 for s, v in signal.items()}, target) == Decimal(1)
    assert round_corr({"AAA": Decimal("3"), "BBB": Decimal("2"), "CCC": Decimal("1")},
                      target) == Decimal(-1)


def test_round_corr_none_when_undecidable():
    target = {"AAA": Decimal("1"), "BBB": Decimal("2"), "CCC": Decimal("3")}
    assert round_corr({"AAA": Decimal("1")}, target) is None
    assert round_corr({}, {}) is None


def test_expanding_splits_never_look_ahead():
    rounds = [f"2026-01-{i:02d}" for i in range(1, 13)]
    splits = expanding_round_splits(rounds, folds=3, embargo=0)
    assert len(splits) == 3
    for train, test in splits:
        assert max(train) < min(test)
    assert [len(train) for train, _ in splits] == [3, 6, 9]
    assert splits[-1][1][-1] == rounds[-1]


def test_embargo_zero_reproduces_the_unpurged_splits():
    rounds = [f"2026-01-{i:02d}" for i in range(1, 13)]
    assert expanding_round_splits(rounds, folds=3, embargo=0) == [
        (rounds[:3], rounds[3:6]),
        (rounds[:6], rounds[6:9]),
        (rounds[:9], rounds[9:]),
    ]


def days(n: int) -> list[str]:
    return [f"r{i:04d}" for i in range(n)]


@pytest.mark.parametrize("embargo", [1, 5, TARGET_HORIZON_ROUNDS])
def test_embargo_leaves_a_gap_between_train_and_test(embargo):
    """No training round may share a target window with a round it is scored on.

    The last training round and the first test round must sit more than
    ``embargo`` positions apart, while the test blocks stay exactly the ones the
    unpurged splits would score.
    """
    rounds = days(200)
    purged = expanding_round_splits(rounds, folds=4, embargo=embargo)
    plain = expanding_round_splits(rounds, folds=4, embargo=0)
    assert purged
    for train, test in purged:
        gap = rounds.index(min(test)) - rounds.index(max(train)) - 1
        assert gap >= embargo
    assert [test for _, test in purged] == [test for _, test in plain][-len(purged):]


def test_default_embargo_is_the_target_horizon():
    assert TARGET_HORIZON_ROUNDS == 30  # 30-day target, daily rounds
    rounds = days(200)
    assert expanding_round_splits(rounds, folds=4) == expanding_round_splits(
        rounds, folds=4, embargo=TARGET_HORIZON_ROUNDS
    )
    for train, test in expanding_round_splits(rounds, folds=4):
        assert rounds.index(min(test)) - rounds.index(max(train)) > TARGET_HORIZON_ROUNDS


def test_embargo_skips_folds_it_empties():
    rounds = days(12)  # block of 3: training blocks of 3, 6, 9 before the embargo
    splits = expanding_round_splits(rounds, folds=3, embargo=4)
    assert [len(train) for train, _ in splits] == [2, 5]
    assert all(train for train, _ in splits)
    assert expanding_round_splits(rounds, folds=3, embargo=9) == []


def test_negative_embargo_is_refused():
    with pytest.raises(ValueError):
        expanding_round_splits(days(12), folds=3, embargo=-1)


def test_expanding_splits_degrade_gracefully():
    assert expanding_round_splits(["a", "b"], folds=5) == []
    assert expanding_round_splits([], folds=1) == []


def test_search_finds_the_predictive_factor_and_rejects_the_inverted_one():
    panels, targets = linear_world()
    rounds = sorted(panels)
    pool = [(MOM, 1), (MOM, -1), (VOL, 1), (VOL, -1)]
    arch = search(pool, panels, targets, rounds, size=3)
    assert arch
    # MOM tracks the target and VOL is its mirror, so either correct direction
    # is a fair pick; the inverted ones never are.
    assert set(arch) <= {(MOM, 1), (VOL, -1)}
    assert mean(score_rounds(arch, panels, targets, rounds)) == Decimal(1)


def test_search_returns_empty_when_no_generator_helps():
    panels, targets = linear_world(n_rounds=4, n_symbols=6)
    assert search([(MOM, -1)], panels, targets, sorted(panels), size=3) == []


def test_search_is_deterministic_and_respects_size():
    panels, targets = linear_world()
    pool = [(MOM, 1), (VOL, -1), (NOISE, 1), (NOISE, -1)]
    first = search(pool, panels, targets, sorted(panels), size=2)
    assert first == search(list(reversed(pool)), panels, targets, sorted(panels), size=2)
    assert len(first) <= 2


def test_multiplicity_expresses_the_weight_compose_score_hard_codes():
    """The searchable replacement for ``momentum - 0.5 * volatility``.

    Targets here are driven by momentum with volatility as a real but weaker
    drag, and momentum and volatility are made independent so no single factor
    can stand in for the pair. A blend must therefore beat momentum alone, and
    the search must reach it by picking momentum more often than volatility —
    a ratio of counts, never a fitted coefficient.
    """
    panels, targets = {}, {}
    n = 24
    for r in range(16):
        label = f"2026-02-{r + 1:02d}"
        panel, target = {}, {}
        for i in range(n):
            # independent by construction: momentum walks i, volatility walks a
            # shifted index, so the two orderings share no useful information
            momentum = Decimal(i)
            volatility = Decimal((i * 7) % n)
            panel[f"SYM{i}"] = {MOM: momentum, VOL: volatility}
            target[f"SYM{i}"] = momentum * 2 - volatility
        panels[label], targets[label] = panel, target

    rounds = sorted(panels)
    pool = [(MOM, 1), (MOM, -1), (VOL, 1), (VOL, -1)]
    arch = search(pool, panels, targets, rounds, size=4)

    momentum_slots = sum(1 for c, s in arch if (c, s) == (MOM, 1))
    volatility_slots = sum(1 for c, s in arch if (c, s) == (VOL, -1))
    assert momentum_slots > volatility_slots >= 1, arch

    blended = mean(score_rounds(arch, panels, targets, rounds))
    momentum_only = mean(score_rounds([(MOM, 1)], panels, targets, rounds))
    assert blended > momentum_only


def test_cross_validate_scores_only_on_unseen_rounds():
    panels, targets = linear_world(n_rounds=12)
    folds = cross_validate([(MOM, 1), (NOISE, 1)], panels, targets, folds=3, size=2, embargo=0)
    assert len(folds) == 3
    for arch, oos in folds:
        assert arch and oos is not None
        assert oos == Decimal(1)  # MOM generalises; the alternating NOISE cannot


@pytest.mark.parametrize("embargo", [None, 0, 4])
def test_cross_validate_searches_only_embargoed_training_blocks(monkeypatch, embargo):
    panels, targets = linear_world(n_rounds=96)  # long enough for the default embargo
    seen = []

    def spy(generators, panels, targets, rounds, size=8):
        seen.append(list(rounds))
        return [(MOM, 1)]

    monkeypatch.setattr(itas, "search", spy)
    kwargs = {} if embargo is None else {"embargo": embargo}
    folds = cross_validate([(MOM, 1)], panels, targets, folds=3, size=2, **kwargs)
    expected = expanding_round_splits(
        sorted(panels), 3, embargo=TARGET_HORIZON_ROUNDS if embargo is None else embargo
    )
    assert seen and seen == [train for train, _ in expected]
    assert len(folds) == len(expected)


def test_cross_validate_default_declines_a_history_shorter_than_the_horizon():
    panels, targets = linear_world(n_rounds=12)
    assert cross_validate([(MOM, 1), (NOISE, 1)], panels, targets, folds=3, size=2) == []


def test_architecture_ranking_composes_into_the_submission_path():
    panels, _ = linear_world(n_rounds=1, n_symbols=4)
    label = sorted(panels)[0]
    ranked = rank_signal(architecture_ranking(panels[label], [(MOM, 1)]))
    assert len(ranked) == 4
    assert all(Decimal(0) < s < Decimal(1) for s in ranked.values())


def test_config_round_trip_is_declarative_and_lossless():
    arch = [(MOM, 1), (VOL, -1), (MOM, 1)]
    config = to_config(arch)
    assert config["layers"][0]["type"] == "generator"
    assert config["layers"][1] == {"type": "fuser", "method": "rank_mean"}
    assert from_config(config) == arch
    assert from_config({}) == []


def test_pbo_is_high_when_each_winner_is_tuned_to_its_own_stretch():
    # Architecture i works only during block i and fails everywhere else — the
    # textbook overfit. Whichever tops an in-sample partition has, by
    # construction, no good stretch left out of sample.
    blocks, span = 4, 4
    rows = [
        [1.0 if j // span == i else -1.0 for j in range(blocks * span)]
        for i in range(blocks)
    ]
    value = pbo(rows, blocks=blocks)
    assert value is not None and value > 0.5


def test_pbo_is_low_when_one_architecture_is_genuinely_better():
    rounds = 16
    strong = [1.0] * rounds
    weak = [[0.01 * i] * rounds for i in range(5)]
    assert pbo([strong] + weak, blocks=4) == 0.0


def test_pbo_declines_on_degenerate_input():
    assert pbo([[1.0] * 8], blocks=4) is None            # a single architecture
    assert pbo([[1.0] * 8, [0.0] * 8], blocks=3) is None  # odd block count
    assert pbo([[1.0] * 2, [0.0] * 2], blocks=4) is None  # fewer rounds than blocks
    assert pbo([[1.0] * 8, [0.0] * 7], blocks=4) is None  # ragged rows


def test_gate_verdict_fails_closed_when_pbo_cannot_judge():
    # score_rounds skips unscorable rounds, so rows can come back ragged and
    # pbo then returns None; the verdict must print, and must not ship.
    ragged = pbo([[1.0] * 8, [0.0] * 7], blocks=4)
    assert ragged is None
    assert gate_verdict(ragged) == "n/a     DO NOT SHIP"
    assert gate_verdict(0.0) == "0.000   SHIP"
    assert gate_verdict(0.657) == "0.657   DO NOT SHIP"
    assert gate_verdict(0.2) == "0.200   DO NOT SHIP"
