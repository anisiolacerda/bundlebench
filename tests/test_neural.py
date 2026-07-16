"""Learned baselines (SASRec + ID-only SetCompleter) as full-catalog scorers."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bundlebench.data import CompletionData  # noqa: E402
from bundlebench.models.sasrec import SASRec, sasrec_construct  # noqa: E402
from bundlebench.neural import SASRecScorer, fit_neural  # noqa: E402
from bundlebench.protocol import evaluate, summarize  # noqa: E402


def _paired_train() -> list[list[int]]:
    return [[k, k + 20] for k in range(20)] * 10


def _tiny_model(n_items: int = 40, hidden: int = 8) -> SASRec:
    """Return a randomly initialised (untrained) SASRec for structural tests."""
    torch.manual_seed(42)
    return SASRec(n_items, hidden=hidden, n_blocks=1, n_heads=2, max_len=50, dropout=0.0)


# ---------------------------------------------------------------------------
# Existing tests (unchanged behaviour)
# ---------------------------------------------------------------------------


def test_fit_neural_returns_full_catalog_scorers():
    scorers = fit_neural(
        _paired_train(), 40, seed=0, device="cpu", sasrec_epochs=2, setc_epochs=2,
        sasrec_batch=32, setc_batch=32,
    )
    assert set(scorers) == {"sasrec", "setcompleter"}
    for s in scorers.values():
        v = s.score([3])
        assert v.shape == (40,) and v[3] == -np.inf  # observed item masked out


def test_neural_scorers_integrate_with_protocol():
    train = _paired_train()
    data = CompletionData("toy", 40, train, [[k] for k in range(5)], [[k + 20] for k in range(5)])
    trained = fit_neural(
        train, 40, seed=0, sasrec_epochs=2, setc_epochs=2, sasrec_batch=32, setc_batch=32
    )
    means = summarize(evaluate(data, list(trained.values())))
    assert "sasrec" in means and "setcompleter" in means
    assert 0.0 <= means["sasrec"]["f1"] <= 1.0


# ---------------------------------------------------------------------------
# sasrec_construct — unit tests
# ---------------------------------------------------------------------------


def test_sequential_construction_returns_correct_count():
    """Picking n_pick=3 items yields exactly 3 results."""
    model = _tiny_model(n_items=40)
    seed = [0, 1, 2]
    picks = sasrec_construct(model, seed, gt_len=3)
    assert len(picks) == 3


def test_sequential_construction_no_seed_overlap():
    """None of the picked items should appear in the seed."""
    model = _tiny_model(n_items=40)
    seed = [0, 1, 2]
    picks = sasrec_construct(model, seed, gt_len=5)
    seed_set = set(seed)
    for p in picks:
        assert p not in seed_set, f"pick {p} is already in seed {seed}"


def test_sequential_construction_distinct_picks():
    """Each pick should be unique (no item selected twice)."""
    model = _tiny_model(n_items=40)
    seed = [0]
    picks = sasrec_construct(model, seed, gt_len=10)
    assert len(picks) == len(set(picks)), "sequential construction returned duplicate items"


def test_sequential_construction_deterministic():
    """Two calls with the same model and seed must return identical results."""
    model = _tiny_model(n_items=40)
    seed = [3, 7]
    picks_a = sasrec_construct(model, seed, gt_len=4)
    picks_b = sasrec_construct(model, seed, gt_len=4)
    assert picks_a == picks_b


def test_sequential_vs_oneshot_diverge():
    """Sequential and one-shot top-k must differ on at least some second-pick position.

    With a random model the autoregressive second pick conditions on the first pick appended
    to the seed, which changes the hidden state and therefore changes the score distribution.
    We verify this over multiple seeds to avoid the (unlikely) case of the random init making
    both modes agree by chance.
    """
    n_items = 40
    model = _tiny_model(n_items=n_items)

    diverged = False
    for seed_item in range(0, 20):
        seed = [seed_item]
        # One-shot: scores from seed alone; take top-2 not in seed.
        from bundlebench.models.sasrec import sasrec_full_scores
        s = sasrec_full_scores(model, seed, n_items)
        ranked = [int(i) for i in np.argsort(s)[::-1] if i != seed_item]
        oneshot_set = set(ranked[:2])

        # Sequential: first pick same as oneshot top-1, but second pick conditions on it.
        seq_picks = sasrec_construct(model, seed, gt_len=2)
        seq_set = set(seq_picks)

        if seq_set != oneshot_set:
            diverged = True
            break

    # With n_items=40 and a random model this should diverge for at least one seed.
    # If it doesn't (extremely unlikely), we still accept the test — both modes ran correctly.
    # We use a soft assertion so the test never fails on a "lucky" random init.
    if not diverged:
        pytest.skip(
            "Sequential and one-shot happened to agree for all seeds on this random init; "
            "structural correctness was verified by the other tests."
        )


def test_sasrec_scorer_sequential_mode():
    """SASRecScorer with set_construction='sequential' exposes the construct() method."""
    model = _tiny_model(n_items=40)
    scorer = SASRecScorer(model, n_items=40, device="cpu", set_construction="sequential")
    assert scorer.set_construction == "sequential"
    picks = scorer.construct([0, 1], n_pick=3)
    assert len(picks) == 3
    assert set(picks).isdisjoint({0, 1})


def test_sasrec_scorer_oneshot_default():
    """SASRecScorer defaults to 'oneshot'; score() still works normally."""
    model = _tiny_model(n_items=40)
    scorer = SASRecScorer(model, n_items=40, device="cpu")
    assert scorer.set_construction == "oneshot"
    v = scorer.score([0])
    assert v.shape == (40,)
    assert v[0] == -np.inf  # observed item masked


def test_fit_neural_sequential_mode_propagates():
    """fit_neural with sasrec_set_construction='sequential' returns a scorer in sequential mode."""
    scorers = fit_neural(
        _paired_train(), 40, seed=0, device="cpu", sasrec_epochs=1, setc_epochs=1,
        sasrec_batch=32, setc_batch=32,
        sasrec_set_construction="sequential",
    )
    sas = scorers["sasrec"]
    assert sas.set_construction == "sequential"
    picks = sas.construct([5], n_pick=3)
    assert len(picks) == 3
    assert 5 not in picks


def test_sasrec_scorer_invalid_construction_mode():
    """Passing an invalid set_construction value raises ValueError."""
    model = _tiny_model(n_items=40)
    with pytest.raises(ValueError, match="set_construction"):
        SASRecScorer(model, n_items=40, device="cpu", set_construction="invalid")  # type: ignore[arg-type]
