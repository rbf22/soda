"""Regression tests for the synthetic task generators (labels, ranges, overlap)."""
import torch

from synthetic_stress.stress import (
    FILLER_HI,
    SIG_LO,
    task_count,
    task_count_multitype,
    task_select,
    task_sum,
    task_sum_varied,
)


def test_count_labels():
    x, y = task_count(128, 64, 0)
    expected = (x == SIG_LO).sum(dim=1)
    assert torch.equal(y, expected)
    assert ((y >= 0) & (y < 4)).all()


def test_count_multitype_labels():
    x, y = task_count_multitype(128, 64, 0)
    k1 = (x == SIG_LO).sum(dim=1)
    k2 = (x == SIG_LO + 1).sum(dim=1)
    assert torch.equal(y, 4 * k1 + k2)
    assert ((y >= 0) & (y < 16)).all()


def test_sum_labels():
    x, y = task_sum(128, 64, 0)
    vals = (x - SIG_LO).clamp(min=0)
    vals[x < SIG_LO] = 0
    expected = vals.sum(dim=1) % 4
    assert torch.equal(y, expected)


def test_sum_varied_labels():
    x, y = task_sum_varied(128, 64, 0)
    vals = (x - SIG_LO).clamp(min=0)
    vals[x < SIG_LO] = 0
    expected = vals.sum(dim=1) % 8
    assert torch.equal(y, expected)
    assert ((y >= 0) & (y < 8)).all()


def test_select_label():
    x, y = task_select(128, 64, 0)
    vals = (x - SIG_LO).clamp(min=0)
    vals[x < SIG_LO] = 0
    expected = vals.max(dim=1).values
    assert torch.equal(y, expected)


def test_train_eval_no_exact_overlap():
    train = task_count(100, 64, 0)[0]
    ev = task_count(100, 64, 10_000)[0]
    train_set = {tuple(row) for row in train.tolist()}
    ev_set = {tuple(row) for row in ev.tolist()}
    assert len(train_set & ev_set) == 0


def test_trivial_majority_baseline():
    """Known floor: balanced count tasks are at chance; varied-sum has a 0.35 majority floor."""
    for task_fn, n_classes in ((task_count, 4), (task_count_multitype, 16)):
        _, y = task_fn(4096, 64, 0)
        counts = torch.bincount(y, minlength=n_classes)
        majority_acc = counts.max().item() / y.numel()
        assert abs(majority_acc - 1.0 / n_classes) < 0.02, (task_fn.__name__, majority_acc)
    _, y = task_sum_varied(4096, 64, 0)
    majority_acc = torch.bincount(y, minlength=8).max().item() / y.numel()
    assert 0.30 < majority_acc < 0.40  # class 0 is overrepresented, but still a weak floor
