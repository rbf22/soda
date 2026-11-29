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
    train_set = {row.tobytes() for row in train.numpy()}
    ev_set = {row.tobytes() for row in ev.numpy()}
    assert len(train_set & ev_set) == 0
