"""test_fenwick_decomposition: Fenwick blocks tile [0, t) exactly and match the
left-sibling blocks that `top_down_prefix` folds for each leaf (§4.6)."""
import pytest

from gtcausal import fenwick_blocks, prefix_blocks_for_leaf


def test_fenwick_tiles_exactly():
    for t in range(0, 1 << 16):
        blocks = fenwick_blocks(t)
        levels = [k for k, _ in blocks]
        # oldest/largest first => levels strictly decreasing
        assert levels == sorted(levels, reverse=True), (t, blocks)
        covered = 0
        for k, j in blocks:
            start = j << k
            end = (j + 1) << k
            assert start == covered, (t, blocks, "gap or overlap")
            covered = end
        assert covered == t, (t, blocks, "does not tile [0, t)")


def test_fenwick_matches_prefix_blocks():
    for L in range(0, 12):
        T = 1 << L
        for t in range(T):
            assert prefix_blocks_for_leaf(L, t) == fenwick_blocks(t), (L, t)


def test_fenwick_known_example():
    assert fenwick_blocks(13) == [(3, 0), (2, 2), (0, 12)]
