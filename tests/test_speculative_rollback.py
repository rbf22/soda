"""At-most-once verification rollback for pipelined speculative decoding.

The decoder session keeps all per-layer state in immutable tensors and Python
lists that are mutated only by rebinding/append/pop. ``snapshot()`` therefore
copies container references, and ``restore()`` rewinds the session without any
model replay. Tests cover:

* bit-identical continuation after snapshot -> draft tokens -> restore, across
  Fenwick stack / chunked / decayed / delta-rule / sliding-window / looped states;
* repeated restores (two speculative branches from the same snapshot);
* restore performs no model forward computation;
* a full greedy speculative decoding loop produces the same tokens as
  sequential decoding while replaying only accepted tokens.
"""
import pytest
import torch

from gtcausal import GTCausalConfig, GTCausalLM
from gtcausal.decode import GTCausalDecoder

BASE = dict(vocab_size=64, d_model=32, n_layers=2, max_train_len=128,
            gate_form="pna", seed=0,
            associative_mem_state=16, associative_mem_mode="global",
            associative_mem_qk_norm=True, associative_mem_value_norm=True,
            associative_mem_count=True, associative_mem_count_mode="unit",
            associative_mem_count_readout="saturating")

CONFIGS = {
    "tree_stack": {},
    "tree_chunked_decay": {"associative_mem_chunk_size": 8,
                           "associative_mem_decay": True},
    "delta_stack_loops": {"associative_mem_rule": "delta", "n_loops": 2},
    "delta_chunk_loops_sliding": {
        "associative_mem_rule": "delta", "associative_mem_chunk_size": 8,
        "n_loops": 2, "sliding_attn_window": 8, "sliding_attn_heads": 4,
    },
    "tree_off_sliding_chunk": {
        "tree_context": False, "associative_mem_chunk_size": 8,
        "sliding_attn_window": 8, "sliding_attn_heads": 4,
    },
    "expander": {"use_expander": True},
}


def _build(extra):
    torch.manual_seed(0)
    return GTCausalLM(GTCausalConfig(**BASE, **extra)).eval()


@torch.no_grad()
def _decode_from(dec, tokens):
    return torch.stack([dec.step(tokens[:, t]) for t in range(tokens.shape[1])], dim=1)


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_rollback_continuation_is_bit_identical(name):
    model = _build(CONFIGS[name])
    dec = GTCausalDecoder(model).reset_session()
    seq = torch.randint(0, 64, (2, 24))
    with torch.no_grad():
        dec.reset_session()
        ref = _decode_from(dec, seq)

        dec.reset_session()
        _decode_from(dec, seq[:, :9])
        snap = dec.snapshot()
        # run speculative draft tokens (mutates stack/state/counts)
        _decode_from(dec, torch.randint(0, 64, (2, 7)))
        assert dec._t == 16
        dec.restore(snap)
        assert dec._t == 9
        out = _decode_from(dec, seq[:, 9:])
    assert torch.equal(out, ref[:, 9:]), (name, (out - ref[:, 9:]).abs().max().item())


@pytest.mark.parametrize("name", ["tree_stack", "delta_chunk_loops_sliding"])
def test_restore_is_repeatable_for_multiple_draft_branches(name):
    model = _build(CONFIGS[name])
    dec = GTCausalDecoder(model).reset_session()
    seq = torch.randint(0, 64, (2, 20))
    a = torch.randint(0, 64, (2, 5))
    b = torch.randint(0, 64, (2, 5))
    with torch.no_grad():
        _decode_from(dec, seq[:, :8])
        snap = dec.snapshot()
        dec.restore(snap)
        out_a1 = _decode_from(dec, a)
        dec.restore(snap)
        out_b = _decode_from(dec, b)
        dec.restore(snap)
        out_a2 = _decode_from(dec, a)
    assert torch.equal(out_a1, out_a2)
    # and continuing the base sequence after the second restore matches a fresh session
    dec.reset_session()
    with torch.no_grad():
        ref = _decode_from(dec, seq)
    dec.restore(snap)
    with torch.no_grad():
        out_tail = _decode_from(dec, seq[:, 8:])
    assert torch.equal(out_tail, ref[:, 8:])
    assert not torch.equal(out_a1, out_b)


@pytest.mark.parametrize("name", ["delta_chunk_loops_sliding", "tree_stack", "tree_chunked_decay"])
def test_snapshot_isolated_from_advancing_base_and_multiple_live_snapshots(name):
    """A snapshot must not alias future state updates; multiple snapshots stay valid."""
    model = _build(CONFIGS[name])
    seq = torch.randint(0, 64, (3, 28))
    with torch.no_grad():
        fresh = GTCausalDecoder(model).reset_session()
        ref = _decode_from(fresh, seq)

        dec = GTCausalDecoder(model).reset_session()
        _decode_from(dec, seq[:, :7])
        snap_a = dec.snapshot()
        # advance the live session well past the snapshot without restoring
        _decode_from(dec, seq[:, 7:15])
        snap_b = dec.snapshot()
        _decode_from(dec, seq[:, 15:22])

        # restoring snap_b and decoding the remaining tail matches a fresh session
        dec.restore(snap_b)
        assert dec._t == 15
        tail_b = _decode_from(dec, seq[:, 15:])
        assert torch.equal(tail_b, ref[:, 15:])

        # restoring snap_a after the base advanced still gives the exact old branch
        dec.restore(snap_a)
        assert dec._t == 7
        mid = _decode_from(dec, seq[:, 7:15])
        tail = _decode_from(dec, seq[:, 15:])
        assert torch.equal(torch.cat([mid, tail], dim=1), ref[:, 7:])

        # snapshot taken after a restore is equally valid
        dec.restore(snap_a)
        _decode_from(dec, seq[:, 7:12])
        snap_c = dec.snapshot()
        _decode_from(dec, seq[:, 12:20])
        dec.restore(snap_c)
        c_tail = _decode_from(dec, seq[:, 12:])
        assert torch.equal(c_tail, ref[:, 12:])

        # live snapshots can be restored repeatedly in any order
        dec.restore(snap_b)
        b_again = _decode_from(dec, seq[:, 15:])
        assert torch.equal(b_again, ref[:, 15:])
        dec.restore(snap_a)
        a_again = _decode_from(dec, seq[:, 7:])
        assert torch.equal(a_again, ref[:, 7:])


def test_restore_does_no_model_forward():
    model = _build(CONFIGS["delta_chunk_loops_sliding"])
    dec = GTCausalDecoder(model).reset_session()
    seq = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        dec.step(seq[:, 0])
        snap = dec.snapshot()
        for t in range(1, 8):
            dec.step(seq[:, t])
        calls = {"n": 0}
        orig = dec._step_layer

        def forbidden(*args, **kwargs):
            calls["n"] += 1
            raise AssertionError("restore must not recompute forward passes")

        dec._step_layer = forbidden
        try:
            dec.restore(snap)
        finally:
            dec._step_layer = orig
    assert calls["n"] == 0

    # after restore the session is usable and matches a replay from the snapshot
    with torch.no_grad():
        dec.restore(snap)
        ref = _decode_from(dec, seq[:, 1:8])
        dec.restore(snap)
        got = _decode_from(dec, seq[:, 1:8])
    assert torch.equal(got, ref)


@pytest.mark.parametrize("name", ["tree_chunked_decay", "delta_chunk_loops_sliding"])
def test_greedy_speculative_loop_matches_sequential(name):
    """End-to-end pipelined verification: reject -> restore -> replay accepted only."""
    model = _build(CONFIGS[name])
    prefix = torch.randint(0, 64, (1, 6))
    n_new = 12
    draft_k = 4

    # sequential greedy reference
    dec_ref = GTCausalDecoder(model).reset_session()
    with torch.no_grad():
        logits = None
        for t in range(prefix.shape[1]):
            logits = dec_ref.step(prefix[:, t])
        ref_tokens = []
        for _ in range(n_new):
            nxt = logits.argmax(-1)
            ref_tokens.append(nxt)
            logits = dec_ref.step(nxt)
    ref_tokens = torch.stack(ref_tokens, dim=1)

    # speculative greedy: draft tokens are deliberately imperfect (mixed with
    # random proposals) so both accepts and rejects happen.
    torch.manual_seed(123)
    dec = GTCausalDecoder(model).reset_session()
    with torch.no_grad():
        for t in range(prefix.shape[1]):
            last_logits = dec.step(prefix[:, t])
    generated = []
    while len(generated) < n_new:
        k = min(draft_k, n_new - len(generated))
        # High-quality proposal: use the model's current greedy prediction for the
        # first draft token sometimes, random otherwise, to exercise both paths.
        if torch.rand(1).item() < 0.5:
            proposal = [last_logits.argmax(-1)]
        else:
            proposal = []
        while len(proposal) < k:
            proposal.append(torch.randint(0, 64, (1,)))
        proposal = proposal[:k]
        snap = dec.snapshot()
        preds = [last_logits]
        with torch.no_grad():
            for tok in proposal:
                preds.append(dec.step(tok))
        accepted = 0
        for i, tok in enumerate(proposal):
            if int(preds[i].argmax(-1).item()) == int(tok.item()):
                accepted += 1
            else:
                break
        if accepted == len(proposal):
            # all drafts matched: session already advanced; last logits is the
            # model prediction after the accepted block.
            generated.extend(int(t.item()) for t in proposal)
            last_logits = preds[-1]
        else:
            # reject: roll back to prefix, replay only accepted tokens, then take
            # the target's prediction at the mismatch as the next token.
            dec.restore(snap)
            correction = preds[accepted].argmax(-1)
            to_advance = proposal[:accepted] + [correction]
            with torch.no_grad():
                for tok in to_advance:
                    last_logits = dec.step(tok)
            generated.extend(int(t.item()) for t in proposal[:accepted])
            generated.append(int(correction.item()))
        generated = generated[:n_new]
    got = torch.tensor(generated, dtype=ref_tokens.dtype).view(1, -1)
    assert torch.equal(got, ref_tokens)
