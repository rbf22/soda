#!/usr/bin/env bash
# Beyond-train-ctx loss-by-position eval (ctx 4096 and 8192) for the v28
# memv3_br checkpoints (checkpoints preserved in sodacan v29 output).
# Runs on the CPU sibling kernel (no GPU quota). build_ctx=8192 gives the
# transformer RoPE tables long enough; the mem model shares merge weights
# across levels (share_across_levels=True) so it extrapolates structurally.
set -u
mkdir -p /kaggle/working/results/loss_by_position
DATA=/kaggle/input/datasets/rfenwick/soda-1b-finewebedu
CK=/kaggle/input/notebooks/rfenwick/sodacan/results/memv3_br
OUT=/kaggle/working/results/loss_by_position
MEMARGS="--model gt --data_dir $DATA --build_ctx 8192 --batch 1 --d_model 512 --n_layers 16 --gate_form pna --leaf_mlp_hidden 1024 --gate_mlp_hidden 1024 --associative_mem_state 16 --associative_mem_mode global --associative_mem_qk_norm --associative_mem_value_norm --associative_mem_count --associative_mem_count_mode unit --associative_mem_count_readout saturating --block_readout"
TRARGS="--model b1 --data_dir $DATA --build_ctx 8192 --batch 1 --d_model 768 --n_layers 16 --n_heads 12"
export PYTHONPATH=src

echo "== mount check =="
ls -la "$CK/mem" "$CK/transformer" 2>&1 | head -30

echo "== ctx 4096 mem (10 iters) =="
python3 scripts/eval_loss_by_position.py $MEMARGS --checkpoint "$CK/mem/best.pt" --ctx 4096 --iters 10 --out "$OUT/memv3_br_4096.json"; echo "rc_mem4096=$?"
echo "== ctx 4096 transformer (10 iters) =="
python3 scripts/eval_loss_by_position.py $TRARGS --checkpoint "$CK/transformer/best.pt" --ctx 4096 --iters 10 --out "$OUT/memv3_br_transformer_4096.json"; echo "rc_tr4096=$?"

echo "== ctx 8192 mem (6 iters) =="
python3 scripts/eval_loss_by_position.py $MEMARGS --checkpoint "$CK/mem/best.pt" --ctx 8192 --iters 6 --out "$OUT/memv3_br_8192.json"; echo "rc_mem8192=$?"
echo "== ctx 8192 transformer (6 iters) =="
python3 scripts/eval_loss_by_position.py $TRARGS --checkpoint "$CK/transformer/best.pt" --ctx 8192 --iters 6 --out "$OUT/memv3_br_transformer_8192.json"; echo "rc_tr8192=$?"

echo "== results =="
cat "$OUT"/memv3_br_4096.json "$OUT"/memv3_br_transformer_4096.json "$OUT"/memv3_br_8192.json "$OUT"/memv3_br_transformer_8192.json 2>/dev/null
echo "DONE_BEYOND_CTX"
