#!/bin/bash
# Every run behind the paper, in paper order. One RTX 5070 Ti, about 20 GPU-hours in total.
# Each command writes one JSON per run to results/ (Capo: results/<out>/); paper/make_all.py reads them.
# Run from the repository root with the virtual environment active (see README).
set -e
S="0 1 2"

# 0. data (about 0.6 GB in ~/vl-data) and correctness tests
python prep_data.py all
python prep_ood.py
python tests.py core           # -> results/tests_core.txt
python tests.py smoke          # -> results/tests_smoke.txt (GPU, MXFP8)
python tests_batch1.py         # -> results/tests_batch1.txt
python tests_gates.py          # -> results/tests_gates.txt
python tests_basectl.py        # appends to results/tests_gates.txt

# 1. learning-rate choice on loop and untied (10M tokens, seed 0)
for lr in 6e-4 1.2e-3 2.4e-3; do
  python train.py --configs loop,untied --seeds 0 --tokens 10e6 --lr $lr --tag lr$lr
done

# 2. the screen: every variant, 40M tokens, LR 6e-4, seeds 0-2
ALL=base,untied,loop,scale,permute,rotate_h,rotate_q,sign,roth_attn,roth_mlp,loop_mup,scale_fast,gate_loop,gate_roth,gate_loop_lr1,gate1_loop,base_init12,base_gate1
for s in $S; do
  python train.py --configs $ALL --seeds $s --tokens 40e6 --lr 6e-4 --eval_every_tokens 4e6 --tag screen
done
for s in $S; do   # LR 3e-4 check
  python train.py --configs loop,rotate_h,base --seeds $s --tokens 40e6 --lr 3e-4 --eval_every_tokens 4e6 --tag lr3e4
done

# 3. long runs: 160M tokens (the whole training file, no token seen twice)
for s in $S; do
  python train.py --configs loop,gate_loop,base,base_init12,base_gate1 --seeds $s --tokens 160e6 --lr 6e-4 --eval_every_tokens 16e6 --tag long
done

# 4. learning-rate check: base, loop and gated loop at 40M; base and gated loop at 160M
for s in $S; do
  python train.py --configs base,gate_loop,loop --seeds $s --tokens 40e6 --lr 9e-4 --eval_every_tokens 4e6 --tag lr9e4
  python train.py --configs base,gate_loop,loop --seeds $s --tokens 40e6 --lr 1.2e-3 --eval_every_tokens 4e6 --tag lr12e4
  python train.py --configs base,gate_loop --seeds $s --tokens 160e6 --lr 9e-4 --eval_every_tokens 16e6 --tag long9e4
done

# 5. knowledge capacity (Capo), BF16, then FP32 re-scoring and second-pass diagnostics
CAPO=loop,base,untied,permute,rotate_h,rotate_q,scale,sign,roth_attn,roth_mlp,loop_mup,scale_fast,gate_loop,gate_roth
for s in $S; do
  python capo.py --configs $CAPO --seed $s --dense bf16 --out capo_bf16
done
python capo_reeval.py --dir capo_bf16
python capo_passes.py --dir capo_bf16 --dense bf16 --people 2000
# the MXFP8 Capo runs quoted in the paper's setup (loop, gated loop and the first-round variants)
for s in $S; do
  python capo.py --configs loop,base,untied,rotate_h,permute,rotate_q,gate_loop --seed $s
done
python capo.py --configs scale --seed 0
python capo_reeval.py --dir capo
python capo_passes.py --dir capo

# 6. multi-hop calibration (loop, seed 0; loop did not learn it in any version, so no other model was run)
python khop.py --configs loop --seed 0
python khop.py --configs loop --seed 0 --dense_sup                 # -> results/khop_v2
python khop.py --configs loop --seed 0 --dense_sup --dense bf16 --out khop_diag_bf16

# 7. paper: numbers, tables and figures from results/, then the PDF (tectonic or any LaTeX)
cd paper && python make_all.py && tectonic main.tex
