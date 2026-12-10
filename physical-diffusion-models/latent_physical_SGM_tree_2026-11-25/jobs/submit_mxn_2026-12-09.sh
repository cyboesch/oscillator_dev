#!/bin/bash
# 2026-12-09, branch MxN_couplings: Vedansh's "M x N coupling" (N patch templates per global state; train_tree.py
# --tree-block N) on ten-digit MNIST, with controls. Every run: SDE and SNR corrector with 2 / 10 / 20 steps, each
# quenched for 0.5 / 0.7 / 1 / 1.4, and Inception FID. Run from latent_physical_SGM_tree_2026-11-25/.
# Other data set / a subset:  PROB=celeba32g RUNS="MxN-16x8-shared_J-fixed tree-128-states_J-from-zero" bash jobs/submit_mxn_2026-12-09.sh
set -euo pipefail
PROB=${PROB:-mnist28_d0123456789}     # PROB=celeba32g for CelebA-32
RUNS=${RUNS:-all}                      # which runs: all, or a list of the tags below (first argument of train)
PRE=${PROB}_K16_ema_potts_quad_local_quartic_r1_lin_pooled_mixst
LOCKED=${PRE}_patch16s4S64on10+patch8s2S64on55_seed1
C="--problem $PROB --K 16 --select ema --hidden potts --quad --local --visible quartic --radius 1 --pair-terms lin --proto-init pooled --seed 1 --val-every 1000 --visible-impl stencil --precision mixed --ref-kmeans gpu --patch-init-scale 0.06 --patch-on-slice 10 --patch2-on-slice 55"
Q=0.5,0.7,1,1.4
evals() {   # tag run dep("" = none) samplerscript extra-sbatch-dir
  local tag=$1 run=$2 dep=$3 sets="" ids="" d=""
  [ -n "$dep" ] && d="--dependency=afterok:$dep"
  for cs in "none sde_base_n2000" "2:0.16 sde_base_n2000_corr2x0.16" "10:0.16 sde_base_n2000_corr10x0.16" "20:0.16 sde_base_n2000_corr20x0.16"; do
    set -- $cs; local co=""; [ "$1" != none ] && co="--corrector $1"
    local j=$(sbatch --parsable --time=03:00:00 --mem=64G $d --job-name=mxn_s_${tag}_${1%%:*} jobs/run_gpu.sh sample_tree.py --run $run --n 2000 --chunk 250 $co --quench $Q)
    ids="$ids:$j"
    for q in 0.5 0.7 1 1.4; do sets="$sets ${tag}_corrector-${1%%:*}_quench$q=$run/samples/$2_q$q.npy"; done
  done
  local i=$(sbatch --parsable --account=seas --partition=all --ntasks=1 --cpus-per-task=4 --mem=32G --gres=gpu:1 --exclude=neu306 --time=02:00:00 --output=logs/tree_inc_%j.out --error=logs/tree_inc_%j.err --dependency=afterany$ids --job-name=mxn_inc_$tag jobs/eval_tree_inc.sh $PROB $LOCKED $sets)
  echo "sampling$ids FID $i"
}
train() {   # tag name-part states time extra...
  local tag=$1 part=$2 S=$3 t=$4; shift 4
  if [ "$RUNS" != all ] && [[ " $RUNS " != *" $tag "* ]]; then return 0; fi
  local run=${PRE}_tree_${part}_patch16s4S${S}on10+patch8s2S${S}on55_seed1
  local j=$(sbatch --parsable --time=$t --mem=64G --job-name=mxn_train_$tag jobs/run_gpu.sh train_tree.py --name $run $C --patch 16:4:$S --patch2 8:2:$S --tree "$@")
  echo "$tag: run $run; train $j; $(evals $tag $run $j)"
}
train MxN-16x8-per-position_J-fixed        MxN-16x8-per-position-blocks_J-fixed   128 24:00:00 --tree-block 8
train MxN-16x8-shared_J-fixed              MxN-16x8-shared-blocks_J-fixed         128 24:00:00 --tree-block 8 --patch-shared
train MxN-16x8-per-position_J-learned      MxN-16x8-per-position-blocks_J-learned 128 24:00:00 --tree-block 8 --tree-block-learn
train MxN-16x16-shared_J-fixed             MxN-16x16-shared-blocks_J-fixed        256 36:00:00 --tree-block 16 --patch-shared
train MxN-16x8-per-position_J-fixed_no-global-pixel-couplings MxN-16x8-per-position-blocks_J-fixed_global-unit-without-pixel-couplings 128 24:00:00 --tree-block 8 --tree-top-only
train tree-128-states_J-from-zero          J-from-zero-control                    128 24:00:00
train tree-64-states_J-from-zero           J-from-zero-control                    64  20:00:00
