#!/bin/bash
# 2026-11-30, branch shared_patch_dictionary: first grey CIFAR runs with ONE patch dictionary per set shared by all
# positions (train_tree.py --patch-shared). Locked recipe otherwise (K16, 16x16 every 4 px from slice 10, 8x8 every 2 px
# from slice 55). Run from latent_physical_SGM_tree_2026-11-25/:  bash jobs/submit_shared_2026-11-30.sh
set -euo pipefail
C="--problem cifar32g --K 16 --select ema --hidden potts --quad --local --visible quartic --radius 1 --pair-terms lin --proto-init pooled --seed 1 --val-every 1000 --visible-impl stencil --precision mixed --ref-kmeans gpu --patch-init-scale 0.06 --patch-on-slice 10 --patch2-on-slice 55"
PRE=cifar32g_K16_ema_potts_quad_local_quartic_r1_lin_pooled_mixst
LOCKED=${PRE}_patch16s4S64on10+patch8s2S64on55_seed1
TREE=${PRE}_tree_patch16s4S64on10+patch8s2S64on55_seed1
name() { echo "${PRE}_$1sharedpatch_patch16s4S$2on10+patch8s2S$2on55_seed1"; }     # $1 = "" or "tree_", $2 = states
train() {   # tag states time mem extra...
  local tag=$1 S=$2 t=$3 m=$4; shift 4
  sbatch --parsable --time=$t --mem=$m --job-name=shared_train_$tag jobs/run_gpu.sh train_tree.py --name "$(name "$TP" $S)" $C --patch 16:4:$S --patch2 8:2:$S --patch-shared "$@"
}
evals() {   # tag run trainjob
  local tag=$1 run=$2 j=$3
  local s=$(sbatch --parsable --time=06:00:00 --mem=48G --dependency=afterok:$j --job-name=shared_sample_$tag jobs/run_gpu.sh sample_tree.py --run $run --n 2000 --chunk 250 --quench 1)
  local c=$(sbatch --parsable --time=06:00:00 --mem=48G --dependency=afterany:$s --job-name=shared_corr_$tag jobs/run_gpu.sh sample_tree.py --run $run --n 2000 --chunk 250 --corrector 2:0.16 --quench 1)
  local i=$(sbatch --parsable --account=seas --partition=all --ntasks=1 --cpus-per-task=4 --mem=32G --gres=gpu:1 --exclude=neu306 --time=01:30:00 --output=logs/tree_inc_%j.out --error=logs/tree_inc_%j.err --dependency=afterany:$c --job-name=shared_inc_$tag jobs/eval_tree_inc.sh cifar32g $LOCKED \
     K16_locked_SNR-corrector_quench1=/physical-diffusion-models/out/latent_physical_SGM/$LOCKED/samples/sde_base_n2000_corr2x0.16_q1.npy \
     K16_tree_SDE_quench1=$TREE/samples/sde_base_n2000_q1.npy K16_tree_SNR-corrector_quench1=$TREE/samples/sde_base_n2000_corr2x0.16_q1.npy \
     K16_${tag}_SDE_quench1=$run/samples/sde_base_n2000_q1.npy K16_${tag}_SNR-corrector_quench1=$run/samples/sde_base_n2000_corr2x0.16_q1.npy)
  local h=$(sbatch --parsable --time=01:00:00 --mem=64G --dependency=afterok:$j --job-name=shared_heldout_$tag jobs/run_gpu.sh heldout_loss.py locked=$LOCKED tree=$TREE $tag=$run --slices "20 40 60 80 85 90 94 97 99")
  local k=$(sbatch --parsable --time=01:00:00 --mem=64G --dependency=afterany:$c --job-name=shared_copies_$tag jobs/run_gpu.sh count_copies.py --problem cifar32g --out /physical-diffusion-models/latent_physical_SGM_tree_2026-11-25/out/galleries/2026-11-30_cifar10-grey_copies-of-training-images_${tag} \
     ${tag}_SDE=/physical-diffusion-models/latent_physical_SGM_tree_2026-11-25/out/$run/samples/sde_base_n2000_q1.npy ${tag}_SNR-corrector=/physical-diffusion-models/latent_physical_SGM_tree_2026-11-25/out/$run/samples/sde_base_n2000_corr2x0.16_q1.npy)
  echo "sample $s corrector $c inception $i held-out $h copies $k"
}
TP=""
jA=$(train S64 64 10:00:00 64G);        echo "A. shared dictionary, 64 states, no tree: train $jA $(evals shared-dictionary-64-states "$(name "" 64)" $jA)"
jB=$(train S256 256 24:00:00 96G);      echo "B. shared dictionary, 256 states, no tree: train $jB (sampling submitted separately)"
jC=$(train S1024 1024 60:00:00 200G);   echo "C. shared dictionary, 1024 states, no tree: train $jC (sampling submitted separately)"
TP="tree_"
jD=$(train S64_tree 64 36:00:00 64G --tree); echo "D. shared dictionary, 64 states, with tree: train $jD $(evals shared-dictionary-64-states-with-tree "$(name tree_ 64)" $jD)"
