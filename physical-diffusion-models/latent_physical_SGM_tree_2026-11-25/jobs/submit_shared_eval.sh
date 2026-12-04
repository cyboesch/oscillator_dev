#!/bin/bash
# Evaluation chain of one grey CIFAR shared-dictionary run (2026-11-30): SDE + quench 1, SNR corrector + quench 1 (compact
# shared sampler of sample_tree.py), Inception FID next to the locked run and the tree, held-out loss, copy count.
# Usage (from latent_physical_SGM_tree_2026-11-25/): [PROB=celeba32g] bash jobs/submit_shared_eval.sh TAG RUN TRAINJOB MEM
# TRAINJOB may be 'none' (training already finished). TLIM: time limit of the two sampling jobs (default 08:00:00;
# a short limit starts sooner on a busy cluster).
# PROB: the problem (default cifar32g); the gallery folder of the copy count is named after it.
set -euo pipefail
tag=$1; run=$2; j=$3; m=$4
TLIM=${TLIM:-08:00:00}; DEP=""; [ "$j" != none ] && DEP="--dependency=afterok:$j"
PROB=${PROB:-cifar32g}; case $PROB in cifar32g) DS=cifar10-grey;; celeba32g) DS=celeba32;; *) DS=$PROB;; esac
PRE=${PROB}_K16_ema_potts_quad_local_quartic_r1_lin_pooled_mixst
LOCKED=${PRE}_patch16s4S64on10+patch8s2S64on55_seed1
TREE=${PRE}_tree_patch16s4S64on10+patch8s2S64on55_seed1
O=/physical-diffusion-models/latent_physical_SGM_tree_2026-11-25/out
s=$(sbatch --parsable --time=$TLIM --mem=$m $DEP --job-name=shared_sample_$tag jobs/run_gpu.sh sample_tree.py --run $run --n 2000 --chunk 250 --quench 1)
c=$(sbatch --parsable --time=$TLIM --mem=$m --dependency=afterany:$s --job-name=shared_corr_$tag jobs/run_gpu.sh sample_tree.py --run $run --n 2000 --chunk 250 --corrector 2:0.16 --quench 1)
i=$(sbatch --parsable --account=seas --partition=all --ntasks=1 --cpus-per-task=4 --mem=32G --gres=gpu:1 --exclude=neu306 --time=01:30:00 --output=logs/tree_inc_%j.out --error=logs/tree_inc_%j.err --dependency=afterany:$c --job-name=shared_inc_$tag jobs/eval_tree_inc.sh $PROB $LOCKED \
   K16_locked_SNR-corrector_quench1=/physical-diffusion-models/out/latent_physical_SGM/$LOCKED/samples/sde_base_n2000_corr2x0.16_q1.npy \
   K16_tree_SDE_quench1=$TREE/samples/sde_base_n2000_q1.npy K16_tree_SNR-corrector_quench1=$TREE/samples/sde_base_n2000_corr2x0.16_q1.npy \
   K16_${tag}_SDE_quench1=$run/samples/sde_base_n2000_q1.npy K16_${tag}_SNR-corrector_quench1=$run/samples/sde_base_n2000_corr2x0.16_q1.npy)
h=$(sbatch --parsable --time=01:00:00 --mem=$m $DEP --job-name=shared_heldout_$tag jobs/run_gpu.sh heldout_loss.py locked=$LOCKED tree=$TREE $tag=$run --slices "20 40 60 80 85 90 94 97 99")
k=$(sbatch --parsable --time=01:00:00 --mem=64G --dependency=afterany:$c --job-name=shared_copies_$tag jobs/run_gpu.sh count_copies.py --problem $PROB --out $O/galleries/$(date +%F)_${DS}_copies-of-training-images_${tag} \
   ${tag}_SDE=$O/$run/samples/sde_base_n2000_q1.npy ${tag}_SNR-corrector=$O/$run/samples/sde_base_n2000_corr2x0.16_q1.npy)
echo "sample $s corrector $c inception $i held-out $h copies $k"
