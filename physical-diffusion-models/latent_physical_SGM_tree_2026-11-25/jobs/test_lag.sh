#!/bin/bash
#SBATCH --account=seas
#SBATCH --job-name=test_lag
#SBATCH --output=logs/test_lag_%j.out
#SBATCH --error=logs/test_lag_%j.err
#SBATCH --time=02:00:00
#SBATCH --partition=all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --exclude=neu306
# Test of sample_lag.py (2026-11-28) on the jointly trained CelebA-32 tree, 16 trajectories: the usual sampler, then
# tau2 = 0.003 (must stay close to it) and tau2 = 0.3; and tau2 = 0.03 on the locked model through a mirror.
# Submit from latent_physical_SGM_tree_2026-11-25/.
set -uo pipefail
IMAGE="../../container/container_image.sif"
B="apptainer exec --nv --bind $(realpath ..):/physical-diffusion-models ${IMAGE} python3 -u"
D=/physical-diffusion-models/latent_physical_SGM_tree_2026-11-25
export JAX_PLATFORMS=cuda,cpu
PRE=celeba32g_K16_ema_potts_quad_local_quartic_r1_lin_pooled_mixst; PT=patch16s4S64on10+patch8s2S64on55_seed1
N=${PRE}_tree_${PT}; R=${PRE}_${PT}
rc=0
echo "== usual sampler, n 16"; ${B} ${D}/sample_tree.py --run ${N} --n 16 --chunk 16 2>&1 | grep -E "check|chunk|total|Error|Traceback" | cut -c1-200 || rc=1
for tau in 0.003 0.3; do echo "== tau2 ${tau}"; ${B} ${D}/sample_lag.py --run ${N} --patch-lag ${tau} --n 16 --chunk 16 2>&1 | grep -E "check|chunk|total|Error|Traceback" | cut -c1-260 || rc=1; done
echo "== locked model through a mirror, tau2 0.03, with quench"; ${B} ${D}/sample_lag.py --mirror-of ${R} --patch-lag 0.03 --n 16 --chunk 16 --quench 1 2>&1 | grep -E "check|chunk|total|quench s|Error|Traceback" | cut -c1-260 || rc=1
${B} -c "
import numpy as np, json
S = '${D}/out/${N}/samples/'
b = np.load(S + 'sde_base_n16.npy')
for tau in ('0.003', '0.3'):
    x = np.load(S + f'sde_base_n16_patch-lag{tau}.npy')
    d = np.sqrt(((x - b) ** 2).mean(1))
    print(f'tau2 {tau}: finite {np.isfinite(x).all()}; rms difference to the usual samples, median over trajectories {np.median(d):.4f} (image rms {np.sqrt((b**2).mean()):.3f}); pixel std {x.std():.3f} (usual {b.std():.3f})')
m = np.load('${D}/out/${R}__mirror/samples/sde_base_n16_patch-lag0.03_q1.npy'); j = json.load(open('${D}/out/${R}__mirror/samples/sde_base_n16_patch-lag0.03.json'))
print('locked mirror, tau2 0.03 + quench: finite', np.isfinite(m).all(), '; manifest patch_lag', j['patch_lag']['tau2'], '; tree' , 'tree' in j)
" || rc=1
echo "Finished at $(date) with exit code ${rc}"; exit ${rc}
