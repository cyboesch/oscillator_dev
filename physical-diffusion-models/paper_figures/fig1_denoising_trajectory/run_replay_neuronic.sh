#!/bin/bash
#SBATCH --job-name=fig1_traj_replay
#SBATCH --output=fig1_traj_replay_%j.out
#SBATCH --error=fig1_traj_replay_%j.err
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1

# Replays the paper's MNIST reverse-SDE run (Fig. 4b) and saves whole trajectories.
# Submit from within the repository; add your cluster's account/partition options.
# For another working directory, export PAPER_REPO_ROOT before submitting.
# Script arguments are forwarded to replay_reverse_sde_trajectories.py.

set -euo pipefail
echo "Starting on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPLAY_REL="physical-diffusion-models/paper_figures/fig1_denoising_trajectory/replay_reverse_sde_trajectories.py"
if [[ -n "${PAPER_REPO_ROOT:-}" ]]; then
    REPO_ROOT="$(cd -- "${PAPER_REPO_ROOT}" && pwd)"
elif [[ -f "${SCRIPT_DIR}/replay_reverse_sde_trajectories.py" ]]; then
    REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
else
    # Slurm copies this script to its spool, so use the submission directory there.
    REPO_ROOT="${SLURM_SUBMIT_DIR:-${PWD}}"
    while [[ ! -f "${REPO_ROOT}/${REPLAY_REL}" && "${REPO_ROOT}" != / ]]; do
        REPO_ROOT="$(dirname -- "${REPO_ROOT}")"
    done
fi
[[ -f "${REPO_ROOT}/${REPLAY_REL}" ]] || {
    echo "Cannot locate the repository. Set PAPER_REPO_ROOT to its absolute path." >&2
    exit 1
}
IMAGE="${PAPER_CONTAINER_IMAGE:-${REPO_ROOT}/container/container_image.sif}"
[[ -f "${IMAGE}" ]] || { echo "Container image not found: ${IMAGE}" >&2; exit 1; }

export JAX_PLATFORMS="${JAX_PLATFORMS:-cuda,cpu}"  # progress meter needs CPU io_callback
export MPLBACKEND=Agg

set -x
apptainer exec --nv --bind "${REPO_ROOT}:${REPO_ROOT}" --pwd "${REPO_ROOT}" "${IMAGE}" \
    python3 -u "${REPO_ROOT}/${REPLAY_REL}" "$@"
echo "Finished at $(date)"
