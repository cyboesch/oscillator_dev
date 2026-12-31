# Fig. 1(c): a real denoising trajectory from the paper MNIST model

**Provenance.** These three files were recovered from Git commit `76a98fd` (2026-11-16),
where they lived on the later latent-model development history. The replay itself uses
the old, non-latent paper model. The recovery adds command-line paths and a portable
launcher; the model, RNG splits, solver settings and saved time grid are unchanged.

**Goal.** Replace the schematic digit sequence in Fig. 1(c) of the resubmission with frames of one real reverse-SDE trajectory of the paper model.

**Which trajectory.** Fig. 4(b) shows the first 20 of the 40 SDE samples from the run of 2026-07-21:
`final_plots/samples_non_smoothed_sde_memory_efficient_..._False_clipped_-0.4096_to_2.8727.png`.
Grid position k (row-major, starting at 1) is trajectory k−1.
- trajectory 0: the first "0" in Fig. 4(b) (top-left)
- trajectory 4: the cleaner "0" at position 5 of the top row

**Why a new run is needed.** The paper sampler integrated all 40 trajectories but kept only the final states.

**What the replay does** (`replay_reverse_sde_trajectories.py`):
- It uses the same checkpoint (`out/2026_07_08/.../params_history.npy`, SHA-256 `37cfe46e…7249`, checked before use).
- It uses the same RNG splits (master key 1) and the same solver settings: SRA1, rtol 1e-4, atol 1e-6, dt0 1e-8, Brownian tolerance 1e-12, linear interpolation of θ.
- It does not pass `step_ts`, matching the paper sampler.
- The only change is that it saves the state at 501 reverse times, s = 0, 0.01, …, 5.
  - Saving more points does not change the solver steps.
  - Saved states between accepted steps are diffrax's local linear interpolation.
- It compares the replayed final states with the saved paper samples. The GPU's scatter-add order is not deterministic, so expect small differences, not a bit-for-bit match.

**Outputs.** Written to `out/<job id>/`:
- `trajectories_all40_float32.npy`, with shape (40, 501, 784) in normalised units, and `reverse_times_s.npy`
- `trajectory_00_float64.npy` and `trajectory_04_float64.npy`
- `traj{00,04}_dense_every0.25_{fixed,autoscale}.png` and `traj{00,04}_five_frames_{...}.png`, plus single frames `frame_traj*_s*.png`
- `overview_fig4b_trajectories_0-19_{fixed,autoscale}.png`, for picking a different trajectory
- `summary.json`, holding the final-state check, solver steps and versions

**The two grey scales.**
- `fixed`: every frame uses the same grey scale, the data range [−0.41, 2.87].
- `autoscale`: each frame is clipped to that range and then stretched to its own min–max. This is how Fig. 4(b) was drawn.
- In the `fixed` version, early frames are nearly uniform grey, because the noise std is √0.02 ≈ 0.14.

## Reproduce after moving the repository

The replay needs `params_history.npy` from the exact paper checkpoint, plus the
scientific Python environment recorded in `container/requirements.txt`. It does
**not** need the MNIST training dataset or require training again. Restore the
original final-sample array too to verify the replay. Both `out/` and the original
container image are ignored by Git; cloning the code alone does not restore them.

The default checkpoint directory, relative to `physical-diffusion-models/`, is:

```text
out/2026_07_08/problems/MNIST_generation/labels_[0, 1]_resolution_28_x_28/n_couplings_14_Temp_0.02_energy_fn_type_6th_order_duffing_coupling/added_gaussian_noise_std_0.01_key_seed_1_additional_rescaling_1/training_method_SM_at_kbT_minimal_memory_solve_opt_in_reverse_True_exp_time_pts_False_t_forward_5.0_n_timesteps_100_sigma_forward_1.0_lr_2e-05_to_0.002_epochs_100000_batch_512_window_1000_tol_0.001_to_0.001_patience_300_to_100_/opt_per_time_plots
```

Required checkpoint: `params_history.npy`, shape `(100, 545566)`, 436,452,928 bytes,
SHA-256 `37cfe46ef805a39129c265a0c17aaf6cf2b4e3b2ec7d8f55725e1cd66c227249`.
The script checks the hash and shape before using it.

The original reference sample file in that directory is:

```text
final_states_non_smoothed_sde_memory_efficient_atol_1e-06_rtol_0.0001_brownian_tolerance_1e-12_init_method_asymptotic_gaussian_use_same_initial_condition_for_all_trajectories_False.npy
```

It contains 40 flattened 28-by-28 images, shape `(40, 784)`, 251,008 bytes.
Fig. 4(b) uses rows `0:20`, reshaped to `(20, 28, 28)`, in row-major order.
The file ending `_reproduction_check.npy` is a separate August 22 verification.
`interpolation_ablation_v1/shared_initial_states.npy` is optional and only checks
the regenerated starting states; the replay does not depend on it.

From the repository root, using an environment with the recorded dependencies:

```bash
python3 physical-diffusion-models/paper_figures/fig1_denoising_trajectory/replay_reverse_sde_trajectories.py --help
JAX_PLATFORMS=cuda,cpu python3 physical-diffusion-models/paper_figures/fig1_denoising_trajectory/replay_reverse_sde_trajectories.py
```

Use `JAX_PLATFORMS=cpu` on a machine without CUDA. CPU runtime and cross-platform
numerical agreement have not been benchmarked here. GPU execution must expose a CPU
device too because the diffrax progress meter uses a CPU callback.

If the archived checkpoint and references are elsewhere:

```bash
JAX_PLATFORMS=cuda,cpu python3 physical-diffusion-models/paper_figures/fig1_denoising_trajectory/replay_reverse_sde_trajectories.py \
  --checkpoint-dir /path/to/opt_per_time_plots \
  --reference-samples /path/to/original-final-samples.npy \
  --out /path/to/replay-output
```

`--reference-samples` is optional; its default is the original filename inside
`--checkpoint-dir`. Missing default reference arrays are skipped and reported;
missing explicitly requested references are an error. `--out` defaults to this
folder's `out/<SLURM_JOB_ID or local>/`; a rerun to the same output directory
replaces the replay artifacts there. Nothing is written into the checkpoint.

The current `paper_code` versions of `physical_diffusion_fns/network_fns.py` and
`helper_fns.py` supply every required function. In particular, the replay uses
linear `interpolate_parameters`, `setup_energy_fn`, `setup_overdamped_SDE`,
`create_2d_square_lattice_connectivity`, and `solve_SDE`. It passes no `step_ts`.
Do not substitute later PCHIP, knot-constrained stepping, ODE sampling, or altered
random splits when reproducing these paper samples. The original parameter tuple
order is `k_lin, k_duff, k_6, c_lin, c_optomech, c_duff, biases`.

The Slurm/Apptainer wrapper is optional:

```bash
sbatch physical-diffusion-models/paper_figures/fig1_denoising_trajectory/run_replay_neuronic.sh
```

Submit from within the repository, adding your cluster's account and partition
options. The wrapper locates the repository from the submission directory,
binds it at its actual path, and uses `container/container_image.sif` by default.
Set `PAPER_REPO_ROOT` or `PAPER_CONTAINER_IMAGE` to override these locations.
Python arguments are forwarded to the replay. Slurm logs now go to the submission
directory as `fig1_traj_replay_<job id>.out/.err`; the historical logs listed below
remain in `logs/`. Paths outside the repository may require additional Apptainer
binds via `APPTAINER_BIND`.

The environment recorded with the completed replay used JAX 0.4.33 and NumPy 2.0.1
on an NVIDIA L40. Small GPU-dependent numerical differences are expected; the
historical maximum differences below document the already completed validation.
The default five-frame strips generated by the script use reverse times
`0, 2.5, 3.5, 4.25, 5.0`; the panel choices below are additional editorial suggestions.

## Results

### 2026-11-16, Slurm job 4263277: replay done (NVIDIA L40, 1 min 41 s)

Job 4263210 failed first because the job file set `JAX_PLATFORMS=cuda`. diffrax's progress meter needs a CPU device, so the setting is now `cuda,cpu`.

**The replay reproduces the paper samples.**
- Initial states equal the saved ones exactly (max difference 0).
- Final states differ from the paper run of 2026-07-21 by at most 8.2e-4 over all 40 trajectories and 784 pixels, against a pixel range of about 3.3. For trajectory 0 the difference is 3.4e-5, for trajectory 4 it is 1.3e-4.
- Against the reproduction check of 2026-08-22 the maximum difference is 1.8e-4.
- The differences come from GPU summation order. The frames are therefore the paper's samples.
- The solver took 4,337–5,037 steps per trajectory (median 4,595).

**When the digit appears.** Read from the 0.25-step strips:
- trajectory 0: a faint ring at s ≈ 2.5, clearly a "0" by s ≈ 3.5, sharpening up to s = 5;
- trajectory 4: a ring visible at s ≈ 2.0–2.25, clear by s ≈ 3.0;
- s ≈ 0–1.75 is pure noise in both.

**Suggested Fig. 1(c) panels** (Noise / – / Emerging structure / – / Sample):
- trajectory 0: s = 0, 2.5, 3.25, 4.0, 5.0
- trajectory 4: s = 0, 2.25, 3.0, 4.0, 5.0

The single frames are `out/4263277/frame_traj{00,04}_s{…}_{fixed,autoscale}.png`. Use `autoscale` to match Fig. 4(b), and state the per-frame scaling in the caption.
