# Reproducing the Gaussian-mixture figures

This guide records the code on `paper_code` at commit `5e1abad` and its saved notebook outputs. It covers the old, non-latent paper, *Local Learning Rules for Out-of-Equilibrium Physical Generative Models*. No training or SDE calculation was rerun during this audit.

## Which notebook makes which result?

| Result | Notebook under `physical-diffusion-models/notebooks/` |
| --- | --- |
| Force-matching Gaussian mixture: generated samples, marginals, learned energy, equilibrium comparison | `sampling-from-gaussian-mixture_current_paper_SM_local_R1_hyperParameterSearch.ipynb` |
| CD1 Gaussian mixture: the corresponding six-panel comparison | `sampling-from-gaussian-mixture_current_paper_CD1_R1.ipynb` |
| Analytical-gradient checks | `Gradient_Tests.ipynb` |

Figure numbering depends on the manuscript version. The resubmission memory calls the mixture plots Figures 2/3 and the MNIST samples Figure 4(b). In contrast, the archived `current-paper-prl-rejected/2506.19136v4.pdf` at commit `76a98fd` labels force matching Figure 1, MNIST Figure 2, CD1 Figure 3, and the coupling sweep Figure 4. Match the methods and panels, not just a figure number.

Both mixture notebooks save the six-panel plot in zero-based code-cell index **27**. Their tracked notebook JSON includes its original PNG output, at output index **1**. The parameter-evolution figure is in cell **21**, output index **0**. These embedded images are already preserved by preserving the notebook files with their outputs intact.

## Common physical problem and numerical settings

Both notebooks enable JAX float64, initialize `jax.random.PRNGKey(0)`, and split it into target-sampling, optimization, and reverse-SDE keys with `jr.split(master_key, 3)`.

| Setting | Value |
| --- | --- |
| Dimension; oscillators | 2; 2 |
| Training target samples | 10,000 |
| Mixture weights | `[0.6, 0.4]` |
| Means | `[[1.0, 0.5], [-1.0, -0.5]]` |
| Covariances | `0.001 * I` for each component |
| Connectivity | one edge, `[[0, 1]]` |
| Initial local quadratic coefficients | `[-1, -1]` |
| Initial local quartic and sextic coefficients | `[1, 1]` each |
| Initial linear, optomechanical, and Duffing edge coefficients | zero |
| Initial biases | zero |
| Sextic positivity floor in optimizer | `0.01` |
| Forward duration | `5.0` |
| Forward Gaussian scale | `1.0` |
| Interpolation | piecewise linear, `interpolate_parameters` using `jnp.interp` |
| Reverse trajectories | 2,000 |
| Saved times per reverse trajectory | 100 |
| Initial reverse solver step | `1e-8` |
| Reverse solver tolerances | `atol=1e-2`, `rtol=1e-3` |
| Brownian-tree tolerance | `1e-12` |
| Solver | Diffrax `SRA1`, `PIDController`, `VirtualBrownianTree` with `SpaceTimeLevyArea` |

The notebooks contain an unused `N_mixgauss = 3`; the actual supplied weights, means, and covariances define **two** components.

## Force matching

| Setting | Value |
| --- | --- |
| Temperature | `0.1` |
| Training times | 5 equally spaced points from 0 to 5 |
| Loss/gradient | `setup_force_matching_LOSS_and_GRADIENT_per_batch_analytical`, `k_b=1`, `T=Temp` |
| Initial learning rate | `0.1` |
| Optimizer | Adam; exponential decay `0.99` per 10 steps, continuous |
| Maximum epochs per time point | 100,000 |
| Batch size | 10,000 |
| Early-stopping window / relative tolerance / patience | `50 / 0.1 / 10` |
| Recorded stopping epoch at each of 5 times | 1,000 |
| Reverse initial states | `sqrt(Temp) * jr.normal(subkey_initial, (2000, 2))` |
| Reverse energy parameters | `2 * params_interpolator(5 - t) - forward_params` |
| Equilibrium initial state | `[0, 0]` |
| Equilibrium duration | `2000 * 5 * 0.00001 = 0.1` |
| Equilibrium saved points | 2,000 |

Recorded original run directory, relative to `physical-diffusion-models/`:

```text
out/2026_07_07/mixture_of_2_gaussians_in_2d/Network_with_6th_order_local_and_duffing_coupling_energy/Temp_0.1/t_forward_5.0_n_timesteps_5_lr_0.1_epochs_100000_batch_10000_window_50_tol_0.1_patience_10/
```

The notebook can load or save:

- `params_history.npy`: trained parameters, expected shape `(5, 11)`.
- `SGM_samples_num_trajectories_2000_atol_0.01_rtol_0.001.npy`: reverse-process final states, expected shape `(2000, 2)`.
- `equilibrium_sampling_fraction_1e-05.npy`: static-chain samples, expected shape `(2000, 2)`.
- `final_plots/fig_2D_mixture_comparison_SGM_vs_ES_Temp_0.1_num_traj_2000_atol_0.01_rtol_0.001.png`.
- `final_plots/parameter_evolution_over_time.png` and optimization plots.

The temperature-search cells 30–31 are supplemental analysis, not needed for the six-panel plot. A single notebook run evaluates only the selected `Temp`; it does not run a temperature sweep. The saved notebook output says the aggregate plot used temperatures `0.01`, `0.1`, and `0.75`. Those records lived under `out/2026_07_07/hyperparameter_op/mixture_of_2_gaussians_in_2d/weights_[0.6 0.4]_means_[ 1.   0.5 -1.  -0.5]_covs_[0.001 0.    0.    0.001 0.001 0.    0.    0.001]/`.

## CD1

| Setting | Value |
| --- | --- |
| Temperature | `0.01` |
| Training times | 10 equally spaced points from 0 to 5 |
| CD1 step | `0.0001` |
| CD1 noise samples | 3,000 |
| Training gradient | negative `CD1_gradient`, with `D=Temp` |
| Loss used to select best iterate | ordinary score-matching loss, corresponding to `kBT=1` |
| Effective initial learning rate | **`0.01`**; the later optimization cell overrides the earlier `0.01 * Temp` assignment |
| Optimizer | Adam; exponential decay `0.99` per 10 steps, continuous |
| Maximum epochs per time point | 100,000 |
| Batch size | 2,048 |
| Early-stopping window / relative tolerance / patience | `100 / 0.001 / 20` |
| Recorded stopping epoch at each of 10 times | 2,000 |
| Reverse initial states | `sample_forward_process(5, 2000, sigma_final=1, D=Temp, samples0=samples_target, key=subkey_initial)` |
| Reverse energy parameters | `2 * params_interpolator(5 - t) - forward_params` |
| Sampling smoothing | **disabled**, `use_smoothed_params=False` |
| Equilibrium initial state | `[0, 0]` |
| Equilibrium duration | `0.1 * 2000 * 5 = 1000.0` |
| Equilibrium saved points | 2,000 |

The smoothing cell still computes a Savitzky–Golay-smoothed curve for the parameter plot (effective window 9, order 3); reverse sampling uses the unsmoothed parameters.

Recorded original run directory, relative to `physical-diffusion-models/`:

```text
out/2026_07_06/mixture_of_2_gaussians_in_2d/Network_with_6th_order_local_and_duffing_coupling_energy_trained_w_CD1/CD1_dt_0.0001_CD1_num_noise_samples_3000_temp_0.01_exp_time_pts_False_t_forward_5.0_n_timesteps_10_sigma_forward_1.0_lr_0.01_epochs_100000_batch_2048_window_100_tol_0.001_patience_20/
```

The notebook writes:

- `params_history.npy`: trained parameters, expected shape `(10, 11)`.
- `sde_samples_direct.npy`: static-chain samples.
- `aaa_final_plots/fig_2D_mixture_comparison_SGM_vs_ES_Temp_0.01_num_traj_2000_atol_0.01_rtol_0.001.png`.
- `aaa_final_plots/parameter_evolution_over_time.png`.

**The original CD1 notebook does not save its reverse-process final states to an array file.** It always retrains because the parameter-cache loading code is commented out. Its equilibrium cache check reads `sde_samples_direct_simT_1000.0.npy`, while its save call writes `sde_samples_direct.npy`; therefore that cache will not be reused automatically. Its global `save_fig=False` suppresses several intermediate plots, but the parameter-evolution and six-panel plotting calls still save their outputs.

## Rerunning

Use the preserved numerical environment described in the main reproduction guide. The notebook metadata records Python **3.10.12**. `container/requirements.txt` pins JAX, JAXlib, Diffrax, Equinox, Optax, NumPy, SciPy, and Matplotlib. Do not silently upgrade the numerical stack when judging exact agreement.

The supplied `run_mixture.py` uses Python's standard-library JSON reader and compiler to execute the original notebook code cells through cell 27. It needs the scientific packages used by those cells, but **does not require Jupyter or nbconvert**. It skips the later temperature-search analysis, sets the notebook working directory correctly, and selects the noninteractive Matplotlib Agg backend. Both notebooks generate their synthetic target samples internally; they do not need MNIST or another external dataset.

First, from the repository root, perform the inexpensive source checks:

```bash
python paper-reproduction/run_mixture.py force-matching --check
python paper-reproduction/run_mixture.py cd1 --check
```

`--check` compiles and lists the source cells without importing scientific packages, executing notebook code, or writing files. Both source checks passed during this audit. They do not establish numerical reproducibility.

To train and sample:

```bash
python paper-reproduction/run_mixture.py force-matching
python paper-reproduction/run_mixture.py cd1
```

These are full experiments, not smoke tests. Each uses a unique output tree such as `physical-diffusion-models/out/2026_12_31_reproduction_cd1_120000_abcdef12/`. The executor replaces only the notebook's date-based output label; its scientific source and PRNG sequence remain unchanged. For a recognizable custom label, append `--run-label 2026_12_31_reproduction_cd1_first`. An existing target tree is always refused, including one left by an interrupted run, so partial caches cannot change the PRNG sequence. Choose a new label for each attempt.

Preserve the **entire printed run directory**, which contains the notebook's normal plots and outputs plus:

- `source_notebook.ipynb`: the exact original notebook bytes, including historical outputs, as an input snapshot; it is **not** an executed-results notebook.
- `run_metadata.json`: notebook and cell-source hashes, library-source hashes, package versions, runtime settings, status, and output-array checksums.
- `reproduction_artifacts/params_history.npy`: the final learned parameter schedule.
- `reproduction_artifacts/reverse_final_states.npy`: all 2,000 final reverse samples, including the CD1 samples that the original notebook otherwise did not save.
- `reproduction_artifacts/equilibrium_samples.npy`: the static-chain samples.

The metadata's `settings_at_end` records the final namespace; `t1` and `dt0` have been overwritten by the equilibrium cell. The unchanged source snapshot records the earlier reverse-sampler settings. Failed runs retain their source snapshot and error metadata, when execution reached the notebook stage. No complete training or sampling run was performed during this audit.

For interactive use, launch Jupyter with the notebook working directory set to `physical-diffusion-models/notebooks/`, restart the kernel, and run cells in order. The relative `sys.path.append("..")` and `../out` paths require this working directory. Interactive use retains the original date-based cache behavior described below.

For exact historical replay, use an untouched original checkpoint/sample archive when one is available. For a fresh numerical run, choose a new empty output folder and a fresh kernel. In the force-matching notebook, a cached reverse-sample file bypasses a random-key split; if the equilibrium cache is then missing, its new trajectory uses a different key than a completely fresh run. Mixing cached and freshly computed stages is therefore not equivalent to rerunning every stage.

## Preservation status and known limits

At audit time, neither original July 6/7 mixture directory existed under `physical-diffusion-models/out/`. A filename search across that output tree and `projects/physical-diffusion-models/out/` found no surviving paths containing `mixture_of_2_gaussians_in_2d`. Thus the notebook outputs are available, but the original mixture parameter/sample arrays were **not located** in those cluster output trees. Do not claim the archive contains these missing arrays. If another machine holds them, copy both complete run directories above before retiring it.

The global ignore rules exclude `out/` and `*.png`, so rerun results are not automatically saved by committing code. Preserve notebook outputs and explicitly archive numerical results. Saving an image alone does not preserve the underlying trained parameters or samples.

The current `run_optimization` implementation initializes `best_moving_avg = inf` and computes `(best_moving_avg - current_moving_avg) / abs(best_moving_avg)` before setting a finite baseline. That yields NaN on the first comparison and prevents this baseline from updating. The saved logs show stopping at epoch 1000 (force matching) and 2000 (CD1), consistent with that behavior. Fixing it would change the historical training procedure; do not change it silently while trying to reproduce these figures.

The best-iterate selection also compares a loss evaluated before the parameter update while storing the updated/projected parameters. These implementation details, numerical package versions, PRNG key splitting, cache state, and hardware can affect exact numerical agreement. This guide preserves the observed procedure; it does not certify bitwise reproducibility on a new machine.
