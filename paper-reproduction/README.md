# Reproducing and preserving the old non-latent paper

Prepared 2026-12-31 for **Local Learning Rules for Out-of-Equilibrium Physical
Generative Models**, on `paper_code`, starting from
`5e1abad0614b40a4572b47a4551b18ebbc225e3c`.

**The original assistant-memory note was not a reproducibility package and was
outside Git.** Its unchanged text is now preserved in
[original-resubmission-note.md](original-resubmission-note.md). This directory
adds the exact available artifacts, checksums, environment capture, commands,
and limitations. A local file or local commit is not an off-cluster backup:
commit and push the intended files, then verify them from another machine.

## What is preserved, and what is still missing

| Result | Preserved source and artifacts | Reproduction status |
| --- | --- | --- |
| MNIST generated digits, called Fig. 4(b) in the November note | Original 40 final states from 2026-07-21, checkpoint, balanced dataset, original comparison PNGs | Exact original samples available; indices `0:20` are the paper's 20 samples. |
| Denoising trajectories, called Fig. 1(c) in the November note | November replay code recovered from `76a98fd`, all 40 saved trajectories, times, float64 trajectories 0 and 4, PNGs, summary | Existing replay agrees with original final states to max absolute error `8.1583e-4`; a fresh replay has not been run for this package. |
| Force-matching Gaussian-mixture comparison | Tracked notebook, settings, original embedded comparison/parameter PNGs extracted into `reference-plots/` | Training can be rerun; original numerical cache not located. Exact original scatter coordinates are not recoverable from PNGs. |
| CD1 Gaussian-mixture comparison | Tracked notebook, settings, original embedded comparison/parameter PNGs extracted into `reference-plots/` | Same missing-cache limitation; historical optimizer and caching behavior documented. |
| Execution environment | Installed-package freeze, Python/runtime details, container definition and SHA-256 | Existing container imports checked; rebuilding from the freeze has not been tested. Save the SIF separately for strongest environment preservation. |
| Manuscript | Historical `2506.19136v4.pdf` copied from Git commit `76a98fd` | Revised November manuscript not located. Its numbering differs from this older PDF. Final panel selection/assembly cannot be certified without that manuscript. |

The old arXiv v4 labels the force-matching mixture as Fig. 1, MNIST as Fig. 2,
CD1 as Fig. 3, and a coupling sweep as Fig. 4. **Use the method names to identify
results; do not assume its figure numbering matches the resubmission note.**
This package does not claim to cover every panel or coupling-sweep run of every
manuscript version. No new training or full SDE simulation was run in this audit.

## Before losing cluster access

1. Preserve this complete directory, the restored replay source directory, and
   the corrected preprocessing script in Git. `archive/` contains lossless
   artifact chunks of at most 48 MiB each; **all chunks and the manifest are
   required**. They are ordinary binary files, not Git LFS pointers. The entire
   archive is several hundred MiB; the manifest gives exact sizes and SHA-256s.
2. Run `python paper-reproduction/archive.py verify`. This reads every archive
   member and checks its original checksum, in addition to chunk checksums.
3. Commit and push from your authenticated terminal. Existing branch
   `paper_code` was verified on the remote at the source commit above before
   these new files were prepared. That verification does not mean these new
   files have been pushed.
4. Copy `container/container_image.sif` to storage outside the cluster.
   It is **7,448,678,400 bytes**, excluded by `.gitignore`, and intentionally
   absent from the split artifact archive. Its checksum is recorded in
   [environment/container-image.sha256](environment/container-image.sha256).
   The freeze permits a rebuild attempt, but preserving the actual image is
   preferable for numerical reproducibility.
5. Preserve the revised manuscript source/PDF and final assembled figure files
   if they live elsewhere. Preserve any missing original mixture caches if
   found on a laptop or another checkout.
6. On another machine, clone the pushed branch, run archive verification,
   restore the files, and check the container checksum. This is the check that
   confirms independence from cluster storage.

For the scoped changes prepared here, inspect and stage with:

```bash
git add paper-reproduction \
  physical-diffusion-models/paper_figures/fig1_denoising_trajectory/README.md \
  physical-diffusion-models/paper_figures/fig1_denoising_trajectory/replay_reverse_sde_trajectories.py \
  physical-diffusion-models/paper_figures/fig1_denoising_trajectory/run_replay_neuronic.sh \
  physical-diffusion-models/scripts/preprocess-mnist.py
git diff --cached --stat
git commit -m "Preserve old-paper reproduction instructions and artifacts"
git push origin paper_code
```

These commands do not stage the unrelated `relevant-papers/` directory. If you
prefer external storage for the large archive, record a durable download
location in this guide and preserve every chunk there before excluding it from
Git. Merely keeping the manifest or checksums does not preserve the data.

## Restore exact artifacts after cloning

Run from the repository root with Python 3.10 or newer; no scientific packages
are needed for verification or restoration:

```bash
python paper-reproduction/archive.py verify
python paper-reproduction/archive.py restore
python paper-reproduction/archive.py verify --sources .
```

Restoration recreates the original relative `data/`, `out/`, and replay-output
paths. These extracted files remain ignored by Git, while the archive chunks
are the portable copies. An existing identical file is left untouched; an
existing different file causes restoration to stop. To avoid any conflict,
use `restore --destination /path/to/empty/directory` instead.

[artifact-manifest.json](artifact-manifest.json) lists every path, byte count,
and SHA-256. [artifact-selection.json](artifact-selection.json) records the
selected source files and known omissions. The preserved trained MNIST
checkpoint has shape `(100, 545566)`, dtype `float64`, and SHA-256
`37cfe46ef805a39129c265a0c17aaf6cf2b4e3b2ec7d8f55725e1cd66c227249`.

## View the original MNIST samples without training

After restoration, use NumPy and Matplotlib:

```bash
python paper-reproduction/render_saved_samples.py
```

This creates `paper-reproduction/plots/original_samples_0-19_autoscale.png`
with index labels. It displays the original normalized states with independent
autoscaling. The archived PNGs preserve the original layout and clipping.
Their `final_plots` directory is listed explicitly in the artifact manifest.
The first two rows under “SDE sampled images” in the original grid are indices
0–19. Do not substitute the August `_reproduction_check.npy`, the `_old_rng`
plots, or an ODE output for the original July samples.

## Rerun denoising from the saved checkpoint

See the recovered and updated
[replay README](../physical-diffusion-models/paper_figures/fig1_denoising_trajectory/README.md)
for paths, panel times, CLI overrides and provenance. The replay reads the
checkpoint and original final states; it does not require the MNIST dataset.
It retains the original RNG splitting, raw linear parameter interpolation,
SRA1 solver, float64 arithmetic and **no forced `step_ts`**.

With the saved Apptainer image and a CUDA GPU, from repository root:

```bash
apptainer exec --cleanenv --nv --bind "$PWD:/workspace" --pwd /workspace \
  container/container_image.sif \
  env JAX_PLATFORMS=cuda,cpu MPLBACKEND=Agg \
  python physical-diffusion-models/paper_figures/fig1_denoising_trajectory/replay_reverse_sde_trajectories.py \
  --out /workspace/physical-diffusion-models/paper_figures/fig1_denoising_trajectory/out/fresh_replay
```

Use a new output directory for each run. Both CUDA and CPU JAX backends must
be available because the historical progress callback uses the CPU backend.
CPU imports passed, but CPU-only integration performance and numerical
agreement have not been validated. GPU/driver/library differences can change
adaptive integration results; use saved originals for exact historic samples.

## Retrain the MNIST model

The preserved dataset is
`physical-diffusion-models/data/MNIST/mnist_labels_[0, 1]_resolution_(28, 28)_balanced_True.npy`,
shape `(11846, 784)`, dtype `float32`. Preserve its ordering for reproducibility.
The original preprocessing uses TFDS's MNIST training split, labels `[0,1]`,
28×28 linear resizing, no subsampling, and class balancing/shuffling with
NumPy seed 42. The preprocessing default has been corrected from four digits
to `[0,1]` to match this branch's training script. Re-downloading/preprocessing
is unnecessary when the archived dataset is restored, and a new dataset must
be compared to its manifest hash before claiming identical input.

In the captured environment, run directly (legacy `run-mnist-*` wrappers and
Makefile targets contain obsolete cluster paths):

```bash
# Optional: regenerate data only if the preserved dataset is unavailable.
# python physical-diffusion-models/scripts/preprocess-mnist.py

MPLBACKEND=Agg python physical-diffusion-models/scripts/physical_diffusion_model_MNIST.py
```

For Apptainer, prefix the Python command with the same `apptainer exec --nv`
invocation as above. This is a substantial training run, not a quick plot
command. The driver uses **today's date** for its output directory and does not
automatically read the original `2026_07_08` checkpoint. Run in a fresh clone
or otherwise ensure its newly selected output directory is empty. A rerun on
the same date may resume a partial run. Resume restores parameter/time-index
files but does not restore optimizer random-key progression, so interrupted
and uninterrupted retraining are not guaranteed to be identical.

Paper settings in the current driver:

| Setting | Value |
| --- | --- |
| Master seed / reverse seed | 1 / derived from the master key (`None` override) |
| Input | Balanced digits 0 and 1; 28×28; Gaussian noise SD 0.01; global standardization; rescaling 1 |
| Network | 784 oscillators; neighbor-coupling setting 14; sixth-order Duffing local/coupling model |
| Initial coefficients | `k_lin=k_6=c_lin=1`; `k_duff=c_optomech=c_duff=biases=0` |
| Temperature / forward time / sigma | 0.02 / 5 / 1 |
| Training slices | 100 linear times; optimize from forward time 5 down to 0 |
| Learning rate | Reversed linear schedule: 0.002 at time 5 to 0.00002 at time 0; decay 0.95 every 6000 epochs |
| Optimization | Up to 100000 epochs/slice; batch 512; window 1000; tolerance 0.001; reversed patience schedule 100 to 300 |
| Sextic floor | 0.01 in the optimizer |
| Reverse SDE | 40 trajectories; SRA1; `dt0=1e-8`; `rtol=1e-4`; `atol=1e-6`; Brownian tolerance `1e-12`; raw interpolated parameters |

Do not “fix” historical optimization or random-key behavior while attempting
to reproduce these results. Document improvements as separate experiments.

## Rerun the two Gaussian-mixture examples

Use [mixture-figures.md](mixture-figures.md) for exact parameters, historical
paths, source-cell execution commands and cache/optimizer caveats. Their
notebooks are tracked on `paper_code`; do not clear the embedded reference
outputs. The independent source-cell runner needs no Jupyter installation.
It runs through the final comparison, excluding the extra temperature sweep,
and preserves new numerical outputs for future use.

## Environment and validation

Read [environment/README.md](environment/README.md). The installed environment
was captured from the actual 7.45 GB SIF, not inferred only from the original
requirements file. Scientific imports passed in that image using the CPU.
The guide records the untested rebuild path and missing notebook packages.

The final preservation checks are recorded in `VALIDATION.md`. Full retraining,
new GPU replay, final manuscript panel matching, and a remote fresh-clone test
must not be inferred from archive/CLI/import checks.
