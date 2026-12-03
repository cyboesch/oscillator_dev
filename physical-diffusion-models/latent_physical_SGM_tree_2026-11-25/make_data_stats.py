#!/usr/bin/env python3
"""Build (or check) the data statistics cache of a problem: mean and eigen-decomposition of the covariance of the
training images (sample_latent.data_stats; out/latent_physical_SGM/data_stats/<problem>.npz), which
train_latent.py --harmonic needs. Run once before several trainings start at the same time.
Usage (CPU job, from this folder): sbatch --mem=32G jobs/run_cpu.sh make_data_stats.py cifar32g"""
import sys

import numpy as np

import tree_model as tm  # noqa: F401  (puts the locked folder on the path)
import sample_latent as sl

st = sl.data_stats(sys.argv[1])
lam = np.asarray(st["lam"])
cum = np.cumsum(lam) / lam.sum()
print(f"{sys.argv[1]}: {st['path']} (recomputed {st['recomputed']}), {int(st['n_images'])} images, {lam.size} pixels")
print("eigenvalues 1, 2, 4, 16, 64, 256, last:", ", ".join(f"{lam[i]:.4g}" for i in (0, 1, 3, 15, 63, 255, lam.size - 1)))
print("share of the variance in the first 1 / 4 / 16 / 64 / 256 principal components:",
      " / ".join(f"{100 * cum[i]:.1f}%" for i in (0, 3, 15, 63, 255)))
