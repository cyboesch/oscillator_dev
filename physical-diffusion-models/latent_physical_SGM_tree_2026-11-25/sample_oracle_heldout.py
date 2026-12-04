#!/usr/bin/env python3
"""sample_latent.py --oracle-start K from HELD-OUT test images instead of training images (2026-12-03; the user asked:
can the model also denoise images it was not trained on?).

--oracle-start K starts the reverse process at slice K from the exact forward distribution,
x = e^-t x0 + sqrt(T (1 - e^-2t)) xi, with x0 drawn from the run's training images. This wrapper changes only where x0
comes from: the problem's test split (CIFAR: cifar_gray32_test, 10,000 images; CelebA: the test partition), prepared
exactly like the training images (the same added pixel noise SD and the TRAINING set's mean and std). Everything else
is sample_tree.py / sample_latent.py unchanged (so tree runs and shared-dictionary runs work as usual): the choice of
the n images and the noise xi use the sampler's fixed seed, so every run and every K starts from the same test images.

Files: samples/sde_base_n<N>_heldout-test-images_oracle<K>[_q1].npy (the suffix is set here; the manifest's
'oracle_start' entry is corrected to say test images).

Usage (GPU job, from this folder), the arguments of sample_tree.py plus:
  --locked-root      the run is in the locked out folder (out/latent_physical_SGM/); samples are written there
  sbatch jobs/run_gpu.sh sample_oracle_heldout.py --run RUN --n 2000 --chunk 250 --oracle-start 60 --quench 1
"""
import json
import os
import sys

import numpy as np

LOCKED_ROOT = "--locked-root" in sys.argv
if LOCKED_ROOT:
    sys.argv.remove("--locked-root")
if "--stem-suffix" in sys.argv or "--oracle-start" not in sys.argv:
    raise SystemExit("sample_oracle_heldout.py needs --oracle-start K and sets the file suffix itself")
SUFFIX = "_heldout-test-images"
sys.argv += ["--stem-suffix", SUFFIX]

import sample_tree as st  # noqa: E402  (patches sample_latent for tree / shared runs; run root = this folder's out/)

lm, sl = st.lm, st.sl
TREE_ROOT = lm.OUT_ROOT
if LOCKED_ROOT:
    lm.OUT_ROOT = os.path.join(lm.PKG, "out", "latent_physical_SGM")

_make_problem = lm.make_problem
USED = {}


def make_problem_heldout(problem, *a, **kw):
    """lm.make_problem with 'data' (and 'labels') replaced by the test split, normalised with the training set's mean
    and std after the same added pixel noise (fixed seed: the same images for every run)."""
    prob = dict(_make_problem(problem, *a, **kw))
    ds = lm.problem_dataset(problem)
    if ds == "cifar":
        raw = lm.load_cifar_raw("test")[0]
    elif ds == "celeba":
        raw = lm.load_celeba_raw("test", lm.celeba_grid(problem))[0]
    else:
        raise SystemExit(f"sample_oracle_heldout: no test split wired for {problem}")
    raw = np.asarray(raw, dtype=np.float64)
    rng = np.random.default_rng(20261203)
    te = (raw + lm.STD_ADDED_NOISE * rng.standard_normal(raw.shape) - np.asarray(prob["mean"])) / np.asarray(prob["std"])
    tr = np.asarray(prob["data"])
    if te.shape[1:] != tr.shape[1:]:
        raise SystemExit(f"test images {te.shape} do not match the training images {tr.shape}")
    USED.update(problem=problem, n_test=int(te.shape[0]), mean=float(te.mean()), std=float(te.std()),
                train_mean=float(tr.mean()), train_std=float(tr.std()))
    print(f"sample_oracle_heldout: x0 from {te.shape[0]} held-out TEST images of {problem} (normalised mean {te.mean():+.4f}, "
          f"std {te.std():.4f}; training images {tr.mean():+.4f}, {tr.std():.4f})", flush=True)
    prob["data"] = te
    prob["labels"] = np.zeros(te.shape[0], np.int64)
    return prob


lm.make_problem = make_problem_heldout


def fix_manifests(run, n, sampler="sde", set_name="base"):
    """The sampler's manifest says 'training images': correct it."""
    k = int(sys.argv[sys.argv.index("--oracle-start") + 1])
    stem = os.path.join(lm.OUT_ROOT, run, "samples", f"{sampler}_{set_name}_n{n}{SUFFIX}_oracle{k}")
    p = stem + ".json"
    if not os.path.exists(p):
        print(f"sample_oracle_heldout: no manifest {p} to correct", flush=True)
        return
    with open(p) as f:
        m = json.load(f)
    if isinstance(m.get("oracle_start"), dict):
        m["oracle_start"]["x0"] = "held-out TEST images (sample_oracle_heldout.py; pixel-noise seed 20261203), rng 12345"
        m["oracle_start"]["heldout"] = USED
        tmp = p + ".tmp"
        with open(tmp, "w") as f:
            json.dump(m, f, indent=1)
        os.replace(tmp, p)
        print(f"sample_oracle_heldout: manifest corrected ({p})", flush=True)


if __name__ == "__main__":
    def _arg(flag, default):
        return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default
    try:
        sl.main()
    finally:
        if USED:
            fix_manifests(_arg("--run", ""), int(_arg("--n", "0")), _arg("--sampler", "sde"), _arg("--set", "base"))
