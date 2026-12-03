#!/usr/bin/env python3
"""Loss on held-out images against training images, for runs of the old architecture (2026-11-29).

The trainer's stored "validation" loss is measured on noised TRAINING images (train_latent.py: src = data). This
script evaluates the same per-sample implicit score-matching loss of a run's slices on (a) training images and (b)
test images the model never saw, with the same noise draws for every run, so that runs compare paired. A model that
fits training images much better than test images has started to memorise.

Usage (GPU job, from this folder): sbatch jobs/run_gpu.sh heldout_loss.py LABEL=RUN [LABEL=RUN ...] [--slices "60 80 90 99"]
The first run is the reference. Runs: folders of the locked out root or of this folder's out/, or absolute paths.
A run with tables J (a tree run) is evaluated with the tree's loss; parameters come from the run's slice files, or
from its history files when it keeps no slices.
"""
import argparse
import json
import os
import sys

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tree_model as tm  # noqa: E402
lm = tm.lm
T = lm.TEMP
KEYS = ("theta", "W", "b", "Q", "wl", "bl")
HARM = ("V", "c")                                # harmonic modes (train_latent.py --harmonic), if the run has them


def find(run):
    for root in ("", lm.OUT_ROOT, os.path.join(HERE, "out")):
        p = os.path.join(root, run)
        if os.path.exists(os.path.join(p, "config.json")):
            return p
    raise SystemExit(f"run {run} not found")


_HIST = {}


def slice_params(run_dir, k):
    """{name: array} of slice k: the slice file, or row k of the history files."""
    f = os.path.join(run_dir, "slices", f"slice_{k:03d}.npz")
    if os.path.exists(f):
        with np.load(f) as z:
            return {n: z[n] for n in z.files if n in KEYS or n in HARM or n in tm.J_KEYS or any(n in ks for ks in lm.PATCH_SETS)}
    if run_dir not in _HIST:
        with np.load(os.path.join(run_dir, "hidden_history.npz")) as z:
            _HIST[run_dir] = ({n: np.asarray(z[n]) for n in z.files if n != "t"},
                              np.load(os.path.join(run_dir, "params_history.npy")))
    hid, th = _HIST[run_dir]
    return dict({n: v[k] for n, v in hid.items()}, theta=th[k])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--slices", default="60 80 90 99")
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=256)
    args = ap.parse_args()
    runs = [(r.split("=", 1)[0], find(r.split("=", 1)[1])) for r in args.runs]
    cfg = json.load(open(os.path.join(runs[0][1], "config.json")))
    problem = cfg["problem"]
    prob = lm.make_problem(problem, radius=cfg.get("radius"), neighbourhood=cfg.get("neighbourhood", "chebyshev"))
    vis = lm.make_visible(prob["conn"], prob["n"], "stencil", lm.parse_pair_terms(cfg.get("pair_terms", "all")), sextic=False)
    rng = np.random.default_rng(0)
    train = np.asarray(prob["data"])
    tr = train[rng.choice(train.shape[0], args.n, replace=False)]
    raw = lm.load_cifar_raw("test")[0] if lm.problem_dataset(problem) == "cifar" else lm.load_celeba_raw("test", lm.celeba_grid(problem))[0]
    te = raw[rng.choice(raw.shape[0], args.n, replace=False)]
    te = (te + lm.STD_ADDED_NOISE * rng.standard_normal(te.shape) - prob["mean"]) / prob["std"]
    taus = lm.forward_time_pts()
    print(f"{problem}: {args.n} training and {args.n} test images, the same noise for every run; loss per sample "
          f"(implicit score matching), mean; 'gap' = test - train", flush=True)
    for k in [int(s) for s in args.slices.split()]:
        t = float(taus[k])
        e = np.exp(-t)
        eps = np.sqrt(T * (1.0 - e * e)) * np.asarray(jr.normal(jr.PRNGKey(k), (args.n, prob["n"])))
        sets = {"train": jnp.asarray(e * tr + eps), "test": jnp.asarray(e * te + eps)}
        ref = None
        print(f"--- slice {k}, t = {t:.3f}", flush=True)
        for label, run in runs:
            c = json.load(open(os.path.join(run, "config.json")))
            z = slice_params(run, k)
            on = [c.get("patch_on_slice") or 0, c.get("patch2_on_slice") or 0, c.get("patch2_on_slice") or 0]
            p = {n: jnp.asarray(z[n]) for n in KEYS}
            p.update({n: jnp.asarray(z[n]) for n in HARM if n in z})   # lm's loss adds the modes when 'V' is present
            tree = False
            for i, ks in enumerate(lm.PATCH_SETS):
                if ks[0] in z and k >= on[i]:
                    p.update({n: jnp.asarray(z[n]) for n in ks if n in z})
                    if tm.J_KEYS[i] in z:
                        p[tm.J_KEYS[i]] = jnp.asarray(z[tm.J_KEYS[i]], jnp.float64)
                        tree = True
            if tree and 'V' in p:
                raise SystemExit(f'{label}: a tree run with harmonic modes is not supported')
            f = jax.jit(tm.make_tree_loss_per_sample(vis, T, True) if tree
                        else lm.make_loss_per_sample(vis, T, int(c["K"]), "potts", True))
            v = {s: np.concatenate([np.asarray(f(p, X[i:i + args.chunk])) for i in range(0, args.n, args.chunk)]) for s, X in sets.items()}
            if ref is None:
                ref = v
            d = {s: v[s] - ref[s] for s in v}
            se = lambda a: a.std() / np.sqrt(a.size)   # noqa: E731
            print(f"  {label:34s} train {v['train'].mean():11.1f}  test {v['test'].mean():11.1f}  gap {v['test'].mean() - v['train'].mean():+9.1f}"
                  f"   against the first run: train {d['train'].mean():+10.1f} +- {se(d['train']):.1f}, test {d['test'].mean():+10.1f} +- {se(d['test']):.1f}", flush=True)
            del f, p


if __name__ == "__main__":
    main()
