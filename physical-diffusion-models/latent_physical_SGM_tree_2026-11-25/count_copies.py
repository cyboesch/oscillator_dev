#!/usr/bin/env python3
"""How many generated samples are copies of single training images? (2026-11-29)

Measure: for every sample (normalised units; mapped to pixels, clipped to [0, 1]) the largest correlation r of its
mean-subtracted image with any training image, r_train, and with any test image, r_test. Unlike a pixel distance this
finds a copy with other brightness or contrast (the horse of the K3072 CIFAR run: distance 5.2, r_train 0.94).
Baseline: the same r_train for real test images (how similar a genuinely new image gets to the training set;
CIFAR-10's train and test sets share some near-duplicates). A sample counts as a copy when r_train >= 0.90 and
r_train - r_test >= 0.10 (it matches one training image far better than any held-out image).

Per set: the share of copies, the shares with r_train >= 0.85 / 0.90 / 0.95, the median r_train and r_test. Figure
per set: its 16 samples with the largest r_train, each above its training match.

Usage (GPU job, from this folder):
  sbatch jobs/run_gpu.sh count_copies.py --problem cifar32g --out DIR LABEL=PATH [LABEL=PATH ...]
PATH: absolute, or relative to the locked out root or to this folder's out/.
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tree_model as tm  # noqa: E402
lm = tm.lm
import jax.numpy as jnp  # noqa: E402


def unit(A):
    A = A - A.mean(1, keepdims=True)
    return A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)


def best(Xu, Ru, chunk=500):
    """For every row of Xu the largest correlation with a row of Ru and its index."""
    R = jnp.asarray(Ru, jnp.float32)
    val, idx = [], []
    for i in range(0, Xu.shape[0], chunk):
        C = jnp.asarray(Xu[i:i + chunk], jnp.float32) @ R.T
        val.append(np.asarray(jnp.max(C, axis=1)))
        idx.append(np.asarray(jnp.argmax(C, axis=1)))
    return np.concatenate(val), np.concatenate(idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="+")
    ap.add_argument("--problem", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    prob = lm.make_problem(args.problem)
    g = prob["grid"]
    cifar = lm.problem_dataset(args.problem) == "cifar"
    tr = lm.load_cifar_raw("train")[0] if cifar else lm.load_celeba_raw("train", lm.celeba_grid(args.problem))[0]
    te = lm.load_cifar_raw("test")[0] if cifar else lm.load_celeba_raw("test", lm.celeba_grid(args.problem))[0]
    tru, teu = unit(tr), unit(te)
    rng = np.random.default_rng(0)
    bi = rng.choice(te.shape[0], 2000, replace=False)
    b_tr, _ = best(teu[bi], tru)
    b_te, _ = best(teu[bi], np.delete(teu, bi, axis=0))
    lines = [f"count_copies; problem {args.problem}; {tr.shape[0]} training images, {te.shape[0]} test images",
             "copy = r_train >= 0.90 and r_train - r_test >= 0.10 (r = correlation of the mean-subtracted images)",
             f"{'set':62s} {'n':>5s} {'copies':>7s} {'r>=.85':>7s} {'r>=.90':>7s} {'r>=.95':>7s} {'med r_train':>11s} {'med r_test':>10s}"]

    def row(label, rt, re_):
        cp = (rt >= 0.90) & (rt - re_ >= 0.10)
        return (f"{label:62s} {rt.size:5d} {100 * cp.mean():6.2f}% {100 * np.mean(rt >= 0.85):6.2f}% {100 * np.mean(rt >= 0.90):6.2f}% "
                f"{100 * np.mean(rt >= 0.95):6.2f}% {np.median(rt):11.3f} {np.median(re_):10.3f}"), cp

    lines.append(row("real test images (baseline: new images against the training set)", b_tr, b_te)[0])
    for k, spec in enumerate(args.sets):
        label, path = spec.split("=", 1)
        for root in ("", lm.OUT_ROOT, os.path.join(HERE, "out")):
            if os.path.exists(os.path.join(root, path)):
                path = os.path.join(root, path)
                break
        x = np.load(path)
        x = x[np.isfinite(x).all(1) & (np.abs(x).max(1) <= 15.0)]
        P = np.clip(x * prob["std"] + prob["mean"], 0.0, 1.0)
        Pu = unit(P)
        rt, it = best(Pu, tru)
        re_, _ = best(Pu, teu)
        line, cp = row(label, rt, re_)
        lines.append(line)
        print(line, flush=True)
        o = np.argsort(-rt)[:16]
        fig, axes = plt.subplots(2, 16, figsize=(16 * 1.1, 2.6))
        for c, j in enumerate(o):
            for r_, (im, ttl) in enumerate(((P[j], f"sample {j}"), (tr[it[j]], f"train r {rt[j]:.2f}\n(test {re_[j]:.2f})"))):
                axes[r_, c].imshow(im.reshape(g, g), cmap="gray", vmin=0, vmax=1)
                axes[r_, c].set_title(ttl, fontsize=6)
                axes[r_, c].set_xticks([])
                axes[r_, c].set_yticks([])
        fig.suptitle(f"{label}: the 16 samples most similar to a training image (top) and that training image (bottom); "
                     f"copies {100 * cp.mean():.2f}% of {rt.size}", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"most-similar_{k:02d}_{label}.png"), dpi=120)
        plt.close(fig)
    with open(os.path.join(args.out, "report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:4]), flush=True)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
