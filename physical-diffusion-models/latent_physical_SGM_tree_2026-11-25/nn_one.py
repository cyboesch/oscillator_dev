#!/usr/bin/env python3
"""Nearest training images of ONE generated sample (2026-11-29; the user: "check what is the closest training image
to this one ... whether this is just memorized or actually generated").

For sample INDEX of a sample file (normalised units; mapped to pixels x * std + mean, clipped to [0, 1]): its
Euclidean pixel distance to every training image and every test image, and, so that a copy with other brightness
or contrast is not missed, the correlation of the mean-subtracted images. Figure: the sample, its 8 nearest training
images by distance, its 4 by correlation, and its 4 nearest test images. Baseline: how close real test images come to
the training set (median and percentiles of the nearest-training-image distance of 2000 test images).

Usage (CPU job, from this folder): sbatch jobs/run_cpu.sh nn_one.py --problem cifar32g --samples PATH --index 61 --out PNG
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--index", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    prob = lm.make_problem(args.problem)
    g = prob["grid"]
    cifar = lm.problem_dataset(args.problem) == "cifar"
    tr = lm.load_cifar_raw("train")[0] if cifar else lm.load_celeba_raw("train", lm.celeba_grid(args.problem))[0]
    te = lm.load_cifar_raw("test")[0] if cifar else lm.load_celeba_raw("test", lm.celeba_grid(args.problem))[0]
    path = args.samples if os.path.isabs(args.samples) else os.path.join(lm.OUT_ROOT, args.samples)
    X = np.clip(np.load(path)[args.index] * prob["std"] + prob["mean"], 0.0, 1.0)

    def dist(A, x):
        return np.sqrt(np.maximum(np.sum(A * A, 1) - 2.0 * A @ x + x @ x, 0.0))

    def corr(A, x):
        a, b = A - A.mean(1, keepdims=True), x - x.mean()
        return (a @ b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b) + 1e-12)

    rng = np.random.default_rng(0)
    base = np.array([dist(tr, t).min() for t in te[rng.choice(te.shape[0], 2000, replace=False)]])
    print(f"baseline, real test image -> nearest training image ({tr.shape[0]} training images): median {np.median(base):.2f}, "
          f"5th pct {np.percentile(base, 5):.2f}, 1st pct {np.percentile(base, 1):.2f}, min {base.min():.2f}", flush=True)
    fig, axes = plt.subplots(len(args.index), 17, figsize=(17 * 1.25, len(args.index) * 1.7), squeeze=False)
    for r, (i, x) in enumerate(zip(args.index, X)):
        d_tr, d_te, c_tr = dist(tr, x), dist(te, x), corr(tr, x)
        o_d, o_c, o_t = np.argsort(d_tr)[:8], np.argsort(-c_tr)[:4], np.argsort(d_te)[:4]
        print(f"sample {i}: nearest training images by distance {[(int(j), round(float(d_tr[j]), 2)) for j in o_d[:5]]}; "
              f"nearest test image {d_te[o_t[0]]:.2f}; share of real test images that come closer to the training set "
              f"{100 * np.mean(base < d_tr[o_d[0]]):.1f}%; best correlation with a training image {c_tr[o_c[0]]:.3f} "
              f"(image {int(o_c[0])}; with a test image {corr(te, x).max():.3f})", flush=True)
        tiles = [(x, f"sample {i}")] + [(tr[j], f"train d {d_tr[j]:.2f}") for j in o_d] \
            + [(tr[j], f"train r {c_tr[j]:.2f}") for j in o_c] + [(te[j], f"test d {d_te[j]:.2f}") for j in o_t]
        for ax, (im, ttl) in zip(axes[r], tiles):
            ax.imshow(im.reshape(g, g), cmap="gray", vmin=0, vmax=1)
            ax.set_title(ttl, fontsize=7)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"{args.label}: a generated sample, its 8 nearest training images by pixel distance (d), its 4 by correlation "
                 f"(r), and its 4 nearest test images. Real test images come within d = {np.median(base):.1f} (median) / "
                 f"{np.percentile(base, 5):.1f} (5th pct) of the training set.", fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
