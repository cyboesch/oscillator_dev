#!/usr/bin/env python3
"""Plot the first 20 ORIGINAL saved SDE final states, without JAX or retraining."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent,
                        help="Repository root containing restored artifacts")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "plots")
    args = parser.parse_args()
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    manifest = json.loads((Path(__file__).resolve().parent / "artifact-manifest.json").read_text())
    paths = [e["path"] for e in manifest["files"]
             if Path(e["path"]).name.startswith("final_states_non_smoothed_sde_")
             and Path(e["path"]).name.endswith("_trajectories_False.npy")]
    if len(paths) != 1:
        raise ValueError("Expected exactly one original final-state array")
    samples = np.load(args.root / paths[0], allow_pickle=False)
    if samples.shape != (40, 784):
        raise ValueError(f"Unexpected shape: {samples.shape}")
    args.out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 10, figsize=(15, 3))
    for i, ax in enumerate(axes.flat):
        ax.imshow(samples[i].reshape(28, 28), cmap="gray")
        ax.set_title(str(i), fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    path = args.out / "original_samples_0-19_autoscale.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(path)
    print("Original normalized samples, per-image autoscaling. For exact historic layout/clipping,")
    print("use the original sample PNGs in the restored final_plots directory.")


if __name__ == "__main__":
    main()
