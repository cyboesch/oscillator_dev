# Paper runtime preservation

These files describe the **existing** `container/container_image.sif` used by the
paper code. They were captured during the December 31, 2026 preservation audit.
They do not establish that a newly rebuilt environment reproduces the results.

| File | Contents |
| --- | --- |
| `requirements-container-freeze.txt` | All installed Python package versions, including pip and transitive dependencies, from `python3 -m pip freeze --all` inside the SIF |
| `runtime.json` | Python version, package metadata, host kernel/platform observed from the container, Apptainer version, and image size |
| `container-definition.def` | Original embedded definition, retrieved with `apptainer inspect --deffile` |
| `container-image.sha256` | SHA-256 of the existing SIF; verify from the repository root with `sha256sum -c paper-reproduction/environment/container-image.sha256` |

The image is **7,448,678,400 bytes** (about 6.94 GiB). It is ignored by Git's
`*.sif` rule and must be copied off the cluster separately. The small files here
record its environment; they do not contain the image or its binary dependencies.
Keep the SIF if exact replay matters. The embedded recipe uses an unpinned Ubuntu
22.04 image tag and unpinned apt packages, and rebuilding the old recipe alone
does not freeze the operating-system or transitive Python dependencies.

## Verified versions

The existing SIF contains Python **3.10.12**, JAX/JAXlib **0.4.33**, Diffrax
**0.6.0**, Equinox **0.11.5**, Optax **0.2.4**, NumPy **2.0.1**, SciPy
**1.14.0**, Matplotlib **3.9.1.post1**, TensorFlow **2.18.0**, and
TensorFlow Datasets **4.9.7**. The full list is in the capture files.

There is a concrete difference from `container/requirements.txt`: the existing
image has **psutil 7.0.0**, while the recipe pins **5.9.8**. Previously unpinned
dependencies include Chex **0.1.89**, Lineax **0.0.7**, Optimistix **0.0.7**, and
Jaxtyping **0.3.2**. The capture also pins the installed CUDA plugin and NVIDIA
Python wheel versions.

No JupyterLab, notebook, ipykernel, nbconvert, or nbformat is installed in the SIF.
The repository's notebooks therefore need a separate notebook frontend/kernel
setup, or execution of their source cells as Python. This is separate from the
scientific package environment. No TeX executables were found; the current paper
plotting code does not request Matplotlib's `usetex` mode.

## Portable invocation

Run from the repository root. The bind mount makes the code and restored data
available at a stable path. For GPU execution on a machine with an appropriate
NVIDIA driver and Apptainer:

```bash
apptainer exec --cleanenv --nv \
  --bind "$PWD/physical-diffusion-models:/physical-diffusion-models" \
  container/container_image.sif \
  env JAX_PLATFORMS=cuda,cpu MPLBACKEND=Agg \
  python3 /physical-diffusion-models/scripts/physical_diffusion_model_MNIST.py
```

This command runs the training/sampling script, **not** a checkpoint-only replay.
The unmodified script creates an output directory using the execution date, so
it does not automatically load the July 8 paper checkpoint. Follow the main
reproduction guide for checkpoint replay and for training configuration.

For CPU execution omit `--nv` and use `env JAX_PLATFORMS=cpu MPLBACKEND=Agg`.
Full MNIST optimization can be expensive on a CPU. Different devices and
numerical libraries may change adaptive-solver trajectories and optimization;
preserve the reference samples and checkpoints alongside the code.

Avoid the old `physical-diffusion-models/run-mnist-*` wrappers: they hardcode
`/n/fs/gen-osc`, and the generation wrapper names a script absent from this
branch. Several `container/Makefile` run targets are also obsolete. The Slurm
scripts require site-specific account/partition/resource edits. In addition,
the generation Slurm wrapper unconditionally resets `JAX_PLATFORMS=cuda,cpu`
after its GPU health check, overriding its own CPU fallback decision.

## Rebuilding as a fallback

The full freeze file is a record of the installed environment, not a tested
cross-platform installer or a package-wheel archive. A matching Python 3.10
Linux environment and these exact package versions are the best documented
starting point if the SIF is lost, but wheel availability, the OS, and the NVIDIA
driver remain external dependencies. A fresh rebuild was **not** performed in
this audit. Do not replace the preserved SIF or original reference artifacts
with unvalidated regenerated versions.

## Capture commands and validation

The files above were produced by:

```bash
apptainer exec container/container_image.sif python3 -m pip freeze --all
apptainer exec container/container_image.sif python3 -c \
  'import sys; print(sys.version)'
apptainer inspect --deffile container/container_image.sif
apptainer --version
sha256sum container/container_image.sif
```

`runtime.json` additionally records versions using `importlib.metadata`, without
dumping process environment variables. No packages were installed, no container
was rebuilt, and no training or sampling experiment was run for this capture.
The import smoke check is recorded separately in `validation.txt`.
