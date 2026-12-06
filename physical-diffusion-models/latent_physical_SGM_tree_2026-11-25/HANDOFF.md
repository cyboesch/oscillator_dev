# Handoff: physical score-based generative model with hidden units (state of 2026-12-06)

This page is the entry point for someone new to the project. It says what the project is, where things are, how to
run the common steps, what we currently believe, and what is open. The two long files it points to are logs in time
order; read them for details and job numbers, not for orientation:

- `README.md` (this folder): everything since 2026-11-25 (tree, shared dictionary, CIFAR, sampling studies).
- `../latent_physical_SGM/CODE_AND_PERFORMANCE.md`: the full log since 2026-11-11 (about 7,700 lines).
- `../latent_physical_SGM/MODEL_AND_CODE.md`: the model of the paper and its code, written as a description.
- `../latent_physical_SGM/DESIGN.md`, `HARDWARE_NOTES.md`: the physics and the device.

Later entries in the logs correct earlier ones. Where they disagree, the later one holds; section 5 below gives the
current version.

## 1. The project in one paragraph

A network of coupled oscillators (the pixels) with hidden units generates images by reverse diffusion: its energy
`F_t(x)` is programmed with parameters that change in time, and the device follows its own thermal dynamics. The
parameters are learned by score matching, one set per noise level ("slice"; 100 slices from t = 5, pure noise, to
t = 0, clean images), with a rule that needs only local measurements. Hidden units are summed out exactly, so the
force on the pixels and the training loss are closed formulas. An ICML paper on the "locked" model is being written
by the PI in a separate effort (deadline 2027-01-22); the work in this folder is exploration beyond that paper.

## 2. Glossary

| term | meaning |
|---|---|
| slice k | one noise level; k = 0 is t = 5 (noise), k = 99 is t = 0 (clean). t_k = 5 (1 - k / 99) |
| locked model / recipe | the paper's architecture, fixed on 2026-11-21: one global Potts unit with K = 16 states, per-pixel Ising units, quartic on-site energy, nearest-neighbour springs, patch Potts units with 64 states (16x16 patches every 4 px from slice 10; 8x8 every 2 px from slice 55) |
| global unit | one hidden unit with K states coupled to all pixels (fields `b + W x + Q x^2`) |
| patch unit | one Potts unit per patch position with S states; its templates are `Wp`, `Qp`, biases `bp` |
| per-position / shared dictionary | each patch position has its own S templates / all positions of a patch set use the same S templates (`--patch-shared`) |
| tree | a table `J_p[g, s]` coupling the global unit's state g to each patch unit's state s (`--tree`); still summed exactly |
| best model (CIFAR) | the tree on a shared 256-state dictionary |
| SDE / corrector | the reverse process / the same with extra relaxation steps at each slice (`--corrector M:SNR`, usually `2:0.16`) |
| dwell | the physical corrector: the device's own Langevin dynamics for a fixed time at each slice (`--corrector dwell:TAU`) |
| slowed process | `--noise-scale G`: the same noise levels crossed G^2 times more slowly in device time (G = 1 is the reverse SDE) |
| quench s | noise-free relaxation of duration s in the t = 0 energy after sampling (`--quench s`); removes the remaining noise |
| oracle start | diagnostic: the reverse process started from noised real images at slice K |
| FID | Inception FID with n = 2000 samples against the training statistics; the "floor" is the FID of 2000 real test images |
| exact / on device | hidden statistics computed in closed form / measured from S samples per unit, as hardware would |

## 3. Where things are

Repository root: `/n/fs/cyrills-part/oscillator_dev`. Everything relevant is below `physical-diffusion-models/`.

| path | what |
|---|---|
| `latent_physical_SGM/` | the locked code: `latent_model.py` (model, losses), `train_latent.py`, `sample_latent.py`, `inception_fid.py`, `make_gallery.py`. Treat as read-only; new work goes in this folder |
| `latent_physical_SGM_tree_2026-11-25/` (this folder) | extensions that import the locked code: `tree_model.py` (tree, shared dictionary), `make_train_tree.py` -> `train_tree.py` (the locked trainer plus `--tree`, `--patch-shared`; regenerate with `python3 make_train_tree.py`, never edit `train_tree.py` by hand), `sample_tree.py` (sampler for tree / shared runs), `sample_mix.py`, `sample_oracle_heldout.py`, `sample_lag.py`, `heldout_loss.py`, `count_copies.py`, `convergence_report.py`, tests |
| `latent_physical_SGM_review_2026-11-23/` | an earlier review with its own copy of the code; has the "bond units" (hidden units on the springs), not yet ported here and without the CIFAR loader |
| `out/latent_physical_SGM/<run>/` | runs of the locked trainer (slices, parameter history, `samples/`) |
| `latent_physical_SGM_tree_2026-11-25/out/<run>/` | runs of `train_tree.py` |
| `out/latent_physical_SGM/galleries/` | all image galleries (those made in this folder are linked there) |
| `out/latent_physical_SGM/fid_inception/<job>/` | Inception reports; the same table is in `logs/tree_inc_<job>.out` here |
| `jobs/submitted_2026-11-25.txt` | every job submitted from this folder, with one line of purpose |
| `data/CIFAR10/` (below the locked folder's data root) | grey CIFAR made by `latent_physical_SGM/make_cifar_data.py` |

Outputs, data and images are not in git (`out/`, `data/`, `*.npz`, `*.png` are ignored). They exist only on this
file system and are shared by everyone working here. Do not delete or overwrite existing run folders; give new
runs new names. Disk: 2 TB share, about 690 GB free; large runs with per-position dictionaries of 1024 states take
about 56 GB each.

Problems (datasets): `mnist28_d...`, `fashion28_c...`, `celeba32g`, `celeba64g`, `cifar32g` (grey CIFAR-10).

Branches: `latent_physical_SGM` = the paper's architecture, untouched; `hierarchical_tree` = tree and grey CIFAR;
`shared_patch_dictionary` = everything up to this handoff; `Vednashs_playground` = created from it for new work.

## 4. How to run things

The machine is a shared login node. All computation goes through Slurm; do not run Python on the login node
beyond a syntax check. Jobs run inside the container `container/container_image.sif` (the job scripts handle it).
Submit from the folder named in each line. Short time limits start much sooner on a busy cluster, and a limit
cannot be changed after submission.

```bash
# from latent_physical_SGM_tree_2026-11-25/
# train (grey CIFAR, best model: tree on a shared 256-state dictionary; about 28 h)
sbatch --time=60:00:00 --mem=96G jobs/run_gpu.sh train_tree.py --name <RUN> --problem cifar32g --K 16 --select ema \
  --hidden potts --quad --local --visible quartic --radius 1 --pair-terms lin --proto-init pooled --seed 1 \
  --val-every 1000 --visible-impl stencil --precision mixed --ref-kmeans gpu --patch-init-scale 0.06 \
  --patch-on-slice 10 --patch2-on-slice 55 --patch 16:4:256 --patch2 8:2:256 --patch-shared --tree
#   locked recipe: --patch 16:4:64 --patch2 8:2:64 and neither --patch-shared nor --tree (about 1.5 h)

# sample 2000 images, then quench (several durations in one call; existing samples are only re-quenched)
sbatch --time=02:00:00 --mem=96G jobs/run_gpu.sh sample_tree.py --run <RUN> --n 2000 --chunk 250 --quench 0.5,1,2
#   + --corrector 10:0.16    step corrector        + --corrector dwell:0.3   fixed dwell
#   + --noise-scale 4        16 x slower process   (not together with --corrector)
#   runs in the locked out folder: from ../latent_physical_SGM, jobs/run_gpu_neuronic.sh sample_latent.py ...

# whole evaluation chain of one run (samples, corrector set, FID, held-out loss, copies)
TLIM=02:00:00 bash jobs/submit_shared_eval.sh <TAG> <RUN> <TRAINJOB or none> 96G        # PROB=celeba32g for CelebA

# Inception FID of sample files (locked run first; label=path relative to this folder's out/, or absolute)
sbatch --account=seas --partition=all --gres=gpu:1 --mem=32G --time=01:30:00 --output=logs/tree_inc_%j.out \
  jobs/eval_tree_inc.sh cifar32g <LOCKED_RUN> <label>=<RUN>/samples/sde_base_n2000_q1.npy ...

# gallery (from ../latent_physical_SGM); then link the folder into out/latent_physical_SGM/galleries/
sbatch --time=00:30:00 --mem=48G jobs/run_cpu_neuronic.sh make_gallery.py --problem cifar32g --out <DIR> \
  --title "..." --legend "..." <row-label>=<path.npy> ...

# tests after any change to the model or trainer
sbatch jobs/run_cpu.sh test_tree.py;  sbatch jobs/test_trainer.sh;  sbatch --mem=32G jobs/run_cpu.sh test_shared_sampler.py
```

Sample file names encode the sampler: `sde_base_n2000[_corr10x0.16 | _dwell0.3 | _ns4][_oracle60]_q0.7.npy`.
Run names encode the model, e.g. `cifar32g_K16_..._mixst_tree_sharedpatch_patch16s4S256on10+patch8s2S256on55_seed1`.
Gallery folders and rows are named in full words (dataset, model, sampler), never with codes.

## 5. What we currently believe

Numbers are Inception FID, n = 2000, seed 1, exact statistics, each model at its best quench where that was scanned.

**Datasets of the paper (locked model).** The lock-in tables are in `CODE_AND_PERFORMANCE.md`, section "LOCK-IN FOR
THE PAPER" (line 6270). CelebA-32: 20.20 (floor 6.43). CelebA-64: 43.15; with dwell 0.3: 36.46.

**Beyond the locked model on faces.** Tree on CelebA-32: 18.28; with 4 x the training steps in slices 85-99: 17.72.
Bond units (review folder): 18.40. Tree on CelebA-64: 42.39; with dwell 0.3: 35.54. A shared dictionary is worse on
aligned faces (27.13 at 256 states).

**Grey CIFAR-10 (floor 13.74).** No model produces recognisable objects from noise. What moves the number:

| model | SDE | 2-step corrector |
|---|---|---|
| locked | 75.32 | 69.92 |
| tree (per position) | 69.47 | 64.35 |
| shared dictionary, 1024 states | 70.88 | 64.28 |
| tree on shared 256 states (best model) | 69.17 | 61.66 |
| best model, 10-step corrector, quench 0.7 | | **53.54** |
| best model, process 16 x slower, quench 0.5 | 58.63 | |

- Helps: structure between hidden units (tree, about 6), a large shared dictionary (about 5), and above all more
  relaxation per noise level in sampling (up to 16, nothing retrained; the step corrector is the strongest).
- Does not help: a larger global unit (K up to 6144: little, and it starts copying training images), more states per
  position (overfits), principal-component hidden modes (`--harmonic`), the 8x8 patches switched on earlier, a patch
  layer with a delay, a different quench duration (1 is near the best; but see pitfalls).
- Oracle starts: started from a real image at t <= 1.5, the model returns a recognisable object, also for images it
  never saw; from t >= 2.5 it returns blobs. So it can keep and refine a shape and cannot create one. Even from
  t = 0.45 a real image comes back 18 FID above the floor: the end of the process leaves noise-like detail that the
  quench can only remove.
- Reading: every hidden unit is a choice among templates. That suits aligned images. For unaligned images the
  coarse content varies continuously and objects are compositions of parts, which calls for more levels of
  structure (a deeper tree) or a very different model class.
- The loss is a poor guide to sample quality: changes that improved it by tens at t = 2-3 left the FID unchanged.
- No copies of training images in any K = 16 model (`count_copies.py`); real test images meet the copy criterion in
  1.85 % of cases on CIFAR (near-duplicates in the dataset), so read counts against that.

Do not write "memorisation" for a train / test gap of the loss; say so only when copies are shown.

## 6. Running now and open

Running on 2026-12-06 (job numbers and tables: `README.md`, last section):
- the PI's adiabatic idea, `sample_mix.py`: only the t = 0 energy is used and the device is swept slowly from
  `x^2 / 2` to it; CIFAR best model and CelebA-32 locked, several sweep times;
- the slowed process at 32 x and 64 x, and the step corrector with 20 and 40 steps (where does the gain stop?).

Open, roughly in the order I would take them:
1. Read those results; make a gallery for the best new setting and look at it.
2. A measurement that guides better than the loss: the denoising error split by spatial scale, against the best
   linear denoiser (closed form from `out/latent_physical_SGM/data_stats/cifar32g.npz`).
3. Bond units on CIFAR (port from the review folder): the candidate for the missing fine detail.
4. A deeper tree (small patches -> large patches -> global unit, part tables shared across positions). Exact as long
   as every unit has one parent. Needs a cheaper Laplacian estimate (random probes) to be affordable; develop it
   on 16x16 thumbnails first, where a model trains in minutes, and hand over to the present model at t of about 1.5.
5. Learning the energy at t = 0 alone (the full version of the adiabatic idea); so far only the sampling path is tested.
6. Open physics questions: whether shared couplings and bond units are acceptable on the device; no local learning
   rule has been derived for the tree (its hidden units are not independent given the pixels).

## 7. Pitfalls we fell into

- **Scan the quench for every model before comparing.** Per-position models want about 1.4, shared dictionaries
  0.7-1, long correctors 0.5-0.7. A fixed duration biased comparisons by up to 5 FID.
- **The trainer's "validation" loss is computed on training images.** Use `heldout_loss.py` for held-out images.
- **Look at the images, not only the numbers,** and make a gallery with every scan. Rows with a corrector are other
  images than rows without (the noise differs), so compare them as sets.
- **Late slices (t < 0.6) are not converged** with the paper's step counts; 4 x the steps there gains about 0.7 FID.
- **Sampling memory** grows with chunk size x numbers per slice. Shared-dictionary runs use a compact table
  automatically; per-position runs with many states need `--history-dtype float32`, smaller `--chunk`, and the quench
  as a separate job.
- `heldout_loss.py` and `convergence_report.py` take `--slices` as ONE quoted string (`--slices "20 40 60"`).
- A job chained with `afterok` on a failed job waits forever; cancel and resubmit.
- Several trainings that need a new data-statistics cache must not start at once; build it first
  (`make_data_stats.py`).
- Predictions made in the log, including confident ones, were wrong several times. Test before building on them.
