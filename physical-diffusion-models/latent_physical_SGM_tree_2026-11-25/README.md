# Tree: a direct coupling between the global unit and the patch units (started 2026-11-25)

After the meeting with Dmitry Krotov (2026-11-25). His proposal: a hierarchy as in his "Hierarchical Associative
Memory" (arXiv 2107.06446, Section 4.3): pixels <-> patch layer <-> top unit, the top unit instantaneous, the patch
layer simulated. In our thermal model the same hierarchy is a tree of Potts units and can be summed exactly, so
nothing has to be simulated: the global unit and every patch unit are coupled by a table `J_p[g, s]`, and

    F_tree(x) = -T logsumexp_g [ a_g / T + sum_p logsumexp_s ((a_ps + J_p[g, s]) / T) ].

`J = 0` is today's model. Krotov's network (top unit without pixel couplings) is the same formula with `W = Q = 0`;
his energy is the naive mean-field free energy of this Potts system. The same model was built once before
(2026-11-14, "deep tree", branch `deep_tree`, K784, one patch set) and parked for cost (540 x per step at K784).

This folder imports the locked code of `../latent_physical_SGM` read-only and writes only below `out/` here.

## Files

- `tree_model.py`: `tree_free_energy`, `tree_terms` (gradient and Laplacian), `tree_force` (the cheap force for
  the sampler), `make_tree_loss(_per_sample)`, `make_tree_force`, `hidden_posteriors`. Two or three patch sets
  (`J`, `J2`, `J3`).
- `test_tree.py`: brute-force sum, autodiff, J = 0 = the locked loss and force, dL/dJ, Krotov's variant, float32.
- `cooccurrence_diagnostic.py`: do generated images coordinate the hidden states as real images do? (no training)
- `tree_bench.py`: step cost on a trained locked run, sampler force cost, and a J-only probe.
- `train_J.py`: J trained on top of a frozen locked run (the cheap test); writes a mirror run below `out/`.
- `make_train_tree.py` -> `train_tree.py`: the locked trainer plus `--tree` (scripted edits, about 40 lines; all
  parameters trained together). J rides on the trainer's mechanism for the `--cond` tables (created as zeros at a
  patch set's switch-on, saved, resumed, stacked into `hidden_history.npz`); its learning rate is the patch units'
  bias rate x `--tree-lr-scale`. Output root: this folder's `out/`.
- `sample_tree.py`: the locked sampler with the tree's force for a run with J (checks at start that J = 0 gives
  the locked drift).
- `jobs/run_cpu.sh`, `jobs/run_gpu.sh`: `sbatch jobs/run_gpu.sh SCRIPT ARGS` from this folder;
  `jobs/test_trainer.sh` (toy test of the trainer), `jobs/eval_tree_inc.sh` (Inception FID next to the locked run).

## Results

### Tests (job 4317600, 2026-11-25): all passed

- F_tree = brute-force sum over all hidden configurations: 2e-16.
- Gradient and Laplacian against autodiff of F_tree: <= 1.5e-14 (with / without Q, Qp, Qp2).
- J absent or zero = the locked loss per sample and force: <= 3e-16 (dense and stencil visible model).
- dL/dJ against central differences: 3e-7. Krotov's variant (W = Q = 0): F = brute force, finite.
- float32 loss against float64: value 8e-9, gradients <= 1.4e-5.

### Cost on the locked CelebA-32 run (job 4317601; K16, patches 16:4:64 + 8:2:64, batch 512, float32, L40)

| slice | t | locked, ms / step | tree, ms / step | ratio | force at chunk 250: locked / tree (`tree_terms`), ms |
|---|---|---|---|---|---|
| 30 (one patch set) | 3.49 | 0.9 | 9.0 | 10.6 | 1.09 / 10.95 |
| 60 | 1.97 | 2.6 | 33.0 | 12.9 | 2.59 / 30.85 |
| 80 | 0.96 | 2.6 | 33.3 | 13.0 | 2.60 / 30.88 |
| 99 | 0.00 | 2.6 | 33.2 | 12.8 | 2.63 / 30.96 |

- Estimated full 100-slice training (2.1 M steps, step cost only): locked 1.2 h, **tree 14.3 h (12 x)**.
- Peak GPU memory 13 GB. J = 0 equals the locked loss on the real parameters (<= 1.3e-14).
- The force column used `tree_terms`, which computes the mean force per global state; the sampler does not need it.
  `tree_force` (added afterwards) needs only the K P S posteriors on top of today's force; to be timed.

### Scale of loss differences (stored validation losses of existing CelebA-32 runs, paired, 4096 samples)

| against the locked run | slice 30 | slice 60 | slice 80 | slice 99 |
|---|---|---|---|---|
| K784, same patches (FID 19.43 vs 20.20) | -11.6 | -30.4 | -55.9 | -744 |
| on device S = 64 (21.20) | +0.8 | +9.1 | +44.9 | +1506 |
| harmonic visible model (20.98) | 0.0 | -0.2 | +32.2 | +1246 |
| 32 patch states | +0.9 | +45.8 | +248 | +4987 |
| no springs (25.83) | -0.6 | +2.2 | +362 | +22134 |

So about 1 FID corresponds to a loss difference of order 50 at t ~ 1 and of order 1000 at t = 0.

### J-only probe, first run (job 4317601): J = 0 start, everything else frozen, 1500 Adam steps at the slice's lr

| slice | t | lr | held-out loss change (4096 test images, paired) | rms J / T | effective global states |
|---|---|---|---|---|---|
| 30 | 3.49 | 1.4e-3 | -0.7 +- 0.5 | 1.06 | 3.58 -> 3.57 |
| 60 | 1.97 | 8e-4 | +0.3 +- 1.1 | 0.95 / 0.63 | 2.74 -> 1.65 |
| 80 | 0.96 | 4e-4 | -5.6 +- 1.2 | 0.77 / 0.66 | 2.21 -> 1.43 |
| 99 | 0.00 | 2e-5 | -11.9 +- 0.9 | 0.08 / 0.09 | 1.23 -> 1.23 |

Small against the scale above (at t = 0 the learning rate is so small that J hardly moved).

Longer probes, 4000 steps, the last iterate (no averaging), held-out loss change:

| slice | t | lr 2e-4 (job 4317621) | lr 6e-4 (job 4317622) |
|---|---|---|---|
| 70 | 1.47 | -18.2 +- 1.1 | +2.4 +- 1.3 |
| 80 | 0.96 | -18.4 +- 1.2 | +4.1 +- 1.3 |
| 90 | 0.46 | -18.0 +- 1.6 | +9.8 +- 1.9 |
| 99 | 0.00 | +27.8 +- 4.5 | +62.8 +- 5.6 |

- J-only gains so far are at most about 18, a third of the "1 FID" scale at t ~ 1, and nothing at t = 0.
- Larger steps make it worse: J then random-walks (rms J / T 1.2 at lr 6e-4 against 0.7 at 2e-4). The probes
  evaluate the last iterate; the training evaluates an average of the iterates, which removes much of that noise.
  `train_J.py` does that.

### CelebA-64 cost (job 4317602; K16, patches 32:8:64 + 16:4:64; stopped by GPU memory in the probe at slice 60)

- Step: 2.9 -> 40 ms with one patch set (13.9 x), 10.8 -> 156 ms with both (14.5 x). A full tree training would
  take about 3.5 days against 6 h.

### Diagnostic: do generated images coordinate the hidden states as real images do? (CelebA-32, job 4317603)

Locked exact run, 2000 generated images per set, 100,000 real train images for the reference tables, real test
images in 9 blocks of 2000. "Cross gain" = how much one state tells about the other under the real images' rule
(nats; for real held-out images it is the real mutual information). Generated sets in % of the real value, at the
t = 0 slice:

| pair of hidden states | real, nats | no corrector | SNR corrector | dwell 0.1 | ODE |
|---|---|---|---|---|---|
| global <-> 16x16 patch | 0.286 | 68% | 74% | 78% | 58% |
| global <-> 8x8 patch | 0.211 | 77% | 84% | 86% | 68% |
| 8x8 <-> 8x8, touching (8 px apart) | 0.283 | 88% | 100% | 103% | 74% |
| 8x8 <-> 8x8, far (16 px apart) | 0.129 | 32% | 53% | 51% | 13% |
| 8x8 <-> 8x8, mirror images | 0.191 | 42% | 54% | 52% | 36% |
| 16x16 <-> 16x16, touching (16 px apart) | 0.185 | -2% | 13% | 10% | -11% |
| 16x16 <-> 16x16, mirror images | 0.195 | -6% | -1% | -7% | -10% |

- The generated images coordinate neighbouring 8x8 patches as real images do, but distant patches only about half
  as much, and the global state with the patches about 70-85%. The order of the samplers is the order of their FID
  (ODE 22.14 worst; correctors best).
- With more forward noise (the same images seen through earlier slices) the gap closes: global <-> 16x16 is 88%
  at t = 3, the 16x16 pairs 73%. So the coarse layout is right and the fine state combinations are not.
- Robustness (rerun 4317619): state combinations that none of the 100,000 reference images shows make up 0.1-0.5%
  of the generated sets' pairs against 0.1-0.2% for real held-out images. At about -10 nats each they explain a tenth
  of the gaps above at most, so the gaps are not an artefact of a few impossible combinations.

### The same diagnostic on CelebA-64 (job 4317620; locked exact run, 32x32 and 16x16 patches), t = 0, % of real

| pair of hidden states | real, nats | no corrector (FID 43.15) | SNR corrector (38.16) | dwell 0.3 (36.46) |
|---|---|---|---|---|
| global <-> 32x32 patch | 0.242 | 81% | 86% | 107% |
| global <-> 16x16 patch | 0.157 | 79% | 84% | 107% |
| 16x16 <-> 16x16, touching (16 px apart) | 0.248 | 74% | 87% | 116% |
| 16x16 <-> 16x16, far (32 px apart) | 0.115 | 19% | 39% | 81% |
| 16x16 <-> 16x16, mirror images | 0.174 | 25% | 37% | 65% |
| 32x32 <-> 32x32, touching (32 px apart) | 0.148 | -10% | 5% | 33% |
| 32x32 <-> 32x32, mirror images | 0.169 | -12% | -6% | 16% |

- The same pattern, stronger: without a corrector distant patches are coordinated a fifth to a quarter as much as in
  real faces. **The physical corrector (dwell 0.3) restores most of it** (far pairs 19% -> 81%), far more than the SNR
  corrector; this is the first mechanistic reading of why the dwell helps at 64x64: relaxing at a frozen slice lets
  distant parts agree. Values above 100% (global <-> patch, touching patches) mean the dwell images follow the real
  rule more strictly than real images do, i.e. they are less varied in these respects.
- Global-state usage also moves toward the real one: KL to real 0.165 (none), 0.043 (SNR), 0.022 (dwell 0.3).

### J on top of the locked CelebA-32 model, all slices, then sampled (submitted 2026-11-25)

`train_J.py`: everything frozen, J trained from the first patch slice (10) to the last with warm starts, 2000 Adam
steps per slice, the slice's J = the average of the iterates over 1000 steps. Two step sizes: lr 5e-5 (training
4317649, sampling 4317650) and lr 2e-4 (4317651, 4317652); Inception FID 4317653 (against the locked 20.20),
diagnostic on the new samples 4317654. `sample_tree.py` is the locked sampler with the tree's force; it checks at
every start that J = 0 reproduces the locked drift. `tree_force` now costs about as much as today's force (two small
products per patch set instead of (P, B, K, S) exponentials; tested against the direct form, job 4317648).

### Trainer test (job 4317680, 8x8 toy problem, CPU): all passed

- `train_tree.py` without `--tree` = the locked `train_latent.py`: every array of four slice files bit for bit.
- With `--tree`: J zero before its set's switch-on, trained after; validation finite; config records `tree`.
- Resume: the last slice removed and the call repeated: it resumes from the saved J and reproduces the slice exactly.

### Full tree training on CelebA-32 (submitted 2026-11-25 17:50)

The locked recipe's command line plus `--tree` (K16, patches 16:4:64 from slice 10 and 8:2:64 from slice 55, exact,
seed 1), all parameters trained together; J starts at zero when its patch set switches on. Run
`out/celeba32g_K16_ema_potts_quad_local_quartic_r1_lin_pooled_mixst_tree_patch16s4S64on10+patch8s2S64on55_seed1`.
Training **4317684** (36 h limit; about 14 h of steps expected plus validation), sampling 4317685 (n = 2000,
quench 1), Inception 4317686 (against the locked 20.20), diagnostic 4317687.

Not started: Krotov's variant (the top unit without pixel couplings). With W = Q = 0 and J = 0 at the start all
global states are identical and stay so (the same gradient for each), so it needs a start that tells them apart
(for example J from the co-occurrence of image clusters and patch states); to be designed.

### Convergence (the user, 2026-11-25: "make sure that the training actually reaches convergence")

`convergence_report.py`: from the stored validation curves, per slice the change of the validation loss over the last
third of its steps and over the last check (paired over the 4096 validation samples); for a tree run also J per slice.

**The locked CelebA-32 run (job 4317693): converged for t > 2.5, slowly falling for 0.7 < t < 2, clearly not converged
for t < 0.6** (as the review of 11-23/24 found):

| slice | t | steps | change over the whole slice | over the last third | over the last check (~900 steps) |
|---|---|---|---|---|---|
| 40 | 2.98 | 19,001 | -4.4 | -0.2 +- 0.2 | 0.0 |
| 60 | 1.97 | 23,101 | -16.5 | -2.0 +- 0.5 | 0.0 |
| 80 | 0.96 | 27,101 | -51.5 | -4.4 +- 0.6 | 0.0 |
| 90 | 0.46 | 29,101 | -168 | -13.4 +- 0.9 | -0.2 |
| 94 | 0.25 | 29,901 | -402 | -40.7 +- 1.4 | -3.2 |
| 97 | 0.10 | 30,501 | -1148 | -124 +- 3 | -5.4 |
| 99 | 0.00 | 30,901 | -3661 | -467 +- 8 | -36.5 +- 1.2 |

(1 FID is a loss difference of about 50 at t ~ 1 and about 1000 at t = 0.) The slices with t < 0.5 still gain 1052
in their last thirds together.

**Plan for the tree run:**
- the same report for the tree run next to the locked one, when it finishes (job 4317703);
- a continuation of the tree run with **4 x the steps in slices 85-99** (`--init-from` the tree run, `--init-slices 85
  --steps-schedule 85:4`, the review's fix; `--init-from` now works with `--tree`, trainer test 4317692): training
  **4317700** (after the tree run; about 16 h), sampling 4317701, Inception 4317706, report 4317707. Its locked
  counterpart exists: the review's run `celeba32g_K16_exact_locked-patches-64states_4x-training-steps-in-slices-85-to-99_seed1`
  (19.26 at its best quench, 0.7); the Inception job scores both at quench 1.
- So the comparison is 2 x 2: locked / tree, each with the paper's steps and with 4 x the steps in the last 15 slices.

### RESULT: J on top of the frozen locked CelebA-32 model (2026-11-25 19:00; trainings 4317649 / 4317651)

Everything frozen, only J trained at every slice from 10 on (2000 Adam steps per slice, averaged iterates, warm
starts); 2000 samples with the locked sampler + quench 1 (4317650 / 4317652; the J = 0 drift check passed, 7e-16).

| model | Inception FID (sd) | FID test | FID_inf | KID x1e3 |
|---|---|---|---|---|
| locked, no J | 20.20 (0.34) | 19.59 | 16.49 | 12.39 |
| **+ J, lr 5e-5** | **19.15** (0.30) | 18.54 | 15.46 | 11.75 |
| + J, lr 2e-4 | 19.29 (0.16) | 18.67 | 15.71 | 12.01 |

(Inception 4317653; floor 6.43.) **About -1.0 FID from the coupling alone**, with nothing else re-trained and both
step sizes agreeing. The coordination diagnostic on the new samples (4317654), t = 0, % of real:

| pair of hidden states | locked | + J, lr 5e-5 | + J, lr 2e-4 |
|---|---|---|---|
| global <-> 16x16 patch | 68% | 85% | 85% |
| global <-> 8x8 patch | 77% | 91% | 92% |
| 8x8 <-> 8x8, touching | 88% | 97% | 98% |
| 8x8 <-> 8x8, far (16 px) | 32% | 50% | 52% |
| 8x8 <-> 8x8, mirror images | 42% | 58% | 58% |
| 16x16 <-> 16x16, touching | -2% | 22% | 21% |
| 16x16 <-> 16x16, mirror images | -6% | 15% | 14% |

- J does what it should: the global state and the patch states agree almost as in real images, and distant patches
  agree more (through the global unit), about as much as the correctors achieved, without a corrector.
- Held-out loss gain per slice (lr 5e-5): -1 (t = 4), -6 (t = 3), -9 (t = 2.5), -22 (t = 2), -22 to -27 for
  t < 1.5; 80 of 90 slices beyond 3 standard errors, none worse. Small against the "1 FID" loss scale at t = 0
  (about 1000), so the FID gain comes from the middle of the process, where the layout is decided.
- rms J / T grows to 2.6 (16x16 set) and 1.4 (8x8 set) at lr 5e-5, to 6.6 / 4.7 at lr 2e-4 with the same FID: part
  of the larger J is noise.

### Full tree run, state 2026-11-25 20:00

Training 4317684 at slice 52 of 100 after 2.1 h (102 steps/s with one patch set; from slice 55 both sets, about
15 min per slice): expected to finish around 07:30 on 11-26.

Gallery of the J-on-top runs (job 4318055; same start and noise per column):
`out/galleries/2026-11-25_celeba32_locked-K16-64-states_exact_with-vs-without-global-patch-coupling-J-trained-on-top_SDE_quench1_noise-start`.
Looked at: the same faces in every row; J changes details only (glasses and hat edges, mouth, hair); no change of
identity or pose.

### Overnight jobs submitted 2026-11-25 21:00 (the user: "lets run 1-4 ... but already start a tree run on CelebA 64")

All J-on-top runs: lr 5e-5, 2000 steps per slice, 2000 samples + quench 1 with `sample_tree.py`.

| what | training | sampling | Inception | diagnostic |
|---|---|---|---|---|
| 1. J on top of the locked CelebA-64 model (the largest coordination gap; validation in chunks of 128) | 4318124 | 4318125 (chunk 25, platform allocator) | 4318126 (next to locked none / SNR / dwell 0.3) | 4318127 |
| 2a. J on top of the locked CelebA-32 model, seed 2 (review folder's run) | 4318128 | 4318129 | 4318132 | |
| 2b. J on top of the review's better-converged model (4 x steps in slices 85-99) | 4318130 | 4318131 | 4318132 | |
| 3. the J-on-top CelebA-32 model (seed 1) with the SNR corrector 2:0.16 and with dwell 0.1 | | 4318133, 4318134 | 4318135 (next to the locked correctors) | |
| 4. J on top of grey CIFAR K16 | 4318136 | 4318137 | 4318138 | |
| 5. full tree training on CelebA-64 (`train_tree.py --tree`, the locked 64x64 recipe; 5-day limit, about 3.5 days expected; can be stopped) | **4318139** | | | |

Mirrors of runs from the review folder are written below this folder's `out/` (the review folder is only read).
At 21:11 all first-stage jobs had started cleanly (CelebA-64 J training about 70 s per slice with one patch set;
the corrector sampler passed the J = 0 drift check); 4318139 was waiting for a GPU.

## RESULTS 2026-11-26 (overnight)

### The tree trained jointly on CelebA-32: 20.20 -> 18.28

Training 4317684 (13.6 h), 2000 samples + quench 1 (4317685; J = 0 drift check passed), Inception 4317686.

| CelebA-32, exact, seed 1, n = 2000, quench 1 | Inception FID (sd) | FID test | FID_inf | KID x1e3 |
|---|---|---|---|---|
| locked (no J) | 20.20 (0.34) | 19.59 | 16.49 | 12.39 |
| locked + J trained on top | 19.15 (0.30) | 18.54 | 15.46 | 11.75 |
| **tree trained jointly** | **18.28** (0.27) | 17.73 | 14.59 | 11.12 |

Coordination diagnostic (4317687), t = 0, % of real: locked -> tree: global <-> 16x16 patch 68 -> 87; global <-> 8x8
patch 77 -> 95; 8x8 touching 88 -> 100; 8x8 16 px apart 32 -> 58; mirror-image 8x8 42 -> 62; non-overlapping 16x16
about 0 -> 12-23.

Validation loss against the locked run at the same slices (same validation samples): -18 (slice 40), -56 (60), -76
(80), -210 (99): three to four times the gain of J trained on top.

Gallery (job 4320013; looked at): `out/galleries/2026-11-26_celeba32_K16-64-states_exact_locked-vs-J-trained-on-top-vs-tree-trained-jointly_SDE_quench1_noise-start`.
With the same start and noise the jointly trained tree draws the same faces as the locked model (same seed and
start of training; J acts as a correction), with small changes of detail; no new kind of image. (The gallery's
legend says the tree "draws other faces": that was my expectation and is wrong.)

Convergence (report 4317703): as for the locked run, converged for t > 2.5, not for t < 0.6 (last-third change -13
at t = 0.46, -41 at 0.25, -126 at 0.1, -474 at 0). **J itself is still growing at the end**: rms J / T 0.7 (t = 4),
2.9 (t = 3), 5.6 (t = 2), 8.1 (t = 1), 15.3 (t = 0) for the 16x16 set, 9.8 for the 8x8 set, changing by 8-18% from
slice to slice all the way. The continuation with 4 x the steps in slices 85-99 (4317700) was at slice 87 at 10:50.

### J trained on top: second seed, better-converged model, with correctors (CelebA-32; Inception 4318132, 4318135)

| base model | without J | + J on top | gain |
|---|---|---|---|
| locked, seed 1 | 20.20 (0.34) | 19.15 (0.30) | -1.05 |
| locked, seed 2 | 20.25 (0.21) | 18.83 (0.20) | -1.42 |
| 4 x steps in slices 85-99 (seed 1) | 19.47 (0.30) | 18.60 (0.19) | -0.87 |

| sampler (seed 1) | without J | + J on top |
|---|---|---|
| SDE + quench 1 | 20.20 | 19.15 |
| SNR corrector 2:0.16 + quench 1 | 19.95 (0.22) | **18.66** (0.17) |
| dwell 0.1 + quench 1 | 20.55 (0.36) | 19.50 (0.22) |

- The gain of J is reproducible (two seeds) and adds to better late-slice convergence and to the SNR corrector.
- The dwell still costs on CelebA-32, with or without J.

### J trained on top of the locked CelebA-64 model: no gain (Inception 4318126)

| CelebA-64 | FID (sd) | FID_inf |
|---|---|---|
| locked, SDE + quench 1 | 43.15 (0.48) | 39.93 |
| locked + J on top | 42.67 (0.49) | 40.18 |
| locked, SNR corrector | 38.16 (0.44) | 35.34 |
| locked, dwell 0.3 | 36.46 (0.26) | 33.74 |

Diagnostic (4318127), % of real, locked -> + J: global <-> 32x32 patch 81 -> 78; global <-> 16x16 patch 79 -> 79;
16x16 touching 74 -> 83; 16x16 32 px apart 19 -> 32; mirror-image 16x16 25 -> 36 (dwell 0.3: 81 / 65). Held-out
loss gains -7 to -45 per slice, 85 of 90 slices significant. So at 64x64 a J added afterwards moves the distant
pairs a little and the FID not at all; the dwell does far more there. Whether the jointly trained tree does better
is what 4318139 tests (at slice 57 after 13 h; about 1 h per slice from here: until about Saturday 11-28 morning).

### Grey CIFAR-10 (Inception 4317518, 4318054, 4318138; floor 13.74)

| model | SDE + quench 1 | SNR corrector + quench 1 |
|---|---|---|
| K16 | 79.63 (0.99) | 71.19 (0.65) |
| K784 | 77.45 (0.56) | **69.05** (0.67) |
| K16, 4 x steps in slices 85-99 | 77.95 (0.81) | 70.40 (0.79) |
| K784, 4 x steps in slices 85-99 | 76.55 (0.77) | 68.43 (0.58) |
| K16 + J trained on top | 74.28 (0.58) | - |

- A large global unit helps little (-2), better late convergence -1 to -2, the coupling J -5.4 (the largest single
  effect, with everything else frozen), the corrector -8.

### Submitted 2026-11-26 11:10 (the user: "train the tree jointly on grey cifar first and yes do 2 and 3 as well")

| run | training | sampling | Inception | diagnostic | convergence report |
|---|---|---|---|---|---|
| A. tree trained jointly on grey CIFAR-10, K16 (`cifar32g_..._mixst_tree_patch16s4S64on10+patch8s2S64on55_seed1`) | 4320025 | 4320026, SNR corrector 4320027 | 4320028 | 4320029 | 4320030 |
| B. Krotov's variant on CelebA-32: the top unit without pixel couplings (`..._mixst_tree-top-unit-without-pixel-couplings_...`) | 4320050 | 4320051 | 4320052 | 4320053 | 4320054 |
| C. the CelebA-32 tree with 4 x J's learning rate (`..._mixst_tree-J-lr4x_...`, `--tree-lr-scale 4`) | 4320031 | 4320032 | 4320033 | | 4320034 |

**Krotov's variant (`--tree-top-only`, edit 7 of `make_train_tree.py`):** W = Q = 0 for the global unit and never
trained, so it sees the image only through the patch states. Start: with no pixel couplings and J = 0 all global
states would be identical and stay so; so J of the first patch set starts from the co-occurrence of image clusters
and patch clusters (`tree_model.cooccurrence_J`): the training images are clustered into K = 16 groups (k-means on
whole images), every patch vector goes to the nearest of its unit's start templates, and
J_p[g, s] = T x clip(log [P(g, s) / (P(g) P(s))], -4, 4); the global biases start at T log P(g). J of the second
patch set starts at zero (the states already differ by then). Until the first patch set switches on (slices 0-9)
the global unit does nothing. Trainer test 4320044 (toy): W = Q = 0 in every slice, J differs between the global
states from the switch-on, validation finite; all earlier checks still pass.

## RESULTS 2026-11-27 (read 11-28)

### CelebA-32: the 2 x 2 of tree and late-slice convergence, and the variants (Inception 4317706, 4320033, 4320052)

| CelebA-32, exact, seed 1, n = 2000, quench 1 | paper steps | 4 x steps in slices 85-99 |
|---|---|---|
| locked | 20.20 (0.34) | 19.47 (0.22) |
| tree trained jointly | 18.28 (0.22) | **17.72** (0.20) |

FID_inf: 16.49 / 15.93 / 14.76 / 14.16. The two gains add: tree -1.9 (-1.75 on the better-converged models),
late steps -0.7 (-0.56 on the tree).

| tree variant (paper steps) | FID (sd) | FID_inf |
|---|---|---|
| tree (global unit with pixel couplings + J) | 18.28 (0.27) | 14.59 |
| tree, 4 x J's learning rate | 18.78 (0.23) | 15.27 |
| **Krotov's variant: top unit without pixel couplings** | 19.01 (0.26) | 15.49 |

- **4 x J's learning rate is worse** (+0.5): J doubles (rms J / T 33 / 26 at t = 0 against 15 / 10) and the validation
  loss is the same within a few units (-55019 against -54958 at t = 0). J is not held back by its learning rate;
  its steady growth is what the optimum does as the noise falls, plus noise.
- **Krotov's variant: 19.01**, between the locked model (20.20) and the tree with pixel couplings (18.28). The top
  unit alone, seeing only patch states, recovers most of the tree's gain: coordination (4320053, % of real) global <->
  patch 84 / 91 (tree 87 / 95, locked 68 / 77); 8x8 16 px apart 54 (58, 32); mirror 59 (63, 42). Its validation loss
  is within 30 of the tree's at every slice shown. So the pixel templates of the global unit are worth about 0.7 FID
  once J exists; without J and without them the model would have no global unit at all.
- **Convergence with 4 x late steps (report 4328119):** the last 800 steps now change the loss by -4 at t = 0 (was
  -36), -3 at t = 0.05 (was -16): close to converged at the end, though the loss still fell by 313 over the last third
  (41,000 steps) at t = 0. The better-converged slices are much lower (t = 0: -54,748 -> -58,947 locked, -54,958 ->
  -59,198 tree).

### Grey CIFAR-10, the tree trained jointly (Inception 4320028; floor 13.74)

| K16 | SDE + quench 1 | SNR corrector + quench 1 |
|---|---|---|
| locked | 79.63 (0.99) | 71.19 (0.65) |
| + J trained on top | 74.28 (0.74) | - |
| **tree trained jointly** | 73.17 (0.68) | **66.00** (1.11) |

Coordination (4320029), % of real, locked -> J on top -> tree: global <-> patch 73 / 65 -> 86 / 87 -> 86 / 91; 8x8
16 px apart 4 -> 46 -> 63; mirror-image 8x8 16 -> 45 -> 55; non-overlapping 16x16 0 -> 27 -> 34. The locked CIFAR
model coordinated distant patches hardly at all; the tree repairs most of it. Gallery (job 4328136, looked at):
`out/galleries/2026-11-28_cifar10-grey_K16-64-states_exact_locked-vs-tree-trained-jointly_SDE-quench1-and-SNR-corrector-quench1_noise-start`:
the same layouts as the locked model image by image, still blobs and silhouettes without recognisable objects. The
-6.5 / -5.2 FID is not a visible change of kind.

### CelebA-64 tree (4318139)

At slice 98 of 99 on 11-28 10:27 after 2 days 13 h. Queued behind it: 2000 samples + quench 1 (4328130), the same
with dwell 0.3 (4328131), Inception 4328132 / 4328133, diagnostic 4328134, convergence 4328135.

## RESULT 2026-11-28: the tree trained jointly on CelebA-64 gives no clear gain

Training 4318139 (2 days 14 h); samples 4328130; Inception 4328132: locked 43.15 (0.48), J on top 42.67, **tree
42.39 (0.47)**; locked with SNR corrector 38.16, with dwell 0.3 36.46. Coordination (4328134), % of real, locked ->
tree: 16x16 touching 74 -> 91, 32 px apart 19 -> 42, mirror 25 -> 43; global <-> patch 81 / 79 -> 76 / 79; 32x32 pairs
about -10 in both. Convergence (4328135): far from converged at small t (last-third change -1817 at t = 0), J rms /
T 45 / 19 and growing. The tree with dwell 0.3: sampling 4328131, Inception 4328133.

## Time scales of the patch layer (2026-11-28)

`sample_lag.py` (+ `tree_model.tree_force_lag`, `sample_tree.tree_drift(lag=)`): a sampler-only test of Krotov's
intermediate time scale; the patch units see a low-passed copy of the image (tau2 d xlag/dt = x - xlag), the global
unit is instantaneous, nothing re-trained. Test 4328297 (16 trajectories, the jointly trained CelebA-32 tree, before
the quench): tau2 = 0.003 reproduces the usual samples (rms difference 0.015 of 0.85; 21 min per chunk, the solver
resolves the delay); tau2 = 0.3 collapses the contrast (pixel std 0.32 against 0.85); the locked model runs through a
mirror. The full sweep was NOT run (the user: "no lets wait"). Note (the user's point): the model was trained with
both layers instantaneous, so the sweep would measure robustness to slow patch units, not a model trained for them;
a delay-aware training (denoising form, pairs of current and delayed noised images) is possible without the local
rule; not built.

## RESULT 2026-11-29: the tree's gain holds on held-out images; no copies

`heldout_loss.py` (loss on training and on held-out test images; the trainer's own "validation" loss is on training
images), `count_copies.py` and `nn_one.py` (copies of single training images by correlation). Jobs 4333813-16; tables
in `../latent_physical_SGM/CODE_AND_PERFORMANCE.md`, "Does the tree generalise, and how many samples are copies?".
- Tree against locked on held-out images: CIFAR -14 (t = 3), -36 (t = 2), then worse (+56 at t = 1, +925 at t = 0);
  CelebA-32 -11, -49, -49 (t = 1), -17 (t = 0.46), +223 (t = 0). Krotov's variant the same within noise.
- 4 x late steps on CelebA-32 generalise: -2,900 on held-out images at t = 0 (locked), -2,660 (tree).
- Copies: none in any K16 model or tree on CIFAR or CelebA-32; 1 of 2000 at K784, 11 of 2000 at K3072 + 256 states
  (the horse, the letterboxed aeroplane, the texture image among them).

## Galleries of the best models (2026-11-29, jobs 4335535, 4335536; the user asked for them)

- CelebA-32: `out/galleries/2026-11-29_celeba32_best-models_locked-vs-tree_paper-steps-vs-4x-steps-in-slices-85-99_SDE_quench1`
  (locked 20.20, locked + 4x late steps 19.47, tree 18.28, tree + 4x late steps 17.72). Looked at: the same face in
  every row of a column; the differences are small (edges of glasses, hats and hairlines, mouths); the best model
  does not draw another kind of image.
- CelebA-64: `out/galleries/2026-11-29_celeba64_best-models_locked-vs-tree_no-corrector-vs-physical-corrector-dwell0.3_quench1`
  (locked 43.15, tree 42.39, locked + dwell 0.3 36.46, tree + dwell 0.3 35.54). Looked at: the tree changes little in
  a column; the dwell changes the faces more (other faces, more defined features, more contrast); several faces are
  still distorted in every row.
- Grey CIFAR, tree against locked: `out/galleries/2026-11-28_cifar10-grey_K16-64-states_exact_locked-vs-tree-trained-jointly_SDE-quench1-and-SNR-corrector-quench1_noise-start`.

## Shared patch dictionary (started 2026-11-30; branch `shared_patch_dictionary`)

**Why.** On grey CIFAR every model so far draws layouts and blobs, and more patch states per position do not
generalise for t <= 1 (held-out loss). CIFAR images are not aligned, so a dictionary of templates per position
(169 x 64 templates of 8x8 pixels in the locked model) learns the same edges and textures 169 times from 1/169 of the
evidence each. Krotov's convolutional layer shares one dictionary over all positions. This branch tests that.

**The model.** The patch units stay as they are (one Potts unit with S states per patch position; exact sum). Only
the couplings change: for a patch set, `Wp[p] = Ws` and `Qp[p] = Qs` for every position p (one dictionary of S
templates). The biases `bp[p, s]` stay per position (which template is likely where; `--patch-shared-bias` ties them
too), and a tree's tables `J_p[g, s]` stay per position (which template the global state expects where). Numbers of
patch couplings at 64 states: 8x8 set 169 x 64 x 64 x 2 = 1.38 M -> 8,192; 16x16 set 25 x 64 x 256 x 2 = 0.82 M ->
32,768. On a device: the same couplings replicated at every position, with the updates of the copies averaged
(local measurements, one shared update per template; whether that is acceptable physically is open).

**Code (all in this folder; the locked folder is untouched).**
- `tree_model.py`: `tied_params` / `tie_patches` (the losses see Wp, Qp averaged over the positions, so the gradient
  is the same at every position), `shared_patch_clusters` (one k-means over patches drawn from all positions for the
  start templates and learning-rate scales, in `lm.patch_clusters`' format), `shared_force` (the force for the sampler
  without any (P, S, d) array).
- `make_train_tree.py` -> `train_tree.py --patch-shared [--patch-shared-bias]` (edit 8; works with and without
  `--tree`). The stored per-position arrays stay equal through training (equal starts, equal learning rates, equal
  gradients), so every existing script reads a shared run unchanged. config.json records `patch_shared`.
- `sample_tree.py`: for a `patch_shared` run the parameter table per trajectory holds one (S, d) dictionary per set
  (1024 states: about 1 M numbers per slice instead of 35 M; the per-position runs needed chunks of 50 and 9.5 h).
  Start check against the drift with per-position arrays (skipped above 2.7e8 history elements).
- Storage is still per position (1024 states: about 28 GB per run in `hidden_history.npz`, as much again in
  `slices/`); a compact storage format is not written yet.

**Tests (2026-11-30).**
- `jobs/test_trainer.sh` (4341775), check F: with `--patch-shared`, with and without `--tree`, Wp and Qp are equal at
  all positions in every stored slice (largest difference 0), the biases differ between positions; all older checks
  pass (without the option the trainer is still the locked trainer bit for bit).
- `test_tree.py` (4341830), check G: tying, gradient equal at all positions, `shared_force` = `tree_force` with the
  dictionary repeated = `lm.patch_terms` without J.
- `test_shared_sampler.py` (4341831): the compact drift equals `sample_latent`'s drift (no tree) and the tree drift
  with per-position arrays (rel. 1e-16; SDE and ODE; random history of the grey CIFAR geometry).

**First runs: grey CIFAR, K16, 16x16 every 4 px from slice 10 + 8x8 every 2 px from slice 55, seed 1**
(`jobs/submit_shared_2026-11-30.sh`, `jobs/submit_shared_eval.sh`; submitted 2026-11-30 15:00-15:25). Each run gets
SDE + quench 1, SNR corrector 2:0.16 + quench 1 (n = 2000), Inception FID, held-out loss, copy count.

| run | states per patch unit | tree | train | sample / corrector | Inception | held-out | copies |
|---|---|---|---|---|---|---|---|
| A | 64 shared | no | 4341814 | 4341815 / 4341816 | 4341817 | 4343597 | 4341819 |
| B | 256 shared | no | 4341820 | 4341840 / 4341841 | 4341842 | 4343598 | 4341844 |
| C | 1024 shared | no | 4341821 | 4341845 / 4341846 | 4341847 | 4343599 | 4341849 |
| D | 64 shared | yes | 4341822 | 4341823 / 4341824 | 4341825 | 4343600 | 4341827 |

Gallery after A (locked / shared 64 / tree; 4341861):
`out/galleries/2026-11-30_cifar10-grey_K16-64-states_shared-patch-dictionary-vs-per-position-dictionaries_locked-and-tree_SDE-quench1-and-SNR-corrector-quench1`.
Run names: `cifar32g_K16_..._mixst_[tree_]sharedpatch_patch16s4S<S>on10+patch8s2S<S>on55_seed1`.
To compare with (per-position dictionaries, SDE / corrector): 64 states 79.63 / 71.19; 256 states 76.88 / 69.92;
1024 states 89.94 / -; tree with 64 states 73.17 / 66.00.
Queue on 2026-11-30 15:30: the cluster is busy; A was given a start within the hour, B-D scheduler estimates of
2026-12-02 (worst case; a time limit cannot be changed after submission here).

Questions these runs answer: (1) how much is lost (or gained) at 64 states when 169 dictionaries become one;
(2) whether more shared states now help where more per-position states hurt (held-out loss at t <= 1);
(3) whether the tree's gain survives with a shared dictionary.

**State 2026-11-30 20:15.** A trained in 1 h 29 min (4341814, done 16:46). Its sampling job has been waiting for a
GPU since then (scheduler estimate 21:07); B, C, D have not started (estimates 12-01 03:20-04:00). The first held-out
jobs passed `--slices` unquoted and failed or were cancelled (4341818, 4341826, 4341843, 4341848); resubmitted with
the ids in the table. Loss on TRAINING images at the end of each slice (the trainer's "val"), A against the locked
model with per-position dictionaries:

| slice (t) | 30 (3.48) | 60 (1.97) | 80 (0.96) | 90 (0.45) | 97 (0.10) | 99 (0) |
|---|---|---|---|---|---|---|
| locked, 64 states per position | -25190 | -23289 | -21930 | -23858 | -33493 | -44122 |
| A, 64 shared states | -25185 | -23180 | -21478 | -22845 | -31470 | -42341 |
| difference | +5 | +108 | +452 | +1013 | +2022 | +1781 |

As expected with 170 times fewer patch couplings, the shared model fits the training images worse from t = 2 down.
Whether it is better or worse on held-out images and in the samples is what the pending jobs measure.

### RESULTS 2026-12-01 09:15: shared dictionary with 64 and 256 states (A, B); C and D still training

Inception FID (n = 2000; jobs 4341817, 4341842; floor 13.74):

| model (K16, seed 1) | patch couplings | SDE + quench 1 | SNR corrector + quench 1 | copies of 2000 |
|---|---|---|---|---|
| per position, 64 states (locked) | 2.20 M | 79.63 (0.99) | 71.19 (0.65) | 0 |
| per position, 256 states | 8.81 M | 76.88 | 69.92 | 0 |
| per position, 64 states, tree | 2.20 M + J | 73.17 (0.52) | **66.00** (0.58) | 0 |
| **shared, 64 states (A)** | 0.04 M | 93.07 (0.78) | 84.30 (1.10) | 0 |
| **shared, 256 states (B)** | 0.16 M | 77.47 (0.83) | 71.09 (0.58) | 0 |

Loss on held-out test images against the locked model (negative = better; `heldout_loss.py`, 2048 images, 4343597 / 4343598),
and the train / test gap of each model:

| t | 3.99 | 2.98 | 1.97 | 0.96 | 0.71 | 0.45 | 0.25 | 0.10 | 0 |
|---|---|---|---|---|---|---|---|---|---|
| tree (per position) | -0.4 | -13.9 | -35.5 | +55.7 | +102 | +162 | +247 | +470 | +925 |
| shared, 64 states | -0.4 | +30.5 | +34.1 | +22.2 | +4.0 | -68.6 | -369 | -1336 | -4869 |
| shared, 256 states | -0.9 | +0.9 | -58.3 | -335 | -510 | -939 | -1873 | -4082 | -10332 |
| gap, locked | 2 | 20 | 87 | 446 | 626 | 1092 | 1942 | 3511 | 6949 |
| gap, shared 64 states | 2 | 18 | 13 | 16 | -10 | 18 | 52 | 128 | 448 |
| gap, shared 256 states | 2 | 13 | 21 | 37 | 34 | 78 | 178 | 399 | 1259 |

What this shows:
- **The shared dictionary removes the train / test gap** (t = 0: 6949 -> 448 at 64 states, 1259 at 256) and with 256
  states gives a far better loss on held-out images than any per-position model at every t <= 2 (t = 0: -10332; the
  per-position models got worse on held-out images with every doubling of states). With 256 shared states the loss
  on TRAINING images is also better than the locked model's for t <= 0.25 (t = 0: -4643), with 14 times fewer patch
  couplings.
- **The samples do not follow.** 64 shared states are clearly worse (93.1 / 84.3 against 79.6 / 71.2); 256 shared
  states equal the locked model (77.5 / 71.1; SDE 2.2 better, about 2 sd; corrector equal) and the per-position
  256-state model (76.9 / 69.9), and stay behind the tree (73.2 / 66.0).
- The FIDs line up with the held-out loss at t = 3, not at low noise: shared 64 +30 -> 93.1; locked 0 -> 79.6;
  shared 256 +1 -> 77.5; tree -14 -> 73.2 (four points; a pattern, not a proof). At t = 3 the image is a layout, and
  a better dictionary of local templates does not help with that; the tree does.
- Gallery looked at (`out/galleries/2026-12-01_cifar10-grey_K16_shared-patch-dictionary-64-and-256-states_vs_per-position-dictionaries-64-states_locked-and-tree_SDE-quench1-and-SNR-corrector-quench1`,
  4346805; the first one with A only: 4341861): the same layout in every row of a column; the 64-state shared row is
  the most broken up (speckle, fragments), the 256-state shared row looks like the locked row. No objects in any row.
- Cost: A trained in 1 h 29 min, B in 3 h 51 min; sampling 2000 images took 20 / 31 min with the compact sampler
  (per-position 256 states: 4.5 h for the corrector set). Its start check passed on run A (rel. 7.9e-16; skipped for
  B, whose per-position history is above the limit).
- Copies: none in A or B.

Still running: C (1024 shared states, 4341821) and D (64 shared states with the tree, 4341822), both at slice 92 of
99 at 09:00 (about 17 min per slice); their evaluations are chained.
**Submitted 2026-12-01 09:25 on the user's go: E = the tree on 256 shared states** (do the two gains add? the shared
dictionary's is at t <= 2, the tree's at t >= 2). Train 4346811 (60 h limit, 96 G; expected 27-46 h from the tree's
cost factor on the 3 h 51 min of run B; GPU memory with 256 states inside the tree sum is untested, the first risk
point is slice 55), sample 4346812, corrector 4346813, Inception 4346814, held-out 4346815, copies 4346816.
Run `cifar32g_K16_..._mixst_tree_sharedpatch_patch16s4S256on10+patch8s2S256on55_seed1`.

### Shared dictionary on CelebA-32 (submitted 2026-12-01 09:40; the user asked for it)

The same recipe as runs A and B with problem `celeba32g` (K16, 16x16 every 4 px from slice 10, 8x8 every 2 px from
slice 55, seed 1, no tree). CelebA faces are aligned, so here a dictionary per position has a real advantage; the
question is how much of it a shared dictionary loses, and whether the train / test gap closes as on CIFAR.

| shared states | train | sample / corrector | Inception | held-out | copies |
|---|---|---|---|---|---|
| 64 | 4346817 | 4346818 / 4346819 | 4346820 | 4346821 | 4346822 |
| 256 | 4346823 | 4346824 / 4346825 | 4346826 | 4346827 | 4346828 |

Gallery after both (4346834): `out/galleries/2026-12-01_celeba32_K16_shared-patch-dictionary-64-and-256-states_vs_per-position-dictionaries-64-states_locked-and-tree_SDE-quench1-and-SNR-corrector-quench1`.
To compare with (per-position, SDE + quench 1): locked 20.20 (SNR corrector 19.95), tree 18.28.
Not submitted yet: 1024 shared states and the tree on a shared dictionary for CelebA-32 (after the CIFAR runs C, D, E
show what they give and that E fits GPU memory). `jobs/submit_shared_eval.sh` now takes `PROB=celeba32g`.

### Patch-layer delay sweep on the CelebA-32 tree (submitted 2026-12-01; sanity check on the user's go)

`sample_lag.py` on the jointly trained tree (18.28 without delay), tau2 = 0.003, 0.01, 0.03, 0.1, 0.3, n = 2000,
quench 1, nothing re-trained (jobs 4346877 4346878 4346879 4346880 4346881); Inception 4346882; gallery 4346883:
`out/galleries/2026-12-01_celeba32_tree-trained-jointly_patch-layer-with-delay-0.003-to-0.3_nothing-retrained_SDE-quench1`.
Expectation of the user and mine: no gain (the model was trained with instantaneous hidden layers); the test of
Krotov's idea proper is training with the delay, which is not built.

### RESULTS 2026-12-01 14:15: shared dictionary with the tree (D), 1024 states (C, partly), and CelebA-32

**Grey CIFAR (K16, seed 1, n = 2000; Inception 4341825; floor 13.74):**

| model | SDE + quench 1 | SNR corrector + quench 1 | held-out loss vs locked at t = 2.98 / 1.97 / 0.96 / 0 | train / test gap at t = 0 |
|---|---|---|---|---|
| per position, 64 states (locked) | 79.63 | 71.19 | 0 / 0 / 0 / 0 | 6949 |
| per position, 64 states, tree | 73.17 | **66.00** | -14 / -36 / +56 / +925 | 7650 |
| shared, 64 states (A) | 93.07 | 84.30 | +31 / +34 / +22 / -4869 | 448 |
| shared, 64 states, tree (D) | 90.38 (0.66) | 80.26 (0.61) | +12 / +1 / +60 / -3988 | 1297 |
| shared, 256 states (B) | 77.47 | 71.09 | +1 / -58 / -335 / -10332 | 1259 |
| shared, 1024 states (C) | sampling done, FID pending | corrector running | -9 / -96 / -528 / -12750 | 4357 |

- D: the tree helps the 64-state shared dictionary by 2.7 (SDE) and 4.0 (corrector), less than it helps the
  per-position model (6.5 / 5.2), and the result stays far behind the locked model: a tree does not repair a
  dictionary that is too small. Copies: 0 (4341827). Training 13 h 43 min.
- C (held-out 4343599): the loss on held-out images keeps improving with more shared states at every t (t = 0:
  -4869 -> -10332 -> -12750), now also at t = 3 (-9, the first shared model better than the locked one there).
  The gap grows again (4357 at t = 0) but stays below the locked model's. Training 13 h 31 min; SDE sampling 1 h 25.
- E (tree on 256 shared states, 4346811): past slice 55 (GPU memory holds); 27 min per slice from there, so about
  another 22 h (finish around 12-02 noon).

**CelebA-32 (K16, seed 1, n = 2000; Inception 4346820, 4346826; floor 6.43):**

| model | SDE + quench 1 | SNR corrector + quench 1 | held-out loss vs locked at t = 2.98 / 1.97 / 0.96 / 0 | train / test gap at t = 0 |
|---|---|---|---|---|
| per position, 64 states (locked) | 20.20 | 19.95 | 0 / 0 / 0 / 0 | 1895 |
| per position, 64 states, tree | **18.28** | - | -11 / -49 / -49 / +223 | 2343 |
| shared, 64 states | 36.04 (0.58) | 32.14 (0.43) | +48 / +210 / +805 / +5912 | -273 |
| shared, 256 states | 27.13 (0.40) | 26.63 (0.30) | +14 / +71 / +306 / -1604 | -108 |

- On aligned faces a shared dictionary is clearly worse: +16 FID at 64 states, +7 at 256. The held-out loss is worse
  than the locked model's at every noise level except t = 0 with 256 states. The train / test gap is gone here too,
  but on CelebA-32 the locked model's gap was small to begin with (1895 against 6949 on CIFAR).
- Gallery looked at (4346834, `out/galleries/2026-12-01_celeba32_K16_shared-patch-dictionary-64-and-256-states_vs_per-position-dictionaries-64-states_locked-and-tree_SDE-quench1-and-SNR-corrector-quench1`):
  the same face in every row of a column; with the shared dictionary eyes, mouths and face outlines are rougher and
  more often misplaced or doubled (64 states worst); 256 states are closer to the locked row but still visibly worse.
- Copies: 0 in both (4346822, 4346828; real test images meet the criterion in 0.35% on CelebA-32).
- Training 1 h 26 min (64 states) and 3 h 43 min (256 states).

**Reading so far.** The shared dictionary does what it was built for on unaligned images (CIFAR: no overfitting, more
states keep helping on held-out images) and costs quality where position matters (CelebA). On CIFAR the FID has so
far followed the held-out loss around t = 3, so C (-9 there) and E are the runs that say whether this turns into
better samples.

**Delay sweep (CelebA-32 tree):** tau2 = 0.1 and 0.3 sampled (2 h 40 min, 1 h 22 min); 0.03 finishes about 16:00,
0.01 about 21:45 (limit 22:04). **0.003 cancelled (4346877):** 3.3 h per chunk of 250, 26 h for 2000 against a 12 h
limit (the delay equation is stiff at small tau2); the 16-trajectory test of 11-28 already showed it reproduces the
usual samples. Inception 4346882 runs after the last one; gallery 4347528 (replaces 4346883).
CIFAR gallery of all shared runs so far: 4347529 (after C's corrector set).

**Convergence of the CelebA-32 shared runs (2026-12-01, `convergence_report.py`, job 4347547; the user asked).**
Change of the training-image loss over the last third of a slice's steps (* = still falling beyond 3 standard errors):

| t | 2.98 | 1.97 | 0.96 | 0.45 | 0.10 | 0 | sum over slices with t < 0.5 |
|---|---|---|---|---|---|---|---|
| locked | -0.2 | -2.0 * | -4.4 * | -13 * | -124 * | -467 * | -1052 |
| shared, 64 states | -0.3 | -0.7 | -2.5 * | -9 * | -47 * | -301 * | -565 |
| shared, 256 states | -0.2 | -0.8 | -2.8 * | -10 * | -67 * | -456 * | -822 |

The shared runs are converged to the same degree as the locked run or slightly better: flat for t >= 1.5, still
falling at low noise as every run with the paper's steps (about 1 FID per 1000 at t = 0, so under 1 FID left;
4 x late steps gave the locked model 0.7). Their deficit against the locked model sits where they are converged
(held-out loss +71 / +210 at t = 1.97 with a last-third change below 1), so it is not a convergence effect.
Not excluded: a flat loss at a worse point than the optimiser could reach with other settings (the shared couplings
use the per-position learning-rate scales, although their gradient is an average over all positions).

### RESULT 2026-12-01 14:35: 1024 shared states on grey CIFAR (C) = 74.30 / 69.21; assessment

Inception 4341847, copies 4341849, gallery 4347529
(`out/galleries/2026-12-01_cifar10-grey_K16_shared-patch-dictionary-64-256-1024-states_and-64-states-with-tree_vs_per-position-dictionaries_locked-and-tree_SDE-quench1-and-SNR-corrector-quench1`):

| model (grey CIFAR, K16) | SDE + quench 1 | SNR corrector + quench 1 | held-out loss vs locked at t = 2.98 |
|---|---|---|---|
| shared, 64 states | 93.07 | 84.30 | +31 |
| shared, 64 states, tree | 90.38 | 80.26 | +12 |
| per position, 64 states (locked) | 79.63 | 71.19 | 0 |
| shared, 256 states | 77.47 | 71.09 | +1 |
| **shared, 1024 states (C)** | **74.30** (1.00) | **69.21** (0.80) | -9 |
| per position, 64 states, tree | 73.17 | 66.00 | -14 |

- 1024 shared states: 5.3 (SDE) and 2.0 (corrector) better than the locked model, just behind the tree. Each factor
  of 4 in shared states gave -15.6, then -3.2 (SDE): the gain is flattening. Copies: 0.
- Six models now order by their held-out loss at t = 3 almost exactly as by FID (only locked / shared 256 swap,
  within noise). The large gains at low noise (t = 0: -12750 for 1024 states) do not show in the samples.
- Gallery looked at: the same layouts in every row of a column, in all twelve rows; the 1024-state rows look like
  the locked rows; no objects anywhere.

**Assessment given to the user (2026-12-01 afternoon, my opinion; the user asked whether to give up on CIFAR).**
Every lever moved grey CIFAR within 66-93 and no gallery changed in kind: SNR corrector -5 to -8, tree -6.5,
1024 shared states -5, K 16 -> 6144 -6, more per-position states -3, longer late training -1 to -2. Reading: all
hidden units are choices among templates; that suits aligned images and not unaligned natural images, where the
coarse content varies continuously and objects are compositions. Proposed: no more capacity runs; CIFAR is not a
result for this paper; a bounded set of last tests that each address a different cause, all with existing code:
(1) `sample_latent.py --oracle-start K` on CIFAR (where along the reverse process is the quality lost);
(2) continuous hidden modes, `train_latent.py --harmonic R` (built 11-12, no gain on MNIST where the data are
clustered, never run on natural images, whose coarse content is close to Gaussian); (3) bond units of the review
folder on CIFAR; (4) run E. Depth with hidden-hidden couplings that must be simulated (Krotov's network proper)
is the route I believe in for objects, and it is a separate project with another learning rule. Awaiting the
user's decision; nothing of (1)-(3) submitted.

### RESULTS 2026-12-03 05:15: tree on 256 shared states = 69.17 / 61.66 (best grey CIFAR); delay sweep; oracle starts submitted

**E = the tree on 256 shared states, grey CIFAR (train 4346811, 28 h 27 min; Inception 4346814; held-out 4346815;
copies 4346816; gallery 4378573,**
`out/galleries/2026-12-03_cifar10-grey_K16_best-model_tree-on-shared-patch-dictionary-256-states_vs_locked_tree_shared-256_shared-1024_SDE-quench1-and-SNR-corrector-quench1`**):**

| model (grey CIFAR, K16) | SDE + quench 1 | SNR corrector + quench 1 | held-out loss vs locked at t = 2.98 / 1.97 / 0.96 / 0 |
|---|---|---|---|
| per position, 64 states (locked) | 79.63 | 71.19 | 0 / 0 / 0 / 0 |
| per position, 64 states, tree | 73.17 | 66.00 | -14 / -36 / +56 / +925 |
| shared, 256 states | 77.47 | 71.09 | +1 / -58 / -335 / -10332 |
| shared, 1024 states | 74.30 | 69.21 | -9 / -96 / -528 / -12750 |
| **shared, 256 states, tree (E)** | **69.17** (0.81) | **61.66** (0.43) | -11 / -66 / -198 / -7900 |

- The two gains add: the tree takes the 256-state shared dictionary from 77.5 / 71.1 to 69.2 / 61.7 (-8.3 / -9.4;
  on per-position dictionaries the tree gave -6.5 / -5.2). 61.66 is the best grey CIFAR number so far (-4.3 on the
  per-position tree, -9.5 on the locked model with corrector).
- Held-out loss: better than the locked model at every noise level, the first model with that property (the
  per-position tree was worse for t <= 1).
- Copies: 0 of 2000 with either sampler.
- Gallery looked at: the same layouts as every other row; shapes a little more defined in the E rows; still no
  objects. The number moved, the kind of image did not.

**Delay sweep on the CelebA-32 tree (sanity check; Inception 4346882; gallery 4347528,**
`out/galleries/2026-12-01_celeba32_tree-trained-jointly_patch-layer-with-delay-0.01-to-0.3_nothing-retrained_SDE-quench1`**):**

| patch-layer delay tau2 | none | 0.01 | 0.03 | 0.1 | 0.3 |
|---|---|---|---|---|---|
| Inception FID (SDE + quench 1) | 18.28 | 19.31 | 22.01 | 32.96 | 68.81 |

Monotonically worse with the delay, as the user and I expected for a model trained with instantaneous hidden layers.
A delay of 0.01 already costs 1 FID (the pixels' fastest relaxation time is about 0.03). Sampling time grows as the
delay shrinks (stiff): 1.4 h at 0.3, 11.6 h at 0.01. Nothing here speaks to a model trained with the delay.

**Oracle starts on grey CIFAR (submitted 2026-12-03 05:10 on the user's go).** `--oracle-start K`: the reverse process
starts at slice K from noised TRAINING images (the exact forward distribution at t_K; the same 2000 images and noise
for every K and model) and the model runs from t_K to 0; SDE + quench 1, n = 2000. Locked model and per-position tree:

| slice K (t_K) | 20 (3.99) | 40 (2.98) | 50 (2.47) | 60 (1.97) | 70 (1.46) | 80 (0.96) | 90 (0.45) |
|---|---|---|---|---|---|---|---|
| locked | 4378580 | 4378582 | 4378584 | 4378586 | 4378588 | 4378590 | 4378592 |
| tree | 4378581 | 4378583 | 4378585 | 4378587 | 4378589 | 4378591 | 4378593 |

Inception 4378594; gallery 4378595 (the first submission 4378557-72 had 4 h limits and was planned by the scheduler
one job after another until 12-05 14:00; cancelled before any started and resubmitted with 1 h 30 limits at 05:12;
scheduler estimates now 12-04 07:20 to 12-05 05:00, worst case):
`out/galleries/2026-12-03_cifar10-grey_K16-64-states_oracle-start_reverse-process-started-from-noised-training-images-at-t-3.99-to-0.45_locked-and-tree_SDE-quench1`.
Reading rule: FID against t_K shows above which noise level the model's own reverse process loses the quality.

### Principal-component hidden modes on grey CIFAR (submitted 2026-12-03 05:40 on the user's go)

**Idea (the user, 2026-12-03): a linear encoder / decoder, tried with principal components.** Version 1 = the
principal components as coordinates, all noise levels unchanged: the model gets R hidden oscillators along the R
strongest principal directions of the data (summed out exactly, F_h = -1/2 sum_j (v_j . x + c_j)^2), which give it
the smooth, nearly Gaussian part of the images that on-site terms plus neighbour springs cannot represent at
intermediate noise. This is the locked trainer's `--harmonic R` (built 2026-11-12; no gain on MNIST, never run on
natural images). Settings as in the reviewed MNIST runs: `--harmonic-ref within --harmonic-lr-tmin 1`
(the reference counts only the covariance the 16 prototypes do not carry). Locked recipe otherwise (K16,
per-position 64-state patches, no tree), via `train_tree.py` so that the runs live in this folder's `out/`.

Data statistics of grey CIFAR (job 4378641, `make_data_stats.py`; cache `out/latent_physical_SGM/data_stats/cifar32g.npz`):
eigenvalues 307 / 126 / 41 / 8.0 / 1.29 / 0.16 for components 1 / 2 / 4 / 16 / 64 / 256 (pixel variance 1); the
first 1 / 4 / 16 / 64 / 256 components hold 30.4 / 54.3 / 74.4 / 88.5 / 97.2 % of the variance.

| R (modes) | train | sample / corrector | Inception | held-out | copies |
|---|---|---|---|---|---|
| 64 | 4378642 | 4378643 / 4378644 | 4378645 | 4378646 | 4378647 |
| 256 | 4378648 | 4378649 / 4378650 | 4378651 | 4378652 | 4378653 |
| 1024 (the full rotation) | 4378654 | 4378655 / 4378656 | 4378657 | 4378658 | 4378659 |

Gallery 4378660: `out/galleries/2026-12-03_cifar10-grey_K16-64-states_locked-recipe_plus-principal-component-hidden-modes-64-256-1024_SDE-quench1-and-SNR-corrector-quench1`
(also linked in the main folder `out/latent_physical_SGM/galleries/`, as all December galleries since 12-03).
To compare with: locked 79.63 / 71.19 (SDE / corrector). Run names `cifar32g_K16_..._mixst_harmonic<R>within_patch16s4S64on10+patch8s2S64on55_seed1`.
`heldout_loss.py` now passes a run's harmonic modes (members V, c) to the loss (it dropped them before; no earlier
run had any). Scheduler estimates for the trainings: 12-04 19:00 to 12-05 01:00 (worst case).
Decision rule agreed with the user: if this helps, put it under the tree on shared patches and check a truncated
version (a true reduced latent space); if not, drop the linear encoder idea.

### RESULT 2026-12-03 11:40: oracle starts on grey CIFAR; principal-component runs trained

Jobs 4378580-93 (9-36 min each), Inception 4378594, gallery 4378595:
`out/galleries/2026-12-03_cifar10-grey_K16-64-states_oracle-start_reverse-process-started-from-noised-training-images-at-t-3.99-to-0.45_locked-and-tree_SDE-quench1`
(linked in the main galleries folder). The reverse process starts from noised TRAINING images at time t (the same
2000 images and noise in every run) and the model does the rest; SDE + quench 1; Inception FID, floor 13.74:

| real until t = | 5 (noise start) | 3.99 | 2.98 | 2.47 | 1.97 | 1.46 | 0.96 | 0.45 |
|---|---|---|---|---|---|---|---|---|
| locked (per position, 64 states) | 79.63 | 78.14 | 73.82 | 69.86 | 61.61 | 52.67 | 41.61 | 30.01 |
| tree (per position) | 73.17 | 71.66 | 69.34 | 65.12 | 58.00 | 49.54 | 39.69 | 29.13 |
| tree's advantage | 6.5 | 6.5 | 4.5 | 4.7 | 3.6 | 3.1 | 1.9 | 0.9 |

- **No single noise range carries the loss.** FID falls steadily as more of the process is real; per interval the
  locked model loses 1.5 (t 5 -> 4), 4.3 (4 -> 3), 4.0 (3 -> 2.5), 8.3 (2.5 -> 2), 8.9 (2 -> 1.5), 11.1 (1.5 -> 1),
  11.6 (1 -> 0.45) and 16.3 between t = 0.45 and the floor. More than half of the excess FID arises below t = 1.5.
  My expectation ("lost above t = 1") was wrong for the FID.
- **The images tell a sharper story (gallery looked at).** Started at t <= 1.46 the samples are recognisable objects
  (aeroplane, horse, cat, truck, deer: the training image's object, smoother, with less fine detail). At t = 1.97
  about half of them are still readable. At t = 2.47 and above they are the usual blobs with the right coarse
  brightness layout. So the model can keep and refine an object once its shape is there, and it cannot create the
  shape: that happens between t of about 2.5 and 1.5, where the number of principal components above the noise
  (variance e^-2t lam_i against T (1 - e^-2t), T = 0.02) grows from a few dozen to more than a hundred.
- **The tree's advantage is made at high noise** (6.5 at the noise start, 3.6 from t = 2, 0.9 from t = 0.45), as its
  held-out loss said.
- Two separate deficits follow: (1) shape creation at t = 1.5-2.5, which decides whether an image is an object;
  (2) fidelity of detail below t = 1.5, which still costs about 39 FID above the floor even with a real shape.
- Caveats: the starts are training images, and the per-position models fit training images much better than held-out
  ones at low noise (gap 6949 at t = 0), so on new images the low-noise rows would be worse; FID is not additive, the
  per-interval numbers are differences of the curve.
- Not done: the same curve for the shared-dictionary models, whose low-noise loss on held-out images is far better
  (their rows from t <= 1 should show whether deficit (2) shrinks).

**Principal-component modes: trainings finished (4378642 / 4378648 / 4378654: 1 h 34 / 1 h 35 / 1 h 48).** Loss on
TRAINING images at the end of a slice, against the locked model (negative = better):

| modes | t = 2.98 | 2.47 | 1.97 | 1.46 | 0.96 | 0.45 | 0.10 | 0 |
|---|---|---|---|---|---|---|---|---|
| 64 | -3 | -35 | -22 | -55 | -61 | -88 | -326 | -642 |
| 256 | -5 | -35 | -19 | -55 | -87 | -183 | -973 | -2257 |
| 1024 | -6 | -37 | -20 | -55 | -90 | -231 | -1702 | -4409 |

The modes help the training loss mostly at low noise and little where the shape forms; samples pending. The first
evaluation chains (8 h limits; scheduler estimates 12-04 15:20 and later) were cancelled while pending and
resubmitted with 2 h limits at 11:40: 64 modes sample 4380008 / corrector 4380009 / Inception 4380010 / held-out
4380011 / copies 4380012; 256 modes 4380013-17; 1024 modes 4380018-22; gallery 4380023.
`jobs/submit_shared_eval.sh` takes `TLIM=` and `none` as the training job now.

### 8x8 patch set switched on earlier (submitted 2026-12-03 11:55; the user's idea after the oracle starts)

The oracle starts put the creation of object shapes at t = 1.5-2.5; the locked recipe switches the 8x8 set on at
slice 55 (t = 2.22), in the middle of that range (the 16x16 set is on from slice 10, t = 4.49). Evidence from the
locked CIFAR training log (4317514) that the 8x8 set is wanted earlier: at its switch-on the 16x16 set's force drops
at once from 0.0554 (slice 54) to 0.0419 (slice 55), and the training-image loss, which had been rising by about
100 per slice (-24093 at slice 50, -23701 at slice 54), stays flat for that slice (-23710). For comparison, the
tree's whole gain at t = 2-3 is 14-36.

Locked recipe otherwise (K16, per-position 64 states, no tree), seed 1:

| 8x8 set from | train | sample / corrector | Inception | held-out | copies |
|---|---|---|---|---|---|
| slice 30 (t = 3.48) | 4380092 | 4380093 / 4380094 | 4380095 | 4380096 | 4380097 |
| slice 10 (t = 4.49, with the 16x16 set) | 4380098 | 4380099 / 4380100 | 4380101 | 4380102 | 4380103 |

Gallery 4380104: `out/galleries/2026-12-03_cifar10-grey_K16-64-states_locked-recipe_8x8-patch-set-switched-on-at-t2.22-locked_vs_t3.48_vs_t4.49_SDE-quench1-and-SNR-corrector-quench1`
(linked in the main galleries folder). To compare with: 79.63 / 71.19 (switch-on at t = 2.22).

### Oracle starts from HELD-OUT test images (submitted 2026-12-03 12:15; the user asked)

`sample_oracle_heldout.py` (new, this folder): `--oracle-start K` with x0 taken from the test split instead of the
training images (the same 2000 test images and noise for every run and K; prepared like the training images, with the
training set's mean and std). It wraps `sample_tree.py`, so tree and shared-dictionary runs work; `--locked-root` for
a run in the locked out folder. Files `samples/sde_base_n2000_heldout-test-images_oracle<K>[_q1].npy`. Not tested
before submission: the first finished job is the test.

| slice K (t_K) | 20 (3.99) | 40 (2.98) | 50 (2.47) | 60 (1.97) | 70 (1.46) | 80 (0.96) | 90 (0.45) |
|---|---|---|---|---|---|---|---|
| locked | 4380115 | 4380118 | 4380121 | 4380124 | 4380127 | 4380130 | 4380133 |
| tree (per position) | 4380116 | 4380119 | 4380122 | 4380125 | 4380128 | 4380131 | 4380134 |
| tree on 256 shared states (best model) | 4380117 | 4380120 | 4380123 | 4380126 | 4380129 | 4380132 | 4380135 |

Inception 4380136; gallery 4380137:
`out/galleries/2026-12-03_cifar10-grey_K16_oracle-start-from-HELD-OUT-test-images_at-t-3.99-to-0.45_locked_tree_and-tree-on-shared-256-states_SDE-quench1`
(linked in the main galleries folder). To compare with the training-image starts (locked / tree): 78.1 / 71.7,
73.8 / 69.3, 69.9 / 65.1, 61.6 / 58.0, 52.7 / 49.5, 41.6 / 39.7, 30.0 / 29.1. What to look for: whether the low-noise
columns get worse on images the model never saw (the per-position models' train / test gap is 6949 at t = 0), and
whether the shared dictionary (gap 3653 with the tree, far better held-out loss) does better there.

### RESULTS 2026-12-04 02:45: held-out oracle starts, principal-component modes, earlier 8x8 patches

**1. Oracle starts from held-out TEST images (jobs 4380115-35, Inception 4380136, gallery 4380137; the wrapper worked:
10,000 test images, normalised mean +0.013 and std 0.998 against 0 and 1 for the training images).** Inception FID,
SDE + quench 1, floor 13.74; the training-image starts of the morning in brackets:

| real until t = | 3.99 | 2.98 | 2.47 | 1.97 | 1.46 | 0.96 | 0.45 |
|---|---|---|---|---|---|---|---|
| locked | 78.73 (78.14) | 74.83 (73.82) | 71.26 (69.86) | 64.52 (61.61) | 56.07 (52.67) | 43.88 (41.61) | 31.87 (30.01) |
| tree (per position) | 72.24 (71.66) | 68.25 (69.34) | 65.54 (65.12) | 60.52 (58.00) | 53.58 (49.54) | 42.87 (39.69) | 31.35 (29.13) |
| tree on 256 shared states | 68.11 | 65.55 | 63.19 | 58.62 | 51.56 | 41.90 | 32.34 |

- **Yes, the model also denoises images it has never seen.** The penalty against training images is 2-4 FID for
  starts at t <= 2 and about 1 above. Gallery looked at: from t <= 1.46 the test images come back as recognisable
  objects (car, dog's face, horse with rider, aeroplane, ship), smoother than the originals; at t = 1.97 about half;
  from t = 2.47 up blobs. The same picture as with training images.
- **The shared dictionary does not improve the low-noise part.** The best model is ahead at high-noise starts (68.1
  against 72.2 and 78.7 at t = 3.99) and its lead shrinks to nothing: 41.9 / 42.9 / 43.9 at t = 0.96 and 32.3 / 31.4 /
  31.9 at t = 0.45. Its much better held-out loss at low noise (-7900 at t = 0) does not show in these images.
- All three models land at 31-32 from t = 0.45 (floor 13.7). A loss that is the same for three different models
  suggests a cause outside the hidden units (the quench, the visible part, or the sampler). Check submitted:
  Inception of the same samples BEFORE the quench (t = 0.45, 0.96; and the locked noise-start samples), job 4389158.

**2. Principal-component hidden modes (Inception 4380010 / 15 / 20; held-out 4380011 / 16 / 21; copies 0; gallery 4380023):**

| modes | SDE + quench 1 | SNR corrector + quench 1 | held-out loss vs locked at t = 2.98 / 1.97 / 0.96 / 0 |
|---|---|---|---|
| 0 (locked) | 79.63 | 71.19 | 0 / 0 / 0 / 0 |
| 64 | 78.65 (0.74) | 70.38 (0.60) | -5 / -33 / -32 / -294 |
| 256 | 79.53 (0.74) | 71.85 (0.70) | -6 / -29 / -36 / -1324 |
| 1024 | 81.75 (0.57) | 74.54 (0.64) | -7 / -29 / -26 / -2653 |

No gain: 64 modes -1.0 / -0.8 (about one sd), 256 modes nothing, 1024 modes worse by 2-3. The loss on held-out
images improves at every noise level and the samples do not. By the rule agreed with the user the linear encoder
idea (principal components) is dropped.

**3. 8x8 patch set switched on earlier (Inception 4380095 / 4380101; held-out 4380096 / 4380102; copies 0; gallery 4380104):**

| 8x8 set from | SDE + quench 1 | SNR corrector + quench 1 | held-out loss vs locked at t = 2.98 / 1.97 / 0.96 / 0 |
|---|---|---|---|
| t = 2.22 (locked) | 79.63 | 71.19 | 0 / 0 / 0 / 0 |
| t = 3.48 | 79.64 (0.84) | 71.97 (0.85) | -9 / -22 / +16 / +129 |
| t = 4.49 | 79.31 (0.88) | 71.40 (0.73) | -5 / -20 / +10 / +57 |

No gain. The set does lower the loss where it is added (-9 at t = 3, -22 at t = 2), and the samples do not change.
My reading of the training log (the set "is wanted earlier") did not predict the FID.

**What these three results change.**
- The rule I had drawn from six models, "FID follows the held-out loss at t = 3", does not hold: the early 8x8 set
  gives -9 there (as much as 1024 shared states, which scored 74.3) and stays at 79.6; the modes give -5 to -7 and
  stay at 79. The loss at a single noise level is not a predictor of the samples.
- Improvements of the loss of a few tens at t = 2-3, by whatever means that is not the tree, do not move the samples.
  The tree remains the only change that moves them at high-noise starts.
- Both deficits stand: shapes are not created (t = 1.5-2.5), and about 18 FID is lost between t = 0.45 and the end
  by every model alike, on training and on test images.

### The quench does most of the cleaning at the end (2026-12-04 02:50; Inception 4389158, samples before the quench)

| samples (grey CIFAR, n = 2000) | before the quench | after quench 1 |
|---|---|---|
| locked, noise start | 152.72 | 79.63 |
| locked, real test image until t = 0.45 | 58.71 | 31.87 |
| tree, real test image until t = 0.45 | 58.67 | 31.35 |
| tree on 256 shared states, real test image until t = 0.45 | 55.18 | 32.34 |
| locked, real test image until t = 0.96 | 85.79 | 43.88 |
| tree, real test image until t = 0.96 | 85.24 | 42.87 |
| tree on 256 shared states, real test image until t = 0.96 | 79.65 | 41.90 |

(Job 4389158 complete, 02:53.) Before the quench the shared dictionary is clearly ahead at low noise (55.2 against
58.7 from t = 0.45; 79.7 against 85.8 / 85.2 from t = 0.96), as its held-out loss says; after quench 1 the three
models are within 1-2 of each other. So the quench both does most of the cleaning and levels the models.
The reverse SDE ends with heavily noisy images (153 from a noise start); the deterministic relaxation of duration 1
at t = 0 removes 73 FID. Its duration was fixed on MNIST / Fashion (2026-11-15) and never scanned on CIFAR; the
review of 11-23 found that the best duration depends on the model. All models share this last stage, which fits
their identical 31-32 from t = 0.45. **Quench scan submitted** (existing samples, durations 0.1, 0.2, 0.5, 2, 4):
locked noise start 4389213, locked from a real test image at t = 0.45 4389214, best model (tree on 256 shared
states) noise start 4389215 and with the SNR corrector 4389216; Inception 4389217.

### RESULT 2026-12-04 03:30: quench-duration scan on grey CIFAR

Jobs 4389213-16 (3-7 min each), Inception 4389217. Existing samples re-quenched; Inception FID, n = 2000:

| quench duration | none | 0.1 | 0.2 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|---|---|
| locked, noise start | 152.72 | 142.97 | 131.67 | 101.99 | 79.63 | **75.78** | 81.81 |
| locked, real test image until t = 0.45 | 58.71 | 53.55 | 48.11 | 35.97 | **31.87** | 40.74 | 51.46 |
| best model (tree on 256 shared states), noise start | 141.32 | 128.33 | 113.52 | 82.70 | **69.17** | 77.88 | 94.33 |
| best model, SNR corrector | - | 106.29 | 93.91 | 69.21 | **61.66** | 73.81 | 92.94 |

- **The duration of 1 is close to the best one**: best for the best model and for the real-image start; the locked
  model from noise prefers 2 (75.78, 3.9 better than at 1). No large gain from retuning.
- **The quench is a trade-off, not a repair**: too short leaves the noise (140+), too long erodes the image (the
  real-image start goes from 31.9 back up to 51.5 at duration 4). At its best it still leaves a real image 18 FID
  above the floor. Reading: at the end of the SDE the fine detail is present as noise-like fluctuation (right
  strength, no structure), and the quench can only remove it, not turn it into structured detail.
- **Comparisons at a fixed duration of 1 are biased by a few FID**: the locked model's best is at 2, the best
  model's at 1, so their distance is 6.6 at each model's own best (75.78 against 69.17) and 10.5 at duration 1.
  Checking the other models: durations 0.5 / 0.7 / 1.4 / 2 submitted at 03:35 for locked (corrector), tree,
  shared 256, shared 1024, best model (0.7, 1.4), principal-component modes 64 and early 8x8 (jobs 4389352-63;
  Inception 4389364, 4389365).

### Longer correctors on grey CIFAR (submitted 2026-12-04 03:50; the user's question, and "an adiabatic limit?")

Sampling only. The SNR corrector so far used 2 steps per knot (5-8 FID on every CIFAR model); the fixed dwell (the
device's own Langevin dynamics under F at every interior knot) was never run on CIFAR (put on hold 11-28). On
CelebA-64 the dwell was better the longer it was (43.15 -> 40.46 / 38.23 / 36.46 at 0.03 / 0.1 / 0.3) and restored
the coordination of distant patches (19 % -> 81 % of real); on CelebA-32 it was slightly worse (20.20 -> 21.52 at 0.3).
The long-dwell limit is the adiabatic one: the system in thermal equilibrium under F_t at every noise level while the
parameters change slowly. (The reverse SDE itself run slowly is not that limit: its drift is twice the model's
force minus the harmonic part.)

| model | corrector | job | time limit |
|---|---|---|---|
| best (tree on 256 shared states) | SNR, 5 steps | 4389392 | 6 h |
| best | SNR, 10 steps | 4389393 | 10 h |
| best | dwell 0.1 | 4389394 | 10 h |
| best | dwell 0.3 | 4389395 | 24 h |
| locked | dwell 0.1 | 4389396 | 8 h |
| locked | dwell 0.3 | 4389397 | 20 h |

Each with quench 0.5, 1, 2; Inception 4389398 after all. To compare with: best model 69.17 (no corrector) and 61.66
(SNR, 2 steps); locked 79.63 / 71.19. Cost: a dwell of tau at 98 knots adds 98 tau of simulated time to the SDE's 5.
What it decides: if a longer dwell helps, part of the shape deficit is kinetic (coordination needs time); if not,
the model's energy does not contain the shapes.

### A slower forward process = more relaxation per unit of noise change (submitted 2026-12-04 04:10; the user's idea)

The user: "to reach the adiabatic limit, we could also slow down the forward process", and: "we don't have to wait
for the chain to equilibrate at each time point, or do we?" Both resolve in one decomposition of the reverse drift:

    x - 2 grad F  =  (x - grad F)      transport: carries p_t to the next noise level at the right rate
                   + (- grad F)        relaxation: with the noise sqrt(2T), Langevin dynamics that leaves p_t unchanged

- With exact scores the state has the right distribution p_t at every time without any waiting: the transport term
  accounts for the change of the distribution exactly. Equilibration is not needed for correctness.
- With model errors the transported distribution drifts off; the relaxation part pulls it back to the model's own
  p_t. More relaxation per unit of noise change = more error correction.
- The family with drift x - (1 + G^2) grad F and noise G sqrt(2T) has the same marginals for every G (exact scores):
  G -> 0 is pure transport (the PF-ODE), G = 1 today's reverse SDE, G -> infinity pure relaxation (the adiabatic
  limit). It is the sampler's `--noise-scale G` (built 2026-11-20). In device time, with the bath noise fixed, G is a
  forward process slowed by the factor G^2: the device is programmed with (1 + 1/G^2) F_t - (1/G^2) x^2/2 and its
  parameters are swept G^2 times more slowly. Nothing is retrained: the noise levels and their distributions are the
  same. The dwell is the stop-and-relax version of the same thing.

| model | G (slow-down G^2) | job | time limit |
|---|---|---|---|
| best (tree on 256 shared states) | 1.41 (2) | 4389551 | 4 h |
| best | 2 (4) | 4389552 | 8 h |
| best | 3 (9) | 4389553 | 14 h |
| best | 4 (16) | 4389554 | 24 h |
| locked | 2 (4) | 4389555 | 6 h |
| locked | 4 (16) | 4389556 | 16 h |

Each with quench 0.5, 1, 2; Inception 4389557. Compare with G = 1: best 69.17, locked 79.63 (quench 1). Simulation
cost grows about as (1 + G^2) / 2.

### RESULT 2026-12-04 05:50: every key CIFAR model at its own best quench

Inception 4389364, 4389365 (re-quenched existing samples). FID at each model's best duration (duration in brackets),
and at the fixed duration of 1 used so far:

| model (grey CIFAR, K16) | SDE at quench 1 | SDE, best | corrector at quench 1 | corrector, best |
|---|---|---|---|---|
| locked (per position, 64 states) | 79.63 | 75.32 (1.4) | 71.19 | 69.92 (1.4) |
| + principal-component modes, 64 | 78.65 | 75.32 (1.4) | - | - |
| + 8x8 set from t = 4.49 | 79.31 | 75.68 (1.4) | - | - |
| tree (per position) | 73.17 | 69.47 (1.4) | 66.00 | 64.35 (1.4) |
| shared, 256 states | 77.47 | 77.47 (1) | 71.09 | 71.09 (1) |
| shared, 1024 states | 74.30 | 70.88 (0.7) | 69.21 | 64.28 (0.7) |
| tree on 256 shared states | 69.17 | 69.17 (1) | 61.66 | **61.66** (1) |

Full scan (0.5 / 0.7 / 1 / 1.4 / 2): locked SDE 102.0 / 89.5 / 79.6 / 75.3 / 75.8, corrector 87.2 / 77.6 / 71.2 / 69.9 / 72.5;
tree SDE 95.1 / 82.7 / 73.2 / 69.5 / 70.7, corrector 82.2 / 72.9 / 66.0 / 64.4 / 66.6; shared 256 SDE 88.6 / 80.6 / 77.5 /
80.5 / 88.7, corrector 76.7 / 71.2 / 71.1 / 76.6 / 86.4; shared 1024 SDE 73.6 / 70.9 / 74.3 / 81.6 / 90.7, corrector 64.8 /
64.3 / 69.2 / 78.1 / 89.3; tree on shared 256 SDE 82.7 / 73.6 / 69.2 / 70.9 / 77.9, corrector 69.2 / 63.3 / 61.7 / 65.7 / 73.8.

- Per-position models want a longer quench (about 1.4), shared dictionaries a shorter one (0.7-1): the more states,
  the shorter. The fixed duration of 1 cost the per-position models about 4 and the 1024-state model 3.4-4.9.
- What holds: the tree gains about 6 on per-position dictionaries (75.3 -> 69.5; 69.9 -> 64.4); the principal-component
  modes and the early 8x8 set give nothing; the tree on 256 shared states is the best with the corrector (61.66).
- What changes: 1024 shared states without a tree are as good as the per-position tree (70.9 / 64.3 against 69.5 /
  64.4), so "only the tree moves the samples" was too strong: a large shared dictionary does too. And the best
  model's lead over the per-position tree is 2.7 with the corrector and nothing without (69.2 against 69.5).
- Quench durations between 1 and 1.4 (and 0.7-1 for the shared models) are not resolved finer than this grid.

### RESULT 2026-12-04 10:00: longer correctors help on grey CIFAR (new best 54.96)

Inception 4389802 and 4389398 (the latter still scoring the locked dwell 0.3 rows). Inception FID, n = 2000:

| best model (tree on 256 shared states) | quench 0.5 | quench 1 | quench 2 |
|---|---|---|---|
| no corrector | 82.70 | 69.17 | 77.88 |
| SNR corrector, 2 steps | 69.21 | 61.66 | 73.81 |
| SNR corrector, 5 steps | 58.91 | 57.52 | 74.35 |
| SNR corrector, 10 steps | **54.96** | 56.27 | 73.25 |
| dwell 0.1 | 68.00 | 63.70 | 77.75 |
| dwell 0.3 | 61.15 | 63.13 | 79.79 |

| locked | quench 0.5 | quench 1 | quench 2 |
|---|---|---|---|
| no corrector | 101.99 | 79.63 | 75.78 |
| SNR corrector, 2 steps | 87.17 | 71.19 | 72.47 |
| dwell 0.1 | 86.57 | 72.60 | 75.92 |
| dwell 0.3 | 77.34 | 68.61 | 75.48 |

- **More corrector steps help, monotonically so far**: 61.66 -> 57.52 -> 54.96 for 2 / 5 / 10 steps, each at its best
  quench. 54.96 is the new best grey CIFAR number (-6.7 on the 2-step corrector, -14.2 on no corrector).
- The best quench gets shorter as the corrector gets longer (1, 1, 0.5): a longer corrector leaves less for the
  quench to clean. Finer quench values (0.3, 0.7) for 5 and 10 steps: jobs 4390907 / 4390908, Inception 4390909.
- **The fixed dwell helps less than the SNR steps**: 61.15 at dwell 0.3 (quench 0.5) and 63.70 at 0.1, against 54.96.
  The SNR corrector sets its step per sample from the size of the force; the dwell is the same time for every image.
- Sampling took 1 h 05 for 5 and 10 steps, 1 h 51 for dwell 0.1 and 3 h 20 for dwell 0.3 (best model).
- Slowed process: G = 1.41 and 2 are sampled (1 h 49, 3 h 30; locked G = 2 2 h 39), scored in 4390909; G = 3 and 4
  still sampling (G = 4 at 3 of 8 chunks after 5.3 h).

### RESULT 2026-12-04 10:30: the slowed process helps too; 10 corrector steps at quench 0.7 = 53.54

Inception 4390909. Slowed process (`--noise-scale G`, slow-down G^2), nothing retrained; Inception FID, n = 2000:

| run | quench 0.5 | quench 1 | quench 2 |
|---|---|---|---|
| best model, G = 1 | 82.70 | 69.17 | 77.88 |
| best model, G = 1.41 (2 x slower) | 74.21 | 65.86 | 77.49 |
| best model, G = 2 (4 x slower) | 66.01 | **63.27** | 78.33 |
| locked, G = 1 | 101.99 | 79.63 | 75.78 |
| locked, G = 2 (4 x slower) | 82.33 | **70.28** | 74.57 |

Finer quench for the step corrector (best model): 5 steps at 0.7: 55.65 (1: 57.52); 10 steps at 0.3 / 0.5 / 0.7 / 1:
62.85 / 54.96 / **53.54** / 56.27. New best 53.54.

- Slower is better, monotonically so far: best model 69.17 -> 65.86 -> 63.27; locked 79.63 (75.32 at its best quench)
  -> 70.28. G = 3 and 4 still sampling (Inception 4389557).
- At equal slow-down the continuous version is behind the 10-step corrector (63.27 against 53.54), about level with
  the dwell (61.15-63.13).

### RESULT 2026-12-06: slowed process up to 16 x (58.63); gallery of the relaxation runs

Inception 4389557 (G = 3 took 7 h 44, G = 4 13 h 44, locked G = 4 10 h 22). Slowed process, nothing retrained:

| best model (tree on 256 shared states) | quench 0.5 | quench 1 | quench 2 | best |
|---|---|---|---|---|
| G = 1 | 82.70 | 69.17 | 77.88 | 69.17 |
| G = 1.41 (2 x slower) | 74.21 | 65.86 | 77.49 | 65.86 |
| G = 2 (4 x) | 66.01 | 63.27 | 78.33 | 63.27 |
| G = 3 (9 x) | 61.08 | 63.60 | 80.82 | 61.08 |
| G = 4 (16 x) | 58.63 | 64.25 | 81.86 | **58.63** |

Locked: G = 1 75.32 (quench 1.4), G = 2 70.28, G = 4 70.27 (quench 1; 73.07 at 0.5, 78.08 at 2): no gain beyond 4 x.

- Best model: better with every slow-down, about 2-3 per factor of 2, best quench moving to shorter; not levelled
  off at 16 x. Still behind 10 corrector steps (53.54), which cost 1 h of sampling against 13.7 h.
- Summary, best model at each one's best quench: none 69.17; slowed 4 x 63.27, 16 x 58.63; dwell 0.1 / 0.3 63.70 /
  61.15; SNR steps 2 / 5 / 10 61.66 / 55.65 / 53.54.
- **Gallery looked at** (4401858, `out/galleries/2026-12-06_cifar10-grey_best-model-tree-on-shared-256-states_more-relaxation-in-sampling_no-corrector_vs_SNR-2-and-10-steps_vs_dwell-0.3_vs_slowed-process-4x-and-16x_each-at-its-best-quench`,
  linked in the main folder): with any corrector the rows are other images than the no-corrector row (the extra
  noise changes the trajectory), so columns cannot be compared one to one. The 10-step and the 16 x rows have
  sharper edges, more contrast and more compact, figure-like shapes on plainer backgrounds than the no-corrector
  row; a few could pass for an animal or a vehicle at a glance. I still would not call any of them a recognisable
  object. The gain is real and of degree, not of kind.
- Not run: more than 10 steps, quench values between those tried for G = 3, 4, any of this with the per-position tree.

### Adiabatic sweep along a mix of energies (the user's idea), slower processes, more corrector steps (submitted 2026-12-06 06:45)

**The idea (the user, 2026-12-06):** learn only the energy for clean images and deform it adiabatically into
x^2 / 2: U_lam = (1 - lam) F_0 + lam x^2 / 2, lam from 1 to 0 over the device time S, the device following its own
Langevin dynamics; no noise levels, no transport term. New `sample_mix.py` (this folder; F_0 = the run's last slice;
wraps `sample_tree.py`; test 4401886 on 16 CelebA-32 faces: end-point checks exact). Files
`samples/sde_base_n2000_energy-mix-of-t0-and-harmonic_S<S>_ns2[_q<s>].npy` (the `_ns2` is a wiring artefact).
S = 5 G^2 is the device time of the slowed reverse process with noise scale G, so S = 5 / 20 / 80 / 320 compare with
1 x / 4 x / 16 x / 64 x. How it differs from the slowed process: that one passes through the model's energies of all
noise levels (clusters merge as the noise grows); the mix keeps the clusters of F_0 in place and only scales their
depth, and it uses nothing the model learned at t > 0.

| group | runs (job) | FID job |
|---|---|---|
| energy mix, CIFAR best model (tree on 256 shared states) | S = 5 (4401891), 20 (4401892), 80 (4401893) | 4401898 |
| slowed process beyond 16 x, CIFAR best model | 32 x, G = 5.66 (4401894); 64 x, G = 8 (4401895) | 4401899 |
| SNR corrector, more steps, CIFAR best model | 20 steps (4401896), 40 steps (4401897) | 4401900 |
| energy mix, CelebA-32 locked | S = 5 (4401901), 20 (4401902), 80 (4401903), 320 (4401904) | 4401907 |
| slowed process, CelebA-32 locked (for comparison) | 4 x (4401905), 16 x (4401906) | 4401907 |

Quench 0.5 / 1 / 2 (0.3 / 0.5 / 1 beyond 16 x; 0.3 / 0.5 / 0.7 / 1 for the corrector). To compare with: CIFAR best
model 69.17 (1 x), 58.63 (16 x), 53.54 (10 steps); CelebA-32 locked 20.20 (SNR 19.95; dwell 0.1 20.55).
Expected durations: 16 x took 13.7 h on the CIFAR best model, so 32 x about 1 day and 64 x 2-3 days (limits 44 h, 90 h).
The corrector with 20 / 40 steps was my proposal of 12-04; the user's "run beyond 16 x ... to see how much more we
can improve" is read as covering it.

**Added 2026-12-06 07:05 (does the 10-step corrector also help on the paper's dataset?):** CelebA-32, SNR corrector
10 steps, quench 0.5 / 0.7 / 1 / 1.4: locked 4401926; tree + 4 x late steps (the best CelebA-32 model, 17.72) 4401927; that
model's SDE set re-quenched at 0.7 and 1.4 4401928; Inception 4401929. To compare with: locked 20.20 (2 steps 19.95), tree + 4 x
late steps 17.72.

### RESULTS 2026-12-07 04:00: 40 corrector steps = 49.91 on CIFAR; the energy mix fails on CIFAR; CelebA-32 best 16.58

**More corrector steps, CIFAR best model (Inception 4401900; sampling 1 h 11 and 1 h 14):**

| SNR corrector steps | quench 0.3 | 0.5 | 0.7 | 1 | best |
|---|---|---|---|---|---|
| 5 | - | 58.91 | 55.65 | 57.52 | 55.65 |
| 10 | 62.85 | 54.96 | 53.54 | 56.27 | 53.54 |
| 20 | 55.94 | 50.39 | 50.42 | 54.86 | 50.39 |
| 40 | 52.74 | **49.91** | 51.29 | 56.25 | 49.91 |

The gain is levelling off: -3.1 from 10 to 20 steps, -0.5 from 20 to 40. New best grey CIFAR number 49.91
(noise start, nothing retrained; 69.17 without corrector).

**Energy mix on the CIFAR best model (the user's adiabatic idea; Inception 4401898; sampling 1 h 04 / 4 h 00 / 15 h 44):**

| sweep time S | quench 0.5 | quench 1 | quench 2 |
|---|---|---|---|
| 5 | 265.98 | 283.54 | 301.62 |
| 20 | 253.64 | 271.63 | 293.11 |
| 80 | 249.34 | 269.97 | 292.03 |

It fails on CIFAR: 249 at best, against 58.63 for the slowed process of the same device time (16 x). A longer sweep
helps very little (266 -> 254 -> 249). Images not looked at yet. Caveat as before: F_0 is the last slice of a normal
run; it was never trained to be good far from clean images, which is where this sweep starts.

**10-step corrector on CelebA-32 (Inception 4401929; sampling 54 and 56 min):**

| model | SDE, quench 0.7 / 1 / 1.4 | 10 steps, quench 0.5 / 0.7 / 1 / 1.4 |
|---|---|---|
| locked | - / 20.20 / - (2 steps: 19.95) | 19.49 / **19.08** / 21.05 / 24.06 |
| tree + 4 x late steps | 17.47 / 17.72 / 19.33 | **16.58** / 17.06 / 19.22 / 21.59 |

The longer corrector helps on the paper's dataset too, by about 1: locked 20.20 -> 19.08, best CelebA-32 model
17.72 -> 16.58 (new best CelebA-32 number; 17.47 from the shorter quench alone). The best quench is again shorter
with the longer corrector.

Still running at 04:00 on 12-07: slowed process 32 x and 64 x (CIFAR best model), energy mix S = 320 (CelebA-32).
CelebA-32 energy mix S = 5 / 20 / 80 and slowed 4 x / 16 x are sampled; early Inception job 4406629.

**Galleries (jobs 4406701, 4406702; linked in the main galleries folder), looked at:**
- `2026-12-07_cifar10-grey_best-model-tree-on-shared-256-states_SNR-corrector-0-2-10-20-40-steps_each-at-its-best-quench`:
  with 20 and 40 steps the images have dark, compact figures on plain bright or grey backgrounds, straight edges and
  horizon-like lines; several read as "a vehicle", "a boat on water", "a bird or animal on a ground" at a glance,
  more than in the 10-step row. None is an object one could name with confidence. One of the sixteen in the 40-step
  row is almost blank white. Still a gain of degree.
- `2026-12-07_celeba32_SNR-corrector-10-steps_vs_no-corrector_locked-and-tree-with-4x-late-steps_each-at-its-best-quench`:
  faces with the 10-step corrector are other faces, smoother and more regular (fewer broken eyes and mouths, fewer
  odd shadows) and somewhat more alike; no new defect seen.

**CelebA-32 locked: energy mix and slowed process (Inception 4406629):**

| run | quench 0.5 | quench 1 |
|---|---|---|
| energy mix, S = 5 | 183.27 | 181.40 |
| energy mix, S = 20 | 158.91 | 174.08 |
| energy mix, S = 80 | 157.74 (269.22 before the quench) | 179.58 |
| slowed process 4 x | 20.90 | 21.10 |
| slowed process 16 x | 20.73 | 23.58 |

The energy mix fails on aligned faces as well (158 at best against 20.20), so its failure on CIFAR is not about
CIFAR. The slowed process does not help the locked CelebA-32 model (20.7-20.9 against 20.20; quench 2 not shown,
worse), in line with the dwell of 11-25; the 10-step corrector does (19.08). S = 320 still running.

### Submitted 2026-12-07 04:50 on the user's go: three groups of sampling-only runs

| group | runs (job) | FID job | compare with |
|---|---|---|---|
| 1. 20-step corrector on the other CIFAR models (quench 0.3-1.4) | locked 4406725, tree 4406726, shared 1024 4406727 | 4406728 | best model 50.39 at 20 steps; 2 steps: 69.92 / 64.35 / 64.28 |
| 2. 10- and 20-step corrector on CelebA-64 (quench 0.5 / 0.7 / 1; chunk 25, 160 G) | locked 4406729 (10), 4406731 (20); tree 4406730 (10), 4406732 (20) | 4406733 | dwell 0.3: locked 36.46, tree 35.54; SNR 2 steps 38.16 |
| 3. second sample set (`--set ext`) for the headline numbers | CIFAR best model, 40 steps 4406734; CelebA-32 tree + 4 x late steps, 10 steps 4406735 | 4406736, 4406737 | 49.91 and 16.58 on the first set |

Questions: do the architecture gains survive a strong corrector; does the step corrector beat the dwell on CelebA-64;
how much of the headline numbers is sampling noise and quench selection.

### RESULTS 2026-12-09: groups 1-3, the slowed process has an optimum near 16 x, energy mix complete

**Group 1: 20-step corrector on the other CIFAR models (Inception 4406728).** Best quench in brackets:

| model | 2 steps | 20 steps |
|---|---|---|
| locked | 69.92 (1.4) | 64.42 (1) |
| tree (per position) | 64.35 (1.4) | 56.86 (1) |
| shared, 1024 states | 64.28 (0.7) | 54.38 (0.5) |
| tree on 256 shared states | 61.66 (1) | 50.39 (0.5) |

The order of the models is kept under a strong corrector and the distances grow: the better the model, the more it
gains (locked -5.5, tree -7.5, shared 1024 -9.9, best -11.3). Architecture and sampling gains add.

**Group 2: corrector on CelebA-64 (Inception 4406733; sampling 7-8 h each).**

| model | no corrector | SNR 2 steps | dwell 0.3 | 10 steps, quench 0.5 / 0.7 / 1 | 20 steps, quench 0.5 / 0.7 / 1 |
|---|---|---|---|---|---|
| locked | 43.15 | 38.16 | 36.46 | 43.48 / 37.68 / **34.32** | 43.61 / 38.21 / 35.63 |
| tree | 42.39 | - | 35.54 | 43.37 / 37.72 / 34.56 | 42.67 / 37.23 / **34.43** |

New best CelebA-64 numbers (34.3-34.4, about 2 better than the dwell). FID still falls towards the longest quench
tried, so the best quench was not reached: re-quenched at 1.4 and 2 (jobs :4415142:4415143:4415144:4415145, Inception 4415146).
10 and 20 steps are level; locked and tree are level.

**Group 3: second sample set for the headline numbers (Inception 4406736, 4406737).**

| number | first set | second set |
|---|---|---|
| CIFAR best model, 40 steps, quench 0.5 / 0.7 | 49.91 / 51.29 | 51.30 / 52.34 |
| CelebA-32 tree + 4 x late steps, 10 steps, quench 0.5 / 0.7 | 16.58 / 17.06 | 16.34 / 16.78 |

The sets differ by 1.4 on CIFAR and 0.2 on CelebA-32. Quote CIFAR as about 50-51, not 49.9.

**Slowed process beyond 16 x, CIFAR best model (Inception 4401899; sampling 27.6 h and 55.5 h).**

| slow-down | 1 x | 2 x | 4 x | 9 x | 16 x | 32 x | 64 x |
|---|---|---|---|---|---|---|---|
| best FID | 69.17 | 65.86 | 63.27 | 61.08 | **58.63** | 63.61 | 70.87 |

(32 x and 64 x at quench 0.3 / 0.5 / 1: 66.78 / 63.61 / 70.56 and 72.59 / 70.87 / 76.11.) Slower is NOT better
without limit: the optimum is near 16 x, and at 64 x the samples are worse than with today's process. So the fully
adiabatic limit, equilibrium in the model's own energy, is worse than a moderately slow sweep: the model's
equilibrium is not good enough, and the transport part of the fast process was helping.

**Energy mix, CelebA-32 locked, complete (Inception 4401907):** S = 5 / 20 / 80 / 320: 181.4 / 158.9 / 157.7 / 148.2
at the best quench (locked model 20.20). It keeps improving very slowly and stays far off.

**Where the sampling question stands (2026-12-09).** Best numbers, each at its best quench, nothing retrained:

| dataset, model | no corrector | best sampling | how |
|---|---|---|---|
| grey CIFAR, tree on 256 shared states | 69.17 | about 50-51 (49.91 and 51.30 on two sample sets) | SNR corrector, 40 steps, quench 0.5 |
| CelebA-32, tree + 4 x late steps | 17.47 | 16.58 / 16.34 (two sample sets) | SNR corrector, 10 steps, quench 0.5 |
| CelebA-32, locked | 20.20 | 19.08 | SNR corrector, 10 steps, quench 0.7 |
| CelebA-64, locked | 43.15 | 34.32 (longer quench pending, 4415146) | SNR corrector, 10 steps, quench 1 |
| CelebA-64, tree | 42.39 | 34.43 (same) | SNR corrector, 20 steps, quench 1 |

- The step corrector (10-20 steps, quench chosen per model) is the best method on all three datasets and costs
  about as much as plain sampling; its gain levels off between 20 and 40 steps.
- A moderately slowed process helps (optimum near 16 x on CIFAR), full equilibrium does not (64 x is worse than 1 x).
- The fixed dwell and the slowed process are behind the step corrector at any setting tried.
- The energy mix (only the t = 0 energy, swept from x^2 / 2) fails on CIFAR and on CelebA-32.
- Architecture gains and sampling gains add; about 50 on CIFAR is what sampling alone gets from the present best model.

### "M x N coupling": patch templates per global state (2026-12-09; branch `MxN_couplings`)

**The idea (Vedansh, a student taking over; relayed by the user 2026-12-09).** Instead of patch templates per position
or one set for all, every global template gets its own N patch templates ("trucks need other parts than animals"):
the set of patch templates is coupled to its global template. If K (= M) global templates represent the data set,
N templates per global template capture the variation within each.

**In this code.** It is the tree with a larger patch unit and a fixed gate: every patch unit has S = K N states in K
blocks of N, and J_p[g, s] = 0 for the states of block g, -40 T for all others. Then
F = -T log sum_g exp(a_g / T) prod_p sum_{s in block g} exp(a_ps / T): a mixture over the global states of patch models
with their own dictionaries (test_tree.py check H: equal to that formula to 1e-11; force = autodiff). Our tree is
the other extreme: one dictionary common to all global states, and J (learned from zero) only changes how likely
each template is. With J trained from the block start the gate can soften and templates can be shared.
The block version needs no new kind of coupling (the same two-body J, held at large values).

**Code (branch `MxN_couplings`, created from `shared_patch_dictionary`):** `train_tree.py --tree --tree-block N`
(`--tree-block-penalty`, default 40 T; `--tree-block-learn` trains J from the block start; with `--patch-shared` one
dictionary per block for all positions), `tree_model.block_J`, `tree_model.block_patch_clusters` (the start templates
of block g are k-means centres of the patches of the images in image cluster g, which is global state g at the
start). Not built: a dedicated implementation whose cost grows with K N instead of K^2 N (worth it only if this works).

**Runs: ten-digit MNIST, K = 16, patches 16x16 every 4 px from slice 10 and 8x8 every 2 px from slice 55, seed 1**
(`jobs/submit_mxn_2026-12-09.sh`; submitted 04:00). Every run: SDE and SNR corrector with 2 / 10 / 20 steps, each
quenched for 0.5 / 0.7 / 1 / 1.4 (the user: combine it with the corrector steps and the quench), Inception FID.

| run | patch states | J | train | sampling | FID |
|---|---|---|---|---|---|
| M x N = 16 x 8, blocks per position | 128 | block, fixed | 4415173 | 4415174-77 | 4415178 |
| M x N = 16 x 8, blocks shared over positions | 128 | block, fixed | 4415179 | 4415180-83 | 4415184 |
| M x N = 16 x 8, blocks per position | 128 | block start, trained | 4415185 | 4415186-89 | 4415190 |
| M x N = 16 x 16, blocks shared over positions | 256 | block, fixed | 4415191 | 4415192-95 | 4415196 |
| control: our tree | 128 | from zero, trained | 4415197 | 4415198-201 | 4415202 |
| control: our tree | 64 | from zero, trained | 4415203 | 4415204-07 | 4415208 |
| baselines, same evaluation: locked K16; K784 + locked patches | 64 | none | (exist) | 4415209-16 | 4415217 |

To beat (Inception FID, n = 2000, quench 1): locked K16 14.39, with 2-step corrector 12.00; K784 + locked patches
10.01, with corrector **9.19** (the best ten-digit MNIST number). The baselines are re-evaluated with the longer
correctors and the quench scan so that the comparison is like for like.
Not smoke-tested on the GPU: two short test trainings were cancelled unstarted because the queue's estimate was
12-15; the first real run that reaches slice 10 is the test. The tree has never been run on MNIST before.

### RESULTS 2026-12-10 03:15: MNIST baselines and the tree control (6.72: new best MNIST); M x N runs nearly trained

The GPU nodes came back on 12-09 about 10:10; all six trainings started then. State at 03:15 on 12-10: the 64-state
tree control is trained (13 h 53) and scored; the three 16 x 8 runs and the 128-state control are at slice 98 of 99
(22 min per slice); the 16 x 16 run at slice 85. The new option runs without error (first GPU test of the code).

**Baselines under the full evaluation (Inception 4415217), ten-digit MNIST, Inception FID, n = 2000:**

| model | no corrector, quench 0.5 / 0.7 / 1 / 1.4 | 2 steps | 10 steps | 20 steps |
|---|---|---|---|---|
| locked K16 | 15.29 / 14.81 / 14.39 / 14.03 | 12.36 / 12.15 / 12.00 / **11.95** | 12.05 / 12.06 / 12.14 / 12.29 | 17.03 / 17.09 / 17.19 / 17.34 |
| K784 + locked patches | 10.62 / 10.27 / 10.01 / 9.81 | 9.48 / 9.29 / 9.19 / **9.16** | 10.90 / 10.89 / 10.93 / 11.00 | 13.22 / 13.26 / 13.36 / 13.47 |

On MNIST a longer corrector does NOT help (unlike CIFAR and CelebA): 2 steps are the best, 20 steps are clearly worse.
The quench matters little (best at 1.4, a few tenths).

**Control: our tree on MNIST (K16, per-position 64 states, J trained from zero; train 4415203, Inception 4415208):**

| | quench 0.5 / 0.7 / 1 / 1.4 |
|---|---|
| no corrector | 7.69 / 7.46 / 7.27 / **7.19** |
| 2 steps | 6.91 / 6.79 / **6.72** / 6.74 |
| 10 steps | 7.89 / 7.92 / 8.02 / 8.15 |
| 20 steps | 9.03 / 9.06 / 9.17 / 9.33 |

**The tree alone halves the locked model's FID (14.03 -> 7.19; 11.95 -> 6.72) and beats the best MNIST model so far
(K784 + patches, 9.16) with 16 global states.** The tree had never been run on MNIST. Gallery looked at (4419831,
`out/galleries/2026-12-10_mnist-ten-digits_tree-K16-64-states_vs_locked-K16_vs_K784-with-patches_SDE-and-2-step-corrector_each-at-its-best-quench`,
linked in the main folder): in the SDE rows (same start per column) the tree's digits are whole and clean where the
locked model's are broken or have stray strokes; a few remain ambiguous in every row.

**Training-image loss at the end of a slice (lower is better; not a reliable guide to samples):**

| slice (t) | locked | tree 64 | tree 128 | 16 x 8 per position, fixed | 16 x 8 shared, fixed | 16 x 8 per position, trained | 16 x 16 shared, fixed |
|---|---|---|---|---|---|---|---|
| 40 (2.98) | -19127 | -19168 | -19185 | -19161 | -19021 | -19161 | -19078 |
| 60 (1.97) | -19072 | -19102 | -19143 | -19041 | -18786 | -19042 | -18935 |
| 80 (0.96) | -20932 | -20944 | -21066 | -20772 | -20241 | -20777 | -20499 |
| 97 (0.10) | -72295 | -72169 | -72906 | -69297 | -65329 | -69143 | - |

The block models fit the training images worse than the trees with a common dictionary at every noise level, the
shared-block ones by far; the trained gate stays at the fixed one's loss. Samples pending.

**CelebA-64, longer quench for the corrector sets (Inception 4415146):** 10 steps, quench 1 / 1.4 / 2: locked 34.32 /
35.66 / 41.58, tree 34.56 / 36.14 / 42.17; 20 steps: locked 35.63 / 38.18 / 44.99, tree 34.43 / 36.69 / 43.60.
Quench 1 was the best: the CelebA-64 numbers of 12-09 stand (locked 34.32, tree 34.43).

### "M x N coupling" on CelebA-32 (submitted 2026-12-10 03:55; the user: submit now, MNIST and CelebA behave differently)

Same recipe as on MNIST (`PROB=celeba32g RUNS="..." bash jobs/submit_mxn_2026-12-09.sh`), K = 16, seed 1; every run with
SDE and 2 / 10 / 20 corrector steps, each quenched for 0.5 / 0.7 / 1 / 1.4.

| run | patch states | J | train | sampling | FID |
|---|---|---|---|---|---|
| M x N = 16 x 8, blocks per position | 128 | block, fixed | 4420016 | 4420017-20 | 4420021 |
| M x N = 16 x 8, blocks shared over positions | 128 | block, fixed | 4420022 | 4420023-26 | 4420027 |
| control: our tree | 128 | from zero, trained | 4420028 | 4420029-32 | 4420033 |
| baselines, same evaluation: locked K16; existing tree with 64 states | 64 | none / trained | (exist) | 4420034:4420035:4420036:4420037:4420038:4420039:4420040:4420041 | 4420042 |

Left out until the MNIST runs say more: the trained-gate variant and 16 x 16. To compare with: locked 20.20 (10-step
corrector 19.08), tree with 64 states 18.28, tree + 4 x late steps 17.47 (16.58 with 10 steps). The 16 x 8 trainings
took 17 h 20 on MNIST; the 64-state tree took 13 h 40 on CelebA-32.

### Variant 3 + 4: templates per global state, and no pixel couplings of the global unit (submitted 2026-12-10 04:05; the user asked)

`--tree --tree-block 8 --tree-top-only` (the guard that forbade the combination is removed): the global unit has
W = Q = 0 (never trained) and b = T log P(g); its states differ only by their blocks of patch templates, with the
fixed block J. The model is then a plain mixture over K global states of patch models with their own dictionaries,
F = -T log sum_g exp(b_g / T) prod_p sum_{s in block g} exp(a_ps / T): strictly layered (global -> patches -> pixels).
The block start already makes the global states different, so the co-occurrence start of the earlier variant 3 is not
needed. 16 x 8, blocks per position, seed 1, full evaluation as the other runs:

| data set | train | sampling | FID |
|---|---|---|---|
| ten-digit MNIST | 4420068 | 4420069-72 | 4420073 |
| CelebA-32 | 4420074 | 4420075-78 | 4420079 |

Not tested before submission (the combination of two tested options); the first run to pass slice 10 is the test.
For reference, variant 3 with a common dictionary gave 19.01 on CelebA-32 (tree 18.28).

**Figure of the five architecture variants (2026-12-10):** `figures/architecture_variants_2026-12-10.png` (and `.svg`),
drawn by `make_architecture_figure.py` (`sbatch jobs/run_cpu.sh make_architecture_figure.py`): 1 locked model, 2 tree,
3 tree without pixel couplings of the global unit, 4 templates per global state, 5 = 4 without pixel couplings of the
global unit. `*.png` is ignored by git; the `.svg` and the script are not.

**First M x N score, ten-digit MNIST (2026-12-10 04:30; Inception 4415184, still scoring): 16 x 8 with blocks SHARED over
positions, fixed gate.** Quench 0.5 / 0.7 / 1 / 1.4: no corrector 54.62 / 52.53 / 50.10 / 47.74; 2 steps 48.77 / 46.81 /
44.98 / 43.16; 10 steps 46.12 / 44.91 / 43.78 / **42.92**; 20 steps 49.91 / 49.04 / 48.22 / 47.67. Far worse than the
locked model (11.95) and the tree (6.72). Expected direction for this layout: eight templates per global state for
every position of an aligned data set is very little (a shared 64-state dictionary cost CelebA-32 16 FID), and its
training loss was the worst of all runs. The per-position layout is the fair test on MNIST; its score is pending
(4415178). The CelebA-32 runs (4420016 / 22 / 28) and both variant-5 runs (4420068 / 74) started at 04:14-04:26 and
passed or are at the patch switch-on without error.

**M x N with blocks PER POSITION, ten-digit MNIST (2026-12-10 04:50; Inception 4415178, the 20-step rows still scoring):**
quench 0.5 / 0.7 / 1 / 1.4: no corrector 9.43 / 8.88 / 8.45 / **8.22**; 2 steps 8.88 / 8.51 / 8.29 / **8.27**; 10 steps 10.43 /
10.23 / 10.17 / 10.19.

| ten-digit MNIST, K = 16, best quench | SDE | 2-step corrector |
|---|---|---|
| locked (no coupling between hidden units) | 14.03 | 11.95 |
| K784 + locked patches | 9.81 | 9.16 |
| M x N 16 x 8, blocks shared over positions | 47.74 | 43.16 |
| **M x N 16 x 8, blocks per position** | **8.22** | **8.27** |
| **tree, 64 states, J learned** | **7.19** | **6.72** |

With per-position blocks the idea works: it beats the locked model by 4-6 and the K784 model by about 1, with 16
global states. It is 1.0-1.5 behind the tree with a common 64-state dictionary. Pending: the trained gate (4415190),
the tree with 128 states (4415202), 16 x 16 (training), variant 5 (training), and everything on CelebA-32.

### RESULTS 2026-12-10 09:00: ten-digit MNIST, all 16 x 8 runs and the 128-state tree; CelebA-32 baselines re-evaluated

**Ten-digit MNIST, K = 16 (Inception 4415178, 4415190, 4415202, 4415208, 4415184), each at its best quench:**

| model | patch states | SDE | 2 steps | 10 steps | 20 steps |
|---|---|---|---|---|---|
| locked | 64 | 14.03 | 11.95 | 12.05 | 17.03 |
| tree, common dictionary | 64 | 7.19 | 6.72 | 7.89 | 9.03 |
| **tree, common dictionary** | 128 | **6.35** | 6.55 | 7.43 | 7.84 |
| templates per global state, blocks per position, fixed gate | 16 x 8 | 8.22 | 8.27 | 10.17 | 11.37 |
| the same, gate trained from the block start | 16 x 8 | 8.08 | 8.21 | 9.95 | 11.37 |
| templates per global state, blocks shared over positions | 16 x 8 | 47.74 | 43.16 | 42.92 | 47.67 |

- **At equal size (128 patch states) the tree with a common dictionary is ahead by 1.9 (SDE) and 1.7 (corrector).**
  6.35 is the new best ten-digit MNIST number.
- **Letting the gate learn changes nothing** (8.08 / 8.21 against 8.22 / 8.27): the hard gate is not what holds the
  block model back; templates that start as the property of one global state stay that way.
- More states help the tree (64 -> 128: 7.19 -> 6.35 SDE).
- Gallery looked at (4420768, `out/galleries/2026-12-10_mnist-ten-digits_K16_templates-per-global-state-16x8_vs_tree-with-common-dictionary_SDE_quench1.4`,
  linked in the main folder; same start per column): the per-position block rows draw the same digits as the tree
  rows, with a few more broken or dotted strokes; fixed and trained gate are nearly identical image by image. The
  shared-block row has fragmented and smeared digits, which looks like too few templates, not like a fault in the code.

**CelebA-32 baselines under the full evaluation (Inception 4420042), quench 0.5 / 0.7 / 1 / 1.4:**

| model | SDE | 2 steps | 10 steps | 20 steps |
|---|---|---|---|---|
| locked | 23.93 / 20.74 / 20.20 / 21.67 | 20.95 / 19.19 / 19.95 / 22.22 | 19.49 / 19.08 / 21.05 / 24.06 | **18.76** / 18.85 / 21.35 / 24.75 |
| tree, 64 states | 21.93 / 18.78 / 18.28 / 19.76 | 19.26 / 17.58 / 18.27 / 20.38 | 17.95 / **17.54** / 19.34 / 22.05 | 18.37 / 18.19 / 20.14 / 22.83 |

Numbers to beat on CelebA-32 for the runs in training: tree 64 states 18.28 (SDE), 17.54 (10 steps); locked 20.20, 18.76.

Still running at 09:00: MNIST 16 x 16 shared (slice 96), variant 5 on MNIST and CelebA-32 (slice 60), CelebA-32 16 x 8
per position / shared and the 128-state tree (slice 61).
