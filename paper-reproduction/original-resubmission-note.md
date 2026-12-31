---
name: paper-resubmission-old-paper
description: "2026-11-16 resubmitting the old (non-latent) local-learning paper; methods details, draft-vs-code mismatches, Fig. 1c real trajectory job"
metadata:
  node_type: memory
  type: project
  originSessionId: 3a6485cc-6ea9-490d-82d4-6c3e9d82bb76
  modified: 2026-11-17T14:02:13.646Z
---

On 2026-11-16 the user is resubmitting the old paper, "Local Learning Rules for Out-of-Equilibrium Physical Generative Models" (arXiv 2506.19136; v4 is in `current-paper-prl-rejected/`). It has no latent degrees of freedom.

- **Methods details** were extracted from the code and the run-folder names.
  - The draft says N_t = 15 for the mixture; the runs used 5 (force matching) and 10 (CD1).
  - The draft gives the γ floor as 0.001; the code uses 0.01.
  - The draft's ES durations do not match the code, and neither do the MNIST initial values.
- **Fig. 4(b)** shows SDE samples 0–19 of the 2026-07-21 run in the `out/2026_07_08` paper checkpoint folder. The first "0" is trajectory 0.
- **Fig. 1(c)** should show a real denoising trajectory.
  - Replay script, job file and README are in `physical-diffusion-models/paper_figures/fig1_denoising_trajectory/`.
  - The first replay was Slurm job 4263210.

- **2026-11-17: I checked the revised main.pdf against the code.** The Methods now match the code. Remaining issues:
  - the χ term in Eq. 5 does not exist in the code;
  - the marginal colours are swapped in the text;
  - the Fig. 2/3(b) colourbars show Ê/kBT;
  - the Fig. 3 static-chain duration is 1000, not 0.1;
  - for CD1, the "best iterate" is chosen with the kBT = 1 loss;
  - the 0.01 pixel noise and the class balancing are not mentioned.

**Why:** the paper figures must come from the real paper model.

**How to apply:** for any paper figure, use the `2026_07_08` checkpoint and the paper sampler (no step_ts). Record results in that folder's README; see [[keep-writeup-updated]].
