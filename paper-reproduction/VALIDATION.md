# Preservation validation — 2026-12-31

All checks below were performed while preparing this package. They are
preservation/entry-point checks, not a claim of newly reproduced paper results.

| Check | Result |
| --- | --- |
| Original remote `paper_code` | `git ls-remote --heads origin paper_code` returned `5e1abad0614b40a4572b47a4551b18ebbc225e3c` before package creation. |
| Original artifact checksums | All 107 selected source files match `artifact-manifest.json`. |
| Lossless archive | 10 chunks; 489,331,980 bytes compressed (466.66 MiB); 547,638,534 bytes in 107 original files. Each chunk is at most 48 MiB. |
| Full archive restoration | Restored all 107 artifacts into a separate ignored directory, then independently checked every restored file against its original SHA-256. Passed. |
| Original checkpoint | SHA-256 `37cfe46ef805a39129c265a0c17aaf6cf2b4e3b2ec7d8f55725e1cd66c227249`; `(100,545566)` float64. |
| Saved sample plotting | `render_saved_samples.py --root paper-reproduction/restored` ran in the original Apptainer container and generated the first-20 sample plot. |
| Runtime | Exact freeze/metadata captured from existing SIF. CPU imports of scientific dependencies and all six paper helper modules passed; see `environment/validation.txt`. |
| Mixture executor | Both `python -S paper-reproduction/run_mixture.py force-matching --check` and the `cd1` equivalent compiled 15 original notebook code cells through cell 27, with no scientific imports or experiment execution. |
| Replay recovery | Original numerical constants, RNG, network/solver block and plotting block checked unchanged against `76a98fd`; Python syntax and CLI help passed. |
| Shell / Python syntax | Recovered Slurm wrapper passed `bash -n`; new scripts, replay and adjusted preprocessor passed Python compilation. |
| Git eligibility | Guide, original note, reference PNGs, environment records, all 10 archive chunks and recovered replay source are not excluded by ignore rules. Restored data, temporary archive workspaces and generated plots are excluded. |
| Existing tracked-code diff | Only the preprocessor's default labels changed from four digits to `[0,1]` (plus final newline); numerical training and sampling implementations were left unchanged. `git diff --check` passed. |

Archive utility behavior was also checked with independent temporary fixtures:
multichunk roundtrip; repeated restore; symlink/hardlink sources stored as
regular contents; refusal to replace unequal destination files; corrupt chunk
detection; rejection of absolute/traversal/escaping-symlink paths; interrupted
copy leaves no partial destination; concurrent destination creation is
preserved by exclusive atomic publication.

## Not validated or not yet preserved elsewhere

- Full fresh MNIST training or full Gaussian-mixture experiments.
- Fresh GPU/CPU denoising replay. The `8.1583e-4` agreement in the guide is from
  the preserved historical job `4263277`, not a new audit run.
- Rebuilding the runtime from the captured freeze or recipe.
- Exact panel numbering/assembly against the revised November manuscript,
  whose source/PDF has not been located.
- Original numerical caches for the two mixture notebooks; these were absent
  from both searched output roots. Embedded reference PNGs remain preserved.
- Transfer of the 7.45 GB SIF to independent storage.
- Commit/push of this newly prepared package or validation from a fresh remote
  clone. This file records local checks, not remote backup success.
