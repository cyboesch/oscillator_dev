#!/usr/bin/env python3
"""Writes train_tree.py = the locked trainer (../latent_physical_SGM/train_latent.py) plus the option --tree
(2026-11-25). The locked file is read, not changed; every edit below must match exactly once, otherwise this script
stops (so a changed train_latent.py cannot be patched silently wrongly).

--tree: the global Potts unit and the Potts patch units are coupled by tables J (tree_model.py); all parameters are
trained together from the start. What the edits do:
 1. imports: latent_model from the locked folder, tree_model from this one; the code hashes in config.json;
 2. --out-root defaults to this folder's out/ (nothing is written to the locked out/ by default);
 3. options --tree and --tree-lr-scale, the guard (the locked recipe's kind of model, exact statistics) and the
    config keys tree, tree_lr_scale, tree_model_sha256;
 4. the training loss and the validation loss: tree_model.make_tree_loss / make_tree_loss_per_sample (validation in
    chunks of 512; 128 above 32x32);
 5. the tables J, J2, J3 ride on the trainer's mechanism for the label parameters of --cond (created as zeros when
    their patch set switches on, saved in every slice file, taken up on a resume, stacked into hidden_history.npz);
 6. their learning rate: the patch units' bias rate (per patch) x --tree-lr-scale;
 8. --patch-shared (branch shared_patch_dictionary, 2026-11-30): one patch dictionary for all positions of a set:
    the losses see Wp, Qp averaged over the positions (tree_model.tied_params), and the start comes from one k-means
    over patches of all positions (tree_model.shared_patch_clusters replaces lm.patch_clusters). Equal starts and
    equal learning rates keep the stored per-position arrays equal, so the locked sampler reads them unchanged.
 7. --tree-top-only (Krotov's variant): W = Q = 0 for the global unit and never trained; J of the first patch set
    starts from the co-occurrence of image clusters and patch clusters (tree_model.cooccurrence_J).
 9. --tree-block N (branch MxN_couplings, 2026-12-09): N patch templates per global state = a tree whose patch
    units have K N states and whose J is the block pattern (fixed, or trained with --tree-block-learn); block-wise
    start templates (tree_model.block_patch_clusters).
--init-from / --init-slices work with --tree (the linked slices carry J; used to re-train late slices with more steps).
Without --tree the trainer runs the locked code path (checked by a short run against train_latent.py).

Usage: python3 make_train_tree.py   (run once; rerun after any change of the locked train_latent.py)
"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "latent_physical_SGM", "train_latent.py")

EDITS = [
    # 1. imports
    ('''HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import latent_model as lm  # noqa: E402  (enables float64)
''',
     '''HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.join(os.path.dirname(HERE), "latent_physical_SGM")     # the locked code: imported, not changed
sys.path.insert(0, MAIN)
sys.path.insert(0, HERE)
import latent_model as lm  # noqa: E402  (enables float64)
import tree_model as tm  # noqa: E402  (--tree)
'''),
    ('''    code_sha = {f: lm.sha256_file(os.path.join(HERE, f)) for f in ("latent_model.py", "train_latent.py")}''',
     '''    code_sha = {"latent_model.py": lm.sha256_file(os.path.join(MAIN, "latent_model.py")),
                "train_latent.py": lm.sha256_file(os.path.abspath(__file__))}     # this file (train_tree.py)'''),
    # 2. output root
    ('''    ap.add_argument("--out-root", default=lm.OUT_ROOT)''',
     '''    ap.add_argument("--out-root", default=os.path.join(HERE, "out"))
    ap.add_argument("--tree", action="store_true",
                    help="couple the global Potts unit and the Potts patch units by tables J (tree_model.py), all "
                         "hidden units still summed exactly; needs the locked recipe's model (--hidden potts --quad "
                         "--local --patch ...) and exact statistics")
    ap.add_argument("--tree-lr-scale", type=float, default=1.0,
                    help="--tree: factor on J's learning rate (the patch units' bias rate)")
    ap.add_argument("--tree-top-only", action="store_true",
                    help="--tree, Krotov's variant: the global unit has no pixel couplings (W = Q = 0, never trained); "
                         "it sees the image only through the patch states. J of the first patch set starts from the "
                         "co-occurrence of image clusters and patch clusters (tree_model.cooccurrence_J), so that the "
                         "global states differ")
    ap.add_argument("--tree-j-init-scale", type=float, default=1.0,
                    help="--tree-top-only: factor on that start of J")
    ap.add_argument("--patch-shared", action="store_true",
                    help="one patch dictionary shared by all positions (every patch set): the couplings Wp, Qp of a set "
                         "are tied over its positions (tree_model.tied_params; the start templates come from one "
                         "k-means on patches of all positions, tree_model.shared_patch_clusters). Biases stay per "
                         "position unless --patch-shared-bias; a tree's J stays per position. Exact statistics only")
    ap.add_argument("--patch-shared-bias", action="store_true", help="--patch-shared: tie the patch biases as well")
    ap.add_argument("--tree-block", type=int, default=0,
                    help="--tree, N > 0: N patch templates per global state ('M x N coupling', 2026-12-09). Every patch "
                         "set must have K N states; J starts as the block pattern (0 for the states of the global "
                         "state's own block, -PENALTY T elsewhere) and is not trained unless --tree-block-learn; the "
                         "start templates of block g come from the images of image cluster g "
                         "(tree_model.block_patch_clusters; with --patch-shared one dictionary per block for all "
                         "positions)")
    ap.add_argument("--tree-block-penalty", type=float, default=40.0,
                    help="--tree-block: the off-block value of J in units of T (40: off-block states are switched off)")
    ap.add_argument("--tree-block-learn", action="store_true",
                    help="--tree-block: J is trained from the block start (templates may then be shared between "
                         "global states); default: J stays fixed")'''),
    # 3. guard and config
    ('''    if args.cond:                                # --cond only: other configs as before
        config["cond"] = int(args.cond)''',
     '''    if args.patch_shared:                        # --patch-shared only: other configs as before
        if (not args.patch or args.patch_kind != "potts" or args.hidden_samples or args.hidden_rule != "exact"
                or args.hidden_norm != "element" or args.hidden_fixed or args.split_dead or args.cond):
            raise ValueError("--patch-shared needs Potts --patch units, exact statistics, --hidden-norm element and none "
                             "of --hidden-fixed / --split-dead / --cond")
        lm.patch_clusters = tm.shared_patch_clusters     # one k-means over all positions, repeated per position
        config["patch_shared"] = True
        config["patch_shared_bias"] = bool(args.patch_shared_bias)
    if args.tree:                                # --tree only: other configs as before
        if (args.hidden != "potts" or not args.quad or args.K < 2 or not args.local or not args.patch
                or args.hidden_samples or args.hidden_rule != "exact" or args.hidden_norm != "element"
                or args.hidden_floor > 0 or args.harmonic or args.hidden_fixed or args.step_impl != "default"
                or args.patch_kind != "potts" or args.split_dead or args.cond):
            raise ValueError("--tree needs --hidden potts --quad --local, K >= 2, Potts --patch units, exact statistics, "
                             "--hidden-norm element, --step-impl default and none of --hidden-floor / --harmonic / "
                             "--hidden-fixed / --split-dead / --cond")
        config["tree"] = True
        config["tree_lr_scale"] = float(args.tree_lr_scale)
        if args.tree_top_only:
            config["tree_top_only"] = True
            config["tree_j_init_scale"] = float(args.tree_j_init_scale)
        config["tree_model_sha256"] = lm.sha256_file(os.path.abspath(tm.__file__))
        if args.tree_block:                      # N patch templates per global state
            if args.tree_block < 1 or not (args.tree_block_penalty > 0):
                raise ValueError("--tree-block N >= 1 and a penalty > 0")
            # with --tree-top-only (2026-12-10): the global unit has no pixel couplings and its states differ only by
            # their blocks of patch templates; J is the block pattern (the co-occurrence start is not used), b = T log P(g)
            tm.BLOCK = {"K": int(args.K), "N": int(args.tree_block), "shared": bool(args.patch_shared),
                        "km_seed": 100 * (args.seed - lm.KEY_SEED)}
            lm.patch_clusters = tm.block_patch_clusters      # block-wise start templates (also for --patch-shared)
            config["tree_block"] = int(args.tree_block)
            config["tree_block_penalty"] = float(args.tree_block_penalty)
            config["tree_block_learn"] = bool(args.tree_block_learn)
    if args.tree_block and not args.tree:
        raise ValueError("--tree-block needs --tree")
    if args.cond:                                # --cond only: other configs as before
        config["cond"] = int(args.cond)'''),
    # 4. losses
    ('''    loss_ps_k0 = jax.jit(lm.make_loss_per_sample(vis_dense, lm.TEMP, 0))
''',
     '''    loss_ps_k0 = jax.jit(lm.make_loss_per_sample(vis_dense, lm.TEMP, 0))
    if args.tree:                                # the tree in place of the global unit's and the patch units' terms
        loss_fn = tm.make_tree_loss(vis, lm.TEMP, args.local, compute_dtype=cdt)
        _tree_ps = jax.jit(tm.make_tree_loss_per_sample(vis_dense, lm.TEMP, args.local))

        _vc = 512 if n_vis <= 1024 else 128      # 64x64: smaller chunks (GPU memory)

        def loss_ps(p, X):                       # validation in chunks: the tree's (P, B, K, S) arrays in float64
            return jnp.concatenate([_tree_ps(p, X[i:i + _vc]) for i in range(0, X.shape[0], _vc)])
    if args.patch_shared:                        # one dictionary for all positions: the losses see the tied couplings
        loss_fn = tm.tie_patches(loss_fn, args.patch_shared_bias)
        loss_ps = tm.tie_patches(loss_ps, args.patch_shared_bias)
'''),
    # 5. J as extra per-set tables
    ('''    ckeys = tuple(g for g in lm.COND_KEYS if g in cond_shapes)
''',
     '''    ckeys = tuple(g for g in lm.COND_KEYS if g in cond_shapes)
    if args.tree:                                # the tables J: created (zeros) when their patch set switches on, saved,
        cond_shapes["J"] = (geom.P, K, patch[2])  # resumed and stacked into hidden_history.npz like the label parameters
        for x in xsets:
            cond_shapes[tm.J_KEYS[x["n"] - 1]] = (x["geom"].P, K, x["spec"][2])
        ckeys = ckeys + tuple(kj for kj in tm.J_KEYS if kj in cond_shapes)
    tree_J0 = None
    if args.tree and args.tree_top_only:         # Krotov's variant: no pixel couplings of the global unit; J's start
        tree_J0, tree_b0, tree_mi, tree_sizes = tm.cooccurrence_J(
            np.asarray(data), geom, clus["C"], K, lm.TEMP, km_seed, scale=args.tree_j_init_scale,
            kmeans_fn=lm.kmeans_jax if args.ref_kmeans == "gpu" else None)
        if done == 0:
            params = dict(params, W=jnp.zeros_like(params["W"]), Q=jnp.zeros_like(params["Q"]), b=jnp.asarray(tree_b0))
        log(logf, f"--tree-top-only: W = Q = 0 for the global unit (not trained); J of the first patch set starts from "
                  f"the co-occurrence of {K} image clusters (k-means seed {km_seed}, sizes {int(tree_sizes.min())}-"
                  f"{int(tree_sizes.max())}) and the patch clusters: mutual information {tree_mi:.3f} nats per patch, "
                  f"rms J / T {float(np.sqrt(np.mean(tree_J0 ** 2))) / lm.TEMP:.3f} (scale {args.tree_j_init_scale:g})")
'''),
    ('''            elif g not in params:
                params[g] = jnp.zeros(cond_shapes[g])''',
     '''            elif g not in params:
                if g in tm.J_KEYS and args.tree_block:       # --tree-block: the block pattern
                    params[g] = jnp.asarray(tm.block_J(cond_shapes[g][0], K, args.tree_block,
                                                       args.tree_block_penalty * lm.TEMP))
                else:
                    params[g] = jnp.asarray(tree_J0) if (g == "J" and tree_J0 is not None) else jnp.zeros(cond_shapes[g])'''),
    ('''            if g in lm.COND_PATCH_KEYS and lm.PATCH_SETS[lm.COND_PATCH_KEYS.index(g)][0] not in params:
                continue
            if prev is not None and g in prev.files:''',
     '''            if g in lm.COND_PATCH_KEYS and lm.PATCH_SETS[lm.COND_PATCH_KEYS.index(g)][0] not in params:
                continue
            if g in tm.J_KEYS and lm.PATCH_SETS[tm.J_KEYS.index(g)][0] not in params:   # --tree: with its patch set
                continue
            if prev is not None and g in prev.files:'''),
    # 6. learning rate of J
    ('''        lrs = {g: v * args.lr_scale for g, v in lrs.items()}
        return lrs, train_hidden''',
     '''        for (_, kb_t, _), kj in zip(lm.PATCH_SETS, tm.J_KEYS):   # --tree: J at its patch units' bias rate (per patch)
            if kj in params:
                lrs[kj] = jnp.asarray(lrs[kb_t])[:, :, None] * args.tree_lr_scale
        if args.tree_block and not args.tree_block_learn:   # --tree-block: the block pattern is not trained
            for kj in tm.J_KEYS:
                if kj in lrs:
                    lrs[kj] = 0.0
        if args.tree_top_only:                   # Krotov's variant: the global unit's pixel couplings stay zero
            lrs["W"] = 0.0
            if "Q" in lrs:
                lrs["Q"] = 0.0
        lrs = {g: v * args.lr_scale for g, v in lrs.items()}
        return lrs, train_hidden'''),
]


def main():
    src = open(SRC).read()
    out = src
    for old, new in EDITS:
        if out.count(old) != 1:
            raise SystemExit(f"edit does not match exactly once ({out.count(old)} matches):\n{old[:200]}")
        out = out.replace(old, new)
    head = (f"# GENERATED by make_train_tree.py from ../latent_physical_SGM/train_latent.py (sha256 "
            f"{hashlib.sha256(src.encode()).hexdigest()}): the locked trainer plus --tree. Do not edit; edit "
            f"make_train_tree.py and regenerate.\n")
    lines = out.split("\n", 1)
    out = lines[0] + "\n" + head + lines[1] if lines[0].startswith("#!") else head + out
    with open(os.path.join(HERE, "train_tree.py"), "w") as f:
        f.write(out)
    print(f"wrote train_tree.py ({len(EDITS)} edits, {out.count(chr(10))} lines)")


if __name__ == "__main__":
    main()
