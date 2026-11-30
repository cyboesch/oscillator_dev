#!/usr/bin/env python3
"""Test of sample_tree.py's compact drift for shared patch dictionaries (2026-11-30) on a random parameter history
of the grey CIFAR geometry (K = 3; 16x16 every 4 px and 8x8 every 2 px, 5 states): it must equal
 1. sample_latent's own drift (per-position arrays) for a run without a tree,
 2. sample_tree's tree drift (per-position arrays) for a run with J,
at random states and times, for the SDE and the ODE.   sbatch jobs/run_cpu.sh test_shared_sampler.py"""
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.random as jr  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import sample_tree as st  # noqa: E402

lm = st.lm
rng = np.random.default_rng(0)
problem, K, S, L = "cifar32g", 3, 5, len(lm.forward_time_pts())
grid, r0 = lm.problem_geometry(problem)
n = grid * grid
conn = lm.connectivity(grid, r0, "chebyshev")
theta0 = np.asarray(lm.paper_theta_layout(conn.shape[0], n)[0])
theta = theta0[None] + 0.05 * rng.standard_normal((L, theta0.size))
W, Q, b = 0.1 * rng.standard_normal((L, K, n)), 0.02 * rng.standard_normal((L, K, n)), rng.standard_normal((L, K))
local = (0.3 * rng.standard_normal((L, n)), 0.3 * rng.standard_normal((L, n)))
patch, Js = [], []
for side, stride in ((16, 4), (8, 2)):
    P, d = ((grid - side) // stride + 1) ** 2, side * side
    Ws, Qs = 0.2 * rng.standard_normal((L, 1, S, d)), 0.03 * rng.standard_normal((L, 1, S, d))
    patch.append((np.broadcast_to(Ws, (L, P, S, d)).copy(), rng.standard_normal((L, P, S)), np.broadcast_to(Qs, (L, P, S, d)).copy(), "potts"))
    Js.append(2.0 * rng.standard_normal((L, P, K, S)))
bad = 0
for sampler in ("sde", "ode"):
    a = (theta, W, b, sampler, problem, "potts", local, Q, None, "chebyshev", None)
    pairs = {"1. no tree: compact shared drift = sample_latent's drift":
             (st._make_drift(*a, harmonic=None, patch=patch, cond=None)[0], st.tree_drift([None, None], *a, patch, shared=True)[0]),
             "2. tree: compact shared drift = tree drift with per-position arrays":
             (st.tree_drift(Js, *a, patch)[0], st.tree_drift(Js, *a, patch, shared=True)[0])}
    for name, (ref, new) in pairs.items():
        worst = 0.0
        for i, t in enumerate((0.02, 0.3, 1.7, 2.6, 4.95)):
            x = jr.normal(jr.PRNGKey(i), (n,))
            u, v = ref(t, x, None), new(t, x, None)
            worst = max(worst, float(jnp.max(jnp.abs(u - v)) / jnp.max(jnp.abs(u))))
        ok = worst < 1e-10
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} {sampler} {name}: max rel. diff {worst:.1e}", flush=True)
print(f"test_shared_sampler: {'ALL PASSED' if not bad else str(bad) + ' FAILED'}")
raise SystemExit(1 if bad else 0)
