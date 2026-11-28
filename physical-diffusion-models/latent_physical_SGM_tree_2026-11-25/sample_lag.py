#!/usr/bin/env python3
"""A patch layer with its own time scale in the sampler (2026-11-28; Krotov's hierarchy of time scales).

Krotov's hierarchical network has three time constants: pixels slowest (tau1), the patch layer in between (tau2),
the top layer instantaneous (tau3 = 0). Our trained models sum both hidden layers exactly, i.e. tau2 -> 0. This
sampler gives the patch layer a finite tau2, with nothing re-trained:

  - the patch units see the pixels through a low-pass filter, tau2 d xlag / dt = x - xlag (his equation for the patch
    layer's currents, tau2 dY/dt = input - Y; for the linear part of the fields a delayed image and delayed fields are
    the same thing);
  - the global unit stays instantaneous: its own pixel fields use the current image, and it sums over the patch
    states given the delayed fields (with J, for a tree run; without J for a locked run);
  - the pixels feel the patch occupations through the couplings at their current position;
  - time is the reverse process's own time (the pixels' unit: their fastest relaxation time is about 0.03).

Everything else is sample_latent.py's code: start states, Brownian keys (the noise acts on the pixels only, with the
same keys, so tau2 -> 0 gives the usual samples), solver, tolerances, knots, quench. The quench after the SDE uses
the instantaneous force (a relaxation to a fixed point, which does not depend on the time constants).

Checks at every start: with xlag = x the delayed drift equals the run's usual drift, and its xlag part is zero.

Usage (GPU job, from this folder); the arguments of sample_latent.py plus:
  --patch-lag TAU2           the patch layer's time constant (> 0)
  --mirror-of RUN            sample a run of the locked out folder (no J): a mirror <RUN>__mirror is made below this
                             folder's out/ (links; samples are written there)
  sbatch jobs/run_gpu.sh sample_lag.py --run RUN --patch-lag 0.03 --n 2000 --chunk 250 --quench 1
Files: samples/sde_base_n<N>_patch-lag<TAU2>[_q1].npy.
"""
import os
import sys
from typing import NamedTuple

import numpy as np


def _pop(flag, cast):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        v = cast(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        return v
    return None


LAG = _pop("--patch-lag", float)
MIRROR_OF = _pop("--mirror-of", str)
if LAG is None or not (np.isfinite(LAG) and LAG > 0):
    raise SystemExit("sample_lag.py needs --patch-lag TAU2 > 0")
if "--stem-suffix" in sys.argv or "--corrector" in sys.argv or "--fast" in sys.argv:
    raise SystemExit("sample_lag.py sets the file suffix itself and has no corrector / --fast")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sample_tree as st  # noqa: E402  (the locked sampler with the tree's force; run root = this folder's out/)
sl, tm, lm = st.sl, st.tm, st.lm
import diffrax  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jax.random as jr  # noqa: E402

if MIRROR_OF is not None:                         # a locked run: its mirror below this folder's out/
    src = os.path.join(os.path.dirname(HERE), "out", "latent_physical_SGM", MIRROR_OF)
    name = os.path.basename(os.path.normpath(MIRROR_OF)) + "__mirror"
    mirror = os.path.join(lm.OUT_ROOT, name)
    os.makedirs(os.path.join(mirror, "samples"), exist_ok=True)
    for f in os.listdir(src):
        if f not in ("samples", "LOCK") and not os.path.lexists(os.path.join(mirror, f)):
            os.symlink(os.path.relpath(os.path.join(src, f), mirror), os.path.join(mirror, f))
    sys.argv += ["--run", name]
sys.argv += ["--stem-suffix", f"_patch-lag{LAG:g}"]

_tree_make_drift, _load = st.make_drift, sl.load_params
CHECKED = False


def load_params(run, **kw):
    out = _load(run, **kw)
    out[4]["patch_lag"] = {"tau2": LAG, "rule": "patch fields from xlag, tau2 d xlag/dt = x - xlag; global unit instantaneous; "
                                                "quench with the instantaneous force"}
    return out


def make_drift(theta_hist, W_hist, b_hist, sampler, problem="mnist28", hidden="ising", local=None, quad=None,
               radius=None, neighbourhood="chebyshev", taus=None, harmonic=None, patch=None, cond=None):
    global CHECKED
    usual = lambda: _tree_make_drift(theta_hist, W_hist, b_hist, sampler, problem, hidden, local, quad, radius,   # noqa: E731
                                     neighbourhood, taus, harmonic=harmonic, patch=patch, cond=cond)
    if sampler != "sde":                          # the quench and every other use: the instantaneous force
        return usual()
    if hidden != "potts" or quad is None or local is None or harmonic is not None or cond is not None or patch is None:
        raise SystemExit("sample_lag: the locked recipe's kind of model only")
    psets = [patch] if isinstance(patch, tuple) else list(patch)
    K = W_hist.shape[1]
    J = st.TREE_J if st.TREE_J is not None else [np.zeros((p[0].shape[0], p[0].shape[1], K, p[0].shape[2])) for p in psets]
    drift, diffusion = st.tree_drift(J, theta_hist, W_hist, b_hist, sampler, problem, hidden, local, quad, radius,
                                     neighbourhood, taus, patch, lag=LAG)
    if not CHECKED:
        ref, _ = usual()
        n = W_hist.shape[2]
        worst, back = 0.0, 0.0
        for i, t in enumerate((0.3, 2.6, 4.95)):
            x = jr.normal(jr.PRNGKey(i), (n,))
            a, b = ref(t, x, None), drift(t, jnp.concatenate([x, x]), None)
            worst = max(worst, float(jnp.max(jnp.abs(a - b[:n])) / jnp.max(jnp.abs(a))))
            back = max(back, float(jnp.max(jnp.abs(b[n:]))))
        ok = worst < 1e-9 and back == 0.0
        print(f"sample_lag check: with xlag = x the delayed drift equals the usual drift, max rel. diff {worst:.1e}; its "
              f"xlag part is {back:.1e} ({'OK' if ok else 'MISMATCH'}); tau2 = {LAG:g}"
              + ("; no J (locked model)" if st.TREE_J is None else ""), flush=True)
        if not ok:
            raise SystemExit("sample_lag: the delayed drift does not reduce to the usual one")
        del ref
        CHECKED = True
    return drift, diffusion


class _Sol(NamedTuple):
    ys: jnp.ndarray


def solve_SDE(drift_fn, diffusion_fn, initial_state, key_brownian, t0, t1, N_save, dt0, rtol=1e-3, atol=1e-6,
              brownian_tolerance=1e-12, step_ts=None):
    """physical_diffusion_fns.network_fns.solve_SDE for the state [x, xlag]: the same Brownian tree (shape (n,), the
    same key) acting on x; xlag starts at x. Returns the x part of the saved states."""
    n = initial_state.shape[0]
    bm = diffrax.VirtualBrownianTree(t0, t1, brownian_tolerance, (n,), key_brownian, diffrax.SpaceTimeLevyArea)
    sol = diffrax.diffeqsolve(
        diffrax.MultiTerm(diffrax.ODETerm(drift_fn), diffrax.ControlTerm(diffusion_fn, bm)), solver=diffrax.SRA1(),
        t0=t0, t1=t1, dt0=dt0, y0=jnp.concatenate([initial_state, initial_state]), args=(),
        saveat=diffrax.SaveAt(ts=jnp.linspace(t0, t1, N_save)), max_steps=1000000000,
        stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol, step_ts=step_ts))
    return _Sol(ys=sol.ys[:, :n])


sl.load_params, sl.make_drift, sl.solve_SDE = load_params, make_drift, solve_SDE

if __name__ == "__main__":
    sl.main()
