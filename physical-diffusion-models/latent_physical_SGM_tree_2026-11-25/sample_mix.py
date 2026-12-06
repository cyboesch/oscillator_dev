#!/usr/bin/env python3
"""Adiabatic sampling along a MIX of energies instead of along the noise levels (2026-12-06; the user's idea).

Only the model's energy for clean images is used, F_0 = F(x; the last slice, t = 0). The device is programmed with

    U_lam(x) = (1 - lam) F_0(x) + lam x^2 / 2,        lam: 1 -> 0 linearly over the device time S,

and follows its own overdamped Langevin dynamics dx = -grad U_lam ds + sqrt(2T) dW. At lam = 1 the stationary
distribution is N(0, T I) (the usual start states), at lam = 0 the model's distribution for clean images. No
transport term and no intermediate noise level: in the limit S -> infinity the system is in equilibrium with U_lam
throughout. Compare with the slowed reverse process (sample_latent.py --noise-scale G), which passes through the
model's energies F_t of all noise levels and takes the device time 5 G^2.

Usage (GPU job, from this folder): the arguments of sample_tree.py plus
  --mix-time S       total device time of the sweep (S = 5 G^2 matches --noise-scale G in device time)
  --locked-root      the run is in the locked out folder (samples are written there)
  sbatch jobs/run_gpu.sh sample_mix.py --run RUN --mix-time 80 --n 2000 --chunk 250 --quench 0.5,1,2
Files: samples/sde_base_n<N>_energy-mix-of-t0-and-harmonic_S<S>[_q<s>].npy.

How it is wired: the sampler integrates over its usual reverse time tau in [0, 5]; with s = (S / 5) tau the dynamics
is dx = (S / 5) [-(1 - lam) grad F_0 - lam x] dtau + sqrt(2T S / 5) dW, lam = 1 - tau / 5. grad F_0(x) is taken from
the sampler's own PF-ODE drift at the last slice, x - grad F_0 (sample_latent.make_drift(..., 'ode') at tau = 5), so
tree and shared-dictionary runs work through sample_tree.py. The --noise-scale code path of sample_latent.main is
used to get that drift; its reduced_noise() is replaced here.
"""
import math
import os
import sys

import numpy as np


def _pop(flag, cast):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        v = cast(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        return v
    return None


S_MIX = _pop("--mix-time", float)
LOCKED_ROOT = "--locked-root" in sys.argv
if LOCKED_ROOT:
    sys.argv.remove("--locked-root")
if S_MIX is None or not (math.isfinite(S_MIX) and S_MIX > 0):
    raise SystemExit("sample_mix.py needs --mix-time S > 0")
for f in ("--stem-suffix", "--noise-scale", "--force-scale", "--corrector", "--oracle-start", "--fast", "--sampler"):
    if f in sys.argv:
        raise SystemExit(f"sample_mix.py: not with {f}")
# the --noise-scale path hands us the PF-ODE drift; the value itself is not used (it must differ from 1)
sys.argv += ["--stem-suffix", f"_energy-mix-of-t0-and-harmonic_S{S_MIX:g}", "--noise-scale", "2"]

import sample_tree as st  # noqa: E402

lm, sl = st.lm, st.sl
import jax.numpy as jnp  # noqa: E402
import jax.random as jr  # noqa: E402

if LOCKED_ROOT:
    lm.OUT_ROOT = os.path.join(lm.PKG, "out", "latent_physical_SGM")


def mix_drift(drift_ode, lam_force=1.0, g=1.0):
    """Replaces sample_latent.reduced_noise: drift and diffusion of the energy-mix sweep (see the module text)."""
    T_F = float(lm.T_FORWARD)
    rate = S_MIX / T_F

    def grad_F0(x):
        return x - drift_ode(T_F, x, None)

    def drift(t, x, args):
        lam = 1.0 - t / T_F
        return -rate * ((1.0 - lam) * grad_F0(x) + lam * x)

    def diffusion(t, x, args):
        return jnp.sqrt(2.0 * lm.TEMP * rate) * jnp.eye(x.shape[-1], dtype=x.dtype)

    n = None
    try:                                           # checks at the two ends, printed once
        x = jr.normal(jr.PRNGKey(0), (lm.problem_geometry(PROBLEM)[0] ** 2,)) * math.sqrt(lm.TEMP)
        n = x.shape[0]
        a = float(jnp.max(jnp.abs(drift(0.0, x, None) + rate * x)))
        b = float(jnp.max(jnp.abs(drift(T_F, x, None) + rate * grad_F0(x))))
        print(f"sample_mix: device time S = {S_MIX:g} (rate {rate:g} per unit of sampler time); checks on a random state "
              f"({n} pixels): start drift = -rate x (max diff {a:.1e}), end drift = -rate grad F_0 (max diff {b:.1e}); "
              f"|grad F_0| rms {float(jnp.sqrt(jnp.mean(grad_F0(x) ** 2))):.3g}", flush=True)
        if not (a < 1e-9 and b < 1e-9):
            raise SystemExit("sample_mix: end-point check failed")
    except SystemExit:
        raise
    except Exception as e:                         # the check must not hide the sampler's own errors
        print(f"sample_mix: end-point check skipped ({type(e).__name__}: {e})", flush=True)
    return drift, diffusion


PROBLEM = None
_load = sl.load_params


def load_params(run, **kw):
    global PROBLEM
    out = _load(run, **kw)
    PROBLEM = out[5]
    out[4]["energy_mix"] = {"device_time_S": S_MIX, "U": "(1 - lam) F_0 + lam x^2 / 2, lam 1 -> 0 linearly",
                            "note": "the manifest's noise_scale entry is a wiring artefact, not used"}
    return out


sl.load_params = load_params
sl.reduced_noise = mix_drift

if __name__ == "__main__":
    sl.main()
