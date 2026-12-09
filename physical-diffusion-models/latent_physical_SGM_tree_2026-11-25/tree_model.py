"""The hierarchical ("tree") hidden system for the latent physical SGM (2026-11-25; after the meeting with Dmitry
Krotov, his Hierarchical Associative Memory, arXiv 2107.06446, Section 4.3).

Today's model: the global Potts unit and the per-patch Potts units are each coupled to the pixels only; given the
pixels they are independent. Here they are also coupled to each other by a table J per patch set,

    hidden energy  -E(x, g, s) = a_g(x) + sum_p [ a_{p s_p}(x) + J_p[g, s_p] ],

    a_g  = b_g + W_g . x + Q_g . x^2                       (global unit, K states; as hidden_terms_quad 'potts')
    a_ps = bp_ps + Wp_ps . x_p + Qp_ps . x_p^2             (patch unit p, S states; as patch_terms)
    J_p[g, s]: the energy bonus of state s of patch p when the global unit is in state g (P, K, S).

Given g the patch units are independent, so every hidden unit is still summed out exactly (a tree):

    F_tree(x) = -T logsumexp_g [ a_g / T + sum_p logsumexp_s ((a_ps + J_p[g, s]) / T) ].

J = 0 is today's model (global unit + patch units). In Krotov's network the top layer has no pixel couplings (W = Q =
0); that is the same formula. This is the thermal, exactly summed counterpart of his deterministic network (whose
energy is the naive mean-field free energy of this Potts system).

With pi_g = p(g | x), p(s | g) = softmax_s((a_ps + J_p[g, s]) / T), q_ps = sum_g pi_g p(s | g),
G_g = W_g + 2 Q_g * x, G_ps = Wp_ps + 2 Qp_ps * x_p, gbar_p(g) = sum_s p(s | g) G_ps and
m_g = G_g + sum over sets fold(gbar(g)) (the mean hidden force given g):

    grad F = -sum_g pi_g m_g
    lap F  = -[ sum_g pi_g 2 sum_i Q_gi + sum_p sum_s q_ps 2 sum_j Qp_psj ]
             -(1 / T) [ sum_p sum_s q_ps |G_ps|^2 - sum_g pi_g sum_p |gbar_p(g)|^2 + sum_g pi_g |m_g - sum_g' pi_g' m_g'|^2 ]

(the bracket is the variance of the instantaneous hidden force: within g, the patches are independent; between g).

This module only adds functions; latent_model.py of the locked code is imported, not changed. Per sample the tree
touches K P S posteriors and K P d mean forces, so it is written for a small global unit (K16: no chunking).
"""
import os
import sys

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.join(os.path.dirname(HERE), "latent_physical_SGM")
if MAIN not in sys.path:
    sys.path.insert(0, MAIN)
import latent_model as lm  # noqa: E402

J_KEYS = ("J", "J2", "J3")           # the coupling table of patch set i (lm.PATCH_SETS order): (P, K, S)


def _patch_fields(Wp, Qp, bp, Xp):
    A = lm._pdot(Xp, Wp) + bp[:, None, :]
    if Qp is not None:
        A = A + lm._pdot(Xp * Xp, Qp)
    return A                                                             # (P, B, S)


def tree_sets(params):
    """[(Wp, Qp, bp, J)] of the patch sets present in params, in lm.PATCH_SETS order; a set without its J key gets
    J = 0 (exactly today's independent patch units inside the tree sum)."""
    out = []
    for (kw, kb, kq), kj in zip(lm.PATCH_SETS, J_KEYS):
        if kw in params:
            Wp = params[kw]
            J = params[kj] if kj in params else jnp.zeros((Wp.shape[0], params["W"].shape[0], Wp.shape[1]), Wp.dtype)
            out.append((Wp, params.get(kq), params[kb], J))
    return out


def tree_free_energy(W, Q, b, sets, X, T):
    """F_tree(x) per sample (B,). W (K, N), Q (K, N) or None, b (K,); sets: [(Wp, Qp, bp, J)]."""
    Phi = (X @ W.T + b) / T
    if Q is not None:
        Phi = Phi + ((X * X) @ Q.T) / T
    for Wp, Qp, bp, J in sets:
        geom = lm.patch_geometry(X.shape[1], Wp.shape[0], Wp.shape[2])
        A = _patch_fields(Wp, Qp, bp, geom.unfold(X))
        Phi = Phi + jnp.sum(logsumexp((A[:, :, None, :] + J[:, None, :, :]) / T, axis=-1), axis=0)
    return -T * logsumexp(Phi, axis=1)


def tree_terms(W, Q, b, sets, X, T, with_lap=True):
    """Contributions of the tree (global Potts unit + coupled patch units) to grad F and the Laplacian of F.
    Returns (grad (B, N), lap (B,) or None, pi (B, K), [q (P, B, S) per set], [p(s | g) (P, B, K, S) per set])."""
    B, N = X.shape
    K = W.shape[0]
    X2 = X * X
    Phi = (X @ W.T + b) / T
    if Q is not None:
        Phi = Phi + (X2 @ Q.T) / T
    work = []
    for Wp, Qp, bp, J in sets:
        geom = lm.patch_geometry(N, Wp.shape[0], Wp.shape[2])
        Xp = geom.unfold(X)                                              # (P, B, d)
        A = _patch_fields(Wp, Qp, bp, Xp)                                # (P, B, S)
        AJ = (A[:, :, None, :] + J[:, None, :, :]) / T                   # (P, B, K, S)
        Phi = Phi + jnp.sum(logsumexp(AJ, axis=-1), axis=0)
        work.append((geom, Xp, jax.nn.softmax(AJ, axis=-1)))
    pi = jax.nn.softmax(Phi, axis=1)                                     # (B, K)
    m = jnp.broadcast_to(W[None, :, :], (B, K, N))                       # G_g, (B, K, N)
    if Q is not None:
        m = m + 2.0 * X[:, None, :] * Q[None, :, :]
    lap_a = pi @ jnp.sum(Q, axis=1) * 2.0 if Q is not None else jnp.zeros((B,), X.dtype)
    within = jnp.zeros((B,), X.dtype)
    qs, pcs = [], []
    for (Wp, Qp, bp, J), (geom, Xp, pc) in zip(sets, work):
        P, S, d = Wp.shape
        pcf = pc.reshape(P, B * K, S)
        gbar = lm._pdot_t(pcf, Wp)                                       # (P, B K, d)
        if Qp is not None:
            Xpk = jnp.broadcast_to(Xp[:, :, None, :], (P, B, K, d)).reshape(P, B * K, d)
            gbar = gbar + 2.0 * Xpk * lm._pdot_t(pcf, Qp)
        m = m + geom.fold(gbar).reshape(B, K, N)
        q = jnp.einsum("bk,pbks->pbs", pi, pc)                           # (P, B, S)
        qs.append(q)
        pcs.append(pc)
        if with_lap:
            GG = jnp.sum(Wp * Wp, axis=-1)[:, None, :]
            if Qp is not None:
                GG = GG + 4.0 * lm._pdot(Xp, Wp * Qp) + 4.0 * lm._pdot(Xp * Xp, Qp * Qp)
                lap_a = lap_a + 2.0 * jnp.sum(q * jnp.sum(Qp, axis=-1)[:, None, :], axis=(0, 2))
            g2 = jnp.sum(gbar * gbar, axis=(0, 2)).reshape(B, K)         # sum_p |gbar_p(g)|^2
            within = within + jnp.sum(q * GG, axis=(0, 2)) - jnp.sum(pi * g2, axis=1)
    mbar = jnp.einsum("bk,bkn->bn", pi, m)
    if not with_lap:
        return -mbar, None, pi, qs, pcs
    dm = m - mbar[:, None, :]
    between = jnp.sum(pi * jnp.sum(dm * dm, axis=2), axis=1)
    lap = -lap_a - (within + between) / T
    return -mbar, lap, pi, qs, pcs


def tree_force_direct(W, Q, b, sets, X, T):
    """grad F of the tree alone, (B, N), from the (P, B, K, S) joint fields directly (logsumexp and softmax of
    (a_ps + J_p[g, s]) / T): safe for any J. The reference for tree_force."""
    X2 = X * X
    Phi = (X @ W.T + b) / T
    if Q is not None:
        Phi = Phi + (X2 @ Q.T) / T
    work = []
    for Wp, Qp, bp, J in sets:
        geom = lm.patch_geometry(X.shape[1], Wp.shape[0], Wp.shape[2])
        Xp = geom.unfold(X)
        AJ = (_patch_fields(Wp, Qp, bp, Xp)[:, :, None, :] + J[:, None, :, :]) / T          # (P, B, K, S)
        Phi = Phi + jnp.sum(logsumexp(AJ, axis=-1), axis=0)
        work.append((geom, Xp, AJ))
    pi = jax.nn.softmax(Phi, axis=1)
    g = pi @ W
    if Q is not None:
        g = g + 2.0 * X * (pi @ Q)
    for (Wp, Qp, bp, J), (geom, Xp, AJ) in zip(sets, work):
        q = jnp.einsum("bk,pbks->pbs", pi, jax.nn.softmax(AJ, axis=-1))
        gbar = lm._pdot_t(q, Wp)
        if Qp is not None:
            gbar = gbar + 2.0 * Xp * lm._pdot_t(q, Qp)
        g = g + geom.fold(gbar)
    return -g


def tree_force(W, Q, b, sets, X, T):
    """grad F of the tree alone, (B, N), at about the cost of today's force (for the sampler). The force needs only
    pi and the patch marginals q = sum_g pi_g p(s | g), not the mean force per global state (which only the Laplacian
    needs): grad F = -[sum_g pi_g G_g + fold(sum_s q_ps G_ps)]. With p_ps = softmax_s(a_ps / T) (today's posterior) and
    E_p[g, s] = exp((J_p[g, s] - max_s J_p[g, s]) / T):
        log Z_p(g) = logsumexp_s(a_ps / T) + max_s J_p[g, s] / T + log (p_p . E_p[g]),
        q_ps = p_ps sum_g [pi_g / (p_p . E_p[g])] E_p[g, s],
    two small products per set instead of (P, B, K, S) exponentials. Valid while p_p . E_p[g] does not underflow, i.e.
    J differences of at most a few hundred T in float64 (tree_force_direct has no such limit)."""
    X2 = X * X
    Phi = (X @ W.T + b) / T
    if Q is not None:
        Phi = Phi + (X2 @ Q.T) / T
    work = []
    tiny = jnp.finfo(X.dtype).tiny
    for Wp, Qp, bp, J in sets:
        geom = lm.patch_geometry(X.shape[1], Wp.shape[0], Wp.shape[2])
        Xp = geom.unfold(X)
        A = _patch_fields(Wp, Qp, bp, Xp) / T                                              # (P, B, S)
        p = jax.nn.softmax(A, axis=-1)
        Jm = jnp.max(J, axis=-1, keepdims=True)                                            # (P, K, 1)
        E = jnp.exp((J - Jm) / T)                                                          # (P, K, S), in (0, 1]
        pe = jnp.maximum(lm._pdot(p, E), tiny)                                             # (P, B, K)
        Phi = Phi + jnp.sum(logsumexp(A, axis=-1)[:, :, None] + Jm[:, None, :, 0] / T + jnp.log(pe), axis=0)
        work.append((geom, Xp, p, E, pe))
    pi = jax.nn.softmax(Phi, axis=1)
    g = pi @ W
    if Q is not None:
        g = g + 2.0 * X * (pi @ Q)
    for (Wp, Qp, bp, J), (geom, Xp, p, E, pe) in zip(sets, work):
        q = p * lm._pdot_t(pi[None, :, :] / pe, E)                                         # (P, B, S)
        gbar = lm._pdot_t(q, Wp)
        if Qp is not None:
            gbar = gbar + 2.0 * Xp * lm._pdot_t(q, Qp)
        g = g + geom.fold(gbar)
    return -g


def tree_force_lag(W, Q, b, sets, X, Xlag, T):
    """tree_force with a patch layer that sees the pixels with a delay (Krotov's intermediate time scale): the
    patch units' input fields are taken from Xlag, a low-passed copy of the image (tau2 dXlag/dt = X - Xlag, integrated
    by the sampler), a_ps = bp_ps + Wp_ps . xlag_p + Qp_ps . xlag_p^2. The global unit is instantaneous: its own
    pixel fields use X, and it sums over the patch states given those delayed fields. The pixels feel the resulting
    patch occupations q_ps through the couplings at their current position, G_ps = Wp_ps + 2 Qp_ps * x_p.
    Xlag = X gives tree_force exactly. (For the linear part of the fields, a delayed image is the same as delayed
    fields, tau2 da/dt = a(x) - a, Krotov's equation for the patch layer's currents.)"""
    X2 = X * X
    Phi = (X @ W.T + b) / T
    if Q is not None:
        Phi = Phi + (X2 @ Q.T) / T
    work = []
    tiny = jnp.finfo(X.dtype).tiny
    for Wp, Qp, bp, J in sets:
        geom = lm.patch_geometry(X.shape[1], Wp.shape[0], Wp.shape[2])
        A = _patch_fields(Wp, Qp, bp, geom.unfold(Xlag)) / T                               # delayed fields
        p = jax.nn.softmax(A, axis=-1)
        Jm = jnp.max(J, axis=-1, keepdims=True)
        E = jnp.exp((J - Jm) / T)
        pe = jnp.maximum(lm._pdot(p, E), tiny)
        Phi = Phi + jnp.sum(logsumexp(A, axis=-1)[:, :, None] + Jm[:, None, :, 0] / T + jnp.log(pe), axis=0)
        work.append((geom, p, E, pe))
    pi = jax.nn.softmax(Phi, axis=1)
    g = pi @ W
    if Q is not None:
        g = g + 2.0 * X * (pi @ Q)
    for (Wp, Qp, bp, J), (geom, p, E, pe) in zip(sets, work):
        q = p * lm._pdot_t(pi[None, :, :] / pe, E)
        gbar = lm._pdot_t(q, Wp)
        if Qp is not None:
            gbar = gbar + 2.0 * geom.unfold(X) * lm._pdot_t(q, Qp)                           # current pixels
        g = g + geom.fold(gbar)
    return -g


def make_tree_loss_per_sample(vis, T, local=True, compute_dtype=None):
    """The per-sample implicit score-matching loss of lm.make_loss_per_sample (-lap F / T + |grad F|^2 / (2 T^2)) with
    the global Potts unit and the patch units coupled by params[J_KEYS] (tree_terms); exact statistics only. Without
    any J key it is the same model as lm.make_loss_per_sample(vis, T, K, 'potts', local) (sums in another order)."""
    def loss(params, X, key=None):
        g, lap = vis.grad_lap(params["theta"], X)
        gt, lapt, _, _, _ = tree_terms(params["W"], params.get("Q"), params["b"], tree_sets(params), X, T)
        g, lap = g + gt, lap + lapt
        if local:
            gl, lapl, _, _ = lm.local_terms(params["wl"], params["bl"], X, T)
            g, lap = g + gl, lap + lapl
        return -lap / T + jnp.sum(g * g, axis=1) / (2.0 * T * T)

    return loss if compute_dtype is None else lm.in_compute_dtype(loss, compute_dtype)


def make_tree_loss(vis, T, local=True, compute_dtype=None):
    per_sample = make_tree_loss_per_sample(vis, T, local, compute_dtype)
    return lambda params, X, key=None: jnp.mean(per_sample(params, X, key).astype(jnp.float64))


def make_tree_force(vis, T, local=True):
    """grad F (B, N) of the tree model (visible part + tree + per-pixel units), as lm.make_force."""
    def force(params, X):
        g, _ = vis.grad_lap(params["theta"], X)
        g = g + tree_force(params["W"], params.get("Q"), params["b"], tree_sets(params), X, T)
        if local:
            g = g + lm.local_terms(params["wl"], params["bl"], X, T)[0]
        return g

    return force


def hidden_posteriors(params, X, T):
    """Today's model (no J): pi (B, K) of the global unit and [q (P, B, S)] of the patch sets present, given X."""
    A = X @ params["W"].T + params["b"]
    if "Q" in params:
        A = A + (X * X) @ params["Q"].T
    qs = []
    for kw, kb, kq in lm.PATCH_SETS:
        if kw in params:
            Wp = params[kw]
            geom = lm.patch_geometry(X.shape[1], Wp.shape[0], Wp.shape[2])
            qs.append(jax.nn.softmax(_patch_fields(Wp, params.get(kq), params[kb], geom.unfold(X)) / T, axis=-1))
    return jax.nn.softmax(A / T, axis=1), qs


def cooccurrence_J(data, geom, centres, K, T, seed, scale=1.0, clip=4.0, alpha=1.0, kmeans_fn=None):
    """A start for J that tells the global states apart without pixel couplings (Krotov's variant: the top unit sees
    only the patch states; with W = Q = 0 and J = 0 all global states would be identical and stay so).
    The training images are clustered into K groups (k-means on the whole image, seed `seed`) and every patch vector is
    assigned to the nearest of its patch unit's S start templates (`centres` (P, S, d): the k-means centres from which
    the patch units start, so state s of unit p is cluster s). Then
        J_p[g, s] = scale * T * clip(log [P(g, s) / (P(g) P(s))], -clip, clip)
    (the co-occurrence of image cluster g and patch cluster s; alpha pseudo-counts spread over the table), and the
    global unit's biases b_g = T log P(g) (centred). Returns J (P, K, S), b (K,), the mean mutual information per
    patch (nats) and the cluster sizes."""
    import numpy as np
    X = np.asarray(data, dtype=np.float64)
    n = X.shape[0]
    km = lm.kmeans if kmeans_fn is None else kmeans_fn
    _, ag = km(X, K, seed)
    ag = np.asarray(ag)
    C = np.asarray(centres, dtype=np.float64)
    P, S, _ = C.shape
    J, mi = np.zeros((P, K, S)), []
    for p in range(P):
        Xp = X[:, geom.idx[p]]
        d2 = np.sum(Xp * Xp, axis=1)[:, None] - 2.0 * Xp @ C[p].T + np.sum(C[p] * C[p], axis=1)[None, :]
        a = np.argmin(d2, axis=1)
        Pj = (np.bincount(ag * S + a, minlength=K * S).reshape(K, S) + alpha / (K * S)) / (n + alpha)
        L = np.log(Pj) - np.log(Pj.sum(1, keepdims=True)) - np.log(Pj.sum(0, keepdims=True))
        mi.append(float(np.sum(Pj * L)))
        J[p] = scale * T * np.clip(L, -clip, clip)
    pg = np.maximum(np.bincount(ag, minlength=K), 1) / n
    b = T * np.log(pg)
    return J, b - b @ pg, float(np.mean(mi)), np.bincount(ag, minlength=K)


# ---------------------------------------------------------------------------------------------------------------
# One patch dictionary shared by all positions (2026-11-30; branch shared_patch_dictionary)
# ---------------------------------------------------------------------------------------------------------------
def tied_params(params, tie_bias=False):
    """params with every patch set's couplings Wp, Qp (and its biases bp with tie_bias) replaced by their mean over
    the positions: one dictionary of S templates used at every position (Krotov's convolutional layer). The patch
    units themselves stay one Potts unit per position; a tree's tables J stay per position (which template is expected
    where). The parameter gradient through this map is the same for every position (the mean of the positions' own
    gradients), so positions that start equal with equal learning rates stay equal: on a device, replicated couplings
    whose updates are averaged."""
    p = dict(params)
    for kw, kb, kq in lm.PATCH_SETS:
        for k in (kw, kq) + ((kb,) if tie_bias else ()):
            if k in p:
                p[k] = jnp.broadcast_to(jnp.mean(p[k], axis=0, keepdims=True), p[k].shape)
    return p


def tie_patches(loss_fn, tie_bias=False):
    """loss_fn(params, ...) evaluated at tied_params(params)."""
    return lambda params, *a: loss_fn(tied_params(params, tie_bias), *a)


def shared_patch_clusters(data, geom, S, seed0, kmeans_fn=None, n_max=400000):
    """lm.patch_clusters for a shared dictionary: ONE k-means (S clusters, seed seed0) on patch vectors drawn from all
    positions (n_max random (image, position) pairs), instead of one k-means per position; the result is repeated for
    every position in lm.patch_clusters' format (C (P, S, d), Sw (P, d, d), pi (P, S), counts, explained_variance,
    seeds, seconds), so that the trainer's start templates and learning-rate scales come out equal at all positions."""
    import time as _time
    import numpy as np
    km = lm.kmeans if kmeans_fn is None else kmeans_fn
    X = np.asarray(data, dtype=np.float64)
    n, P = X.shape[0], geom.P
    t0 = _time.time()
    rng = np.random.default_rng(int(seed0))
    m = int(min(n_max, n * P))
    ii, pp = rng.integers(0, n, m), rng.integers(0, P, m)
    Xp = X[ii[:, None], geom.idx[pp]]                                    # (m, d): patches from every position
    C, assign = km(Xp, S, int(seed0))
    C, assign = np.asarray(C), np.asarray(assign)
    R = Xp - C[assign]
    counts = np.bincount(assign, minlength=S)
    Sw = R.T @ R / (m - S)
    pi = np.maximum(counts, 1) / m
    ev = 1.0 - float(np.sum(R * R)) / max(float(np.sum((Xp - Xp.mean(axis=0)) ** 2)), 1e-300)
    rep = lambda a: np.ascontiguousarray(np.broadcast_to(a[None], (P,) + a.shape))   # noqa: E731
    return {"C": rep(C), "Sw": rep(Sw), "pi": rep(pi), "counts": rep(counts), "explained_variance": np.full(P, ev),
            "seeds": int(seed0) + np.arange(P), "seconds": _time.time() - t0, "shared": True, "n_patches": m}


def shared_force(W, Q, b, sets, X, T):
    """grad F (B, N) of the global unit and patch sets with shared dictionaries, without ever forming a (P, S, d)
    array (for the sampler: the parameter table per trajectory holds S x d numbers per set instead of P x S x d).
    sets: [(Ws (S, d), Qs (S, d) or None, bp (P, S), J (P, K, S) or None)]. A set with J = None is today's independent
    patch units (lm.patch_terms with Wp[p] = Ws for all p); with J: tree_force with Wp[p] = Ws."""
    Phi = (X @ W.T + b) / T
    if Q is not None:
        Phi = Phi + ((X * X) @ Q.T) / T
    work = []
    tiny = jnp.finfo(X.dtype).tiny
    for Ws, Qs, bp, J in sets:
        geom = lm.patch_geometry(X.shape[1], bp.shape[0], Ws.shape[1])
        Xp = geom.unfold(X)                                                                # (P, B, d)
        A = Xp @ Ws.T + bp[:, None, :]
        if Qs is not None:
            A = A + (Xp * Xp) @ Qs.T
        A = A / T                                                                          # (P, B, S)
        p = jax.nn.softmax(A, axis=-1)
        if J is None:
            work.append((geom, Xp, p, None, None))
            continue
        Jm = jnp.max(J, axis=-1, keepdims=True)
        E = jnp.exp((J - Jm) / T)
        pe = jnp.maximum(lm._pdot(p, E), tiny)
        Phi = Phi + jnp.sum(logsumexp(A, axis=-1)[:, :, None] + Jm[:, None, :, 0] / T + jnp.log(pe), axis=0)
        work.append((geom, Xp, p, E, pe))
    pi = jax.nn.softmax(Phi, axis=1)
    g = pi @ W
    if Q is not None:
        g = g + 2.0 * X * (pi @ Q)
    for (Ws, Qs, bp, J), (geom, Xp, p, E, pe) in zip(sets, work):
        q = p if E is None else p * lm._pdot_t(pi[None, :, :] / pe, E)                     # (P, B, S)
        gbar = q @ Ws
        if Qs is not None:
            gbar = gbar + 2.0 * Xp * (q @ Qs)
        g = g + geom.fold(gbar)
    return -g


# ---------------------------------------------------------------------------------------------------------------
# Patch templates per global state ("M x N coupling", Vedansh's idea; 2026-12-09, branch MxN_couplings)
# ---------------------------------------------------------------------------------------------------------------
# Every global state g (K = M of them) has its own N patch templates. In this code that is a tree whose patch units
# have S = K N states in K blocks of N, with the table J fixed to a block pattern: J_p[g, s] = 0 for the states of
# block g and -C T for all others (C large: state s is switched off unless the global unit is in "its" state). Then
#     F = -T log sum_g exp(a_g / T) prod_p sum_{s in block g} exp(a_ps / T)        (up to terms of order e^-C),
# a mixture over the global states of patch models with their own dictionaries. Everything else (exact sum, loss,
# sampler) is the tree's code. With J trained from this start the gate may soften and templates may be shared.
BLOCK = None          # set by train_tree.py --tree-block: dict(K, N, km_seed, shared)


def block_J(P, K, N, penalty):
    """J (P, K, K N): 0 where state s belongs to block g (s // N == g), -penalty elsewhere."""
    import numpy as np
    own = (np.arange(K * N)[None, :] // N) == np.arange(K)[:, None]                      # (K, K N)
    return np.broadcast_to(np.where(own, 0.0, -float(penalty))[None], (P, K, K * N)).copy()


def block_patch_clusters(data, geom, S, seed0, kmeans_fn=None, n_max=400000):
    """lm.patch_clusters for --tree-block: the start templates of block g are the k-means centres (N clusters) of the
    patches of those training images that belong to image cluster g (k-means of the whole images with K clusters and
    the global unit's own seed, so cluster g is global state g at the start; as tree_model.cooccurrence_J).
    State s = g N + j is cluster j of block g. pi_s = P(j | g) / K: the patch unit's start biases hold the frequency of
    a template WITHIN its block (the global unit's own bias carries P(g)). Sw: the pooled within-cluster covariance.
    BLOCK['shared']: one dictionary per block for all positions (patches drawn from all positions, at most n_max per
    block), repeated per position; otherwise one k-means per position and block (seed seed0 + p K + g).
    Returns lm.patch_clusters' dict."""
    import time as _time
    import numpy as np
    K, N, shared = int(BLOCK["K"]), int(BLOCK["N"]), bool(BLOCK["shared"])
    if S != K * N:
        raise ValueError(f"--tree-block {N} with K = {K}: every patch set needs {K * N} states, not {S}")
    km = lm.kmeans if kmeans_fn is None else kmeans_fn
    X = np.asarray(data, dtype=np.float64)
    n, P, d = X.shape[0], geom.P, geom.idx.shape[1]
    t0 = _time.time()
    _, ag = km(X, K, int(BLOCK["km_seed"]))
    ag = np.asarray(ag)
    members = [np.flatnonzero(ag == g) for g in range(K)]
    if min(len(m) for m in members) < 2 * N:
        raise ValueError(f"--tree-block: an image cluster has fewer than {2 * N} images ({sorted(len(m) for m in members)[:3]})")

    def one(Xg_list, seeds):
        """k-means per block on the given patch vectors (one array per block) -> C (S, d), counts (S,), R^T R, n, tot."""
        C, cnt, RtR, tot, mean_all, m_all = np.zeros((S, d)), np.zeros(S, np.int64), np.zeros((d, d)), 0.0, np.zeros(d), 0
        for g, Xg in enumerate(Xg_list):
            Cg, a = km(Xg, N, int(seeds[g]))
            Cg, a = np.asarray(Cg), np.asarray(a)
            R = Xg - Cg[a]
            C[g * N:(g + 1) * N] = Cg
            cnt[g * N:(g + 1) * N] = np.bincount(a, minlength=N)
            RtR += R.T @ R
            mean_all += Xg.sum(axis=0)
            m_all += Xg.shape[0]
        mu = mean_all / m_all
        for Xg in Xg_list:
            tot += float(np.sum((Xg - mu) ** 2))
        return C, cnt, RtR, m_all, tot

    def pis(cnt):
        c = cnt.reshape(K, N).astype(np.float64)
        return (np.maximum(c, 1.0) / np.maximum(c, 1.0).sum(axis=1, keepdims=True) / K).reshape(S)

    if shared:
        rng = np.random.default_rng(int(seed0))
        Xg_list = []
        for g in range(K):
            m = int(min(n_max // K, len(members[g]) * P))
            ii, pp = rng.choice(members[g], m), rng.integers(0, P, m)
            Xg_list.append(X[ii[:, None], geom.idx[pp]])
        C, cnt, RtR, m_all, tot = one(Xg_list, int(seed0) + np.arange(K))
        rep = lambda a: np.ascontiguousarray(np.broadcast_to(a[None], (P,) + a.shape))   # noqa: E731
        out = {"C": rep(C), "Sw": rep(RtR / (m_all - S)), "pi": rep(pis(cnt)), "counts": rep(cnt),
               "explained_variance": np.full(P, 1.0 - float(np.trace(RtR)) / max(tot, 1e-300))}
    else:
        Cs, Sws, ps, cnts, evs = [], [], [], [], []
        for p in range(P):
            Xp = X[:, geom.idx[p]]
            C, cnt, RtR, m_all, tot = one([Xp[members[g]] for g in range(K)], int(seed0) + p * K + np.arange(K))
            Cs.append(C); Sws.append(RtR / (m_all - S)); ps.append(pis(cnt)); cnts.append(cnt)
            evs.append(1.0 - float(np.trace(RtR)) / max(tot, 1e-300))
        out = {"C": np.stack(Cs), "Sw": np.stack(Sws), "pi": np.stack(ps), "counts": np.stack(cnts),
               "explained_variance": np.asarray(evs)}
    out.update(seeds=int(seed0) + np.arange(P), seconds=_time.time() - t0, block=True,
               image_cluster_sizes=[len(m) for m in members])
    return out
