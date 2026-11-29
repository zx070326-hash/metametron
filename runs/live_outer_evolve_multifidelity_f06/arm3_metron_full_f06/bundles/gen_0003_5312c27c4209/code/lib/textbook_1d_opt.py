"""Textbook 1D Euler-Bernoulli Lattice Optimizer (H_0 Baseline)."""
import numpy as np
try:
    from textbook_1d_fem import solve_1d_core
except ImportError:
    from bundle_lib.textbook_1d_fem import solve_1d_core


def project_volume_box(w, vw, max_vol, w_lo, w_hi):
    lo = np.broadcast_to(np.asarray(w_lo, float), w.shape)
    hi = np.broadcast_to(np.asarray(w_hi, float), w.shape)
    wc = np.clip(w, lo, hi)
    if float(np.dot(vw, wc)) <= max_vol:
        return wc
    a, b = 0.0, 1.0
    while float(np.dot(vw, np.clip(w - b * vw, lo, hi))) > max_vol:
        b *= 2.0
    for _ in range(50):
        m = 0.5 * (a + b)
        if float(np.dot(vw, np.clip(w - m * vw, lo, hi))) > max_vol:
            a = m
        else:
            b = m
    return np.clip(w - b * vw, lo, hi)


def optimize_1d_beam(seed, *, max_volume, min_width, max_width, n_steps=24):
    """Textbook 1D Euler-Bernoulli adjoint ascent maximizing 1D norm_critical_stress."""
    on = np.asarray(seed["nodes"], float)
    st = np.asarray(seed["struts"], np.int64)
    vw = np.hypot(on[st[:, 1], 0] - on[st[:, 0], 0], on[st[:, 1], 1] - on[st[:, 0], 1]) * float(seed.get("depth", 10.0))
    y0, y1 = float(on[:, 1].min()), float(on[:, 1].max())
    bh = ((on[st[:, 0], 1] <= y0 + 1e-6) & (on[st[:, 1], 1] <= y0 + 1e-6)) | (
        (on[st[:, 0], 1] >= y1 - 1e-6) & (on[st[:, 1], 1] >= y1 - 1e-6)
    )
    w = np.asarray(seed["widths"], float).copy()
    w[bh] = min_width
    w = project_volume_box(w, vw, max_volume * (1.0 - 1e-7), min_width, max_width)
    bw, bs = w.copy(), -1.0
    for step in range(n_steps):
        m, dP, _ = solve_1d_core({**seed, "widths": w.tolist()}, n_modes=2, compute_grad=True)
        if m["norm_critical_stress"] > bs:
            bs, bw = m["norm_critical_stress"], w.copy()
        g = dP[0] / np.maximum(vw, 1e-12)
        gn = float(np.linalg.norm(g))
        if gn < 1e-12:
            break
        w = project_volume_box(w + 0.08 * (0.94 ** step) * (g / gn), vw, max_volume * (1.0 - 1e-7), min_width, max_width)
    return {**seed, "design_name": "Textbook1D_BeamOpt", "widths": bw.tolist()}


def self_test():
    fr = {"nodes": [[0., 0.], [1., 0.], [0., 1.], [1., 1.], [0., 2.], [1., 2.]],
          "struts": [[0, 2], [1, 3], [2, 3], [0, 3], [2, 4], [3, 5], [4, 5], [2, 5]],
          "widths": [0.12, 0.12, 0.08, 0.06, 0.12, 0.12, 0.08, 0.06], "depth": 2.0, "youngs_modulus": 1.0, "n_subdiv": 2}
    opt = optimize_1d_beam(fr, max_volume=2.0, min_width=0.05, max_width=0.20, n_steps=3)
    assert len(opt["widths"]) == 8 and min(opt["widths"]) >= 0.05 - 1e-9
    return True
