"""Textbook 1D Euler-Bernoulli 2D Frame Buckling + Adjoint FEM (H_0 Baseline)."""
import math, numpy as np, scipy.linalg as la, scipy.sparse as sp, scipy.sparse.linalg as spla


def _subdiv(nodes, struts, widths, n_sub):
    if n_sub <= 1:
        return nodes.copy(), struts.copy(), widths.copy(), np.arange(len(struts), dtype=np.int64)
    an = nodes.tolist(); el, ew, par = [], [], []
    for ei, ((i, j), w) in enumerate(zip(struts, widths)):
        p1, p2, prev = nodes[int(i)], nodes[int(j)], int(i)
        for s in range(1, n_sub):
            f = s / n_sub; nid = len(an)
            an.append([float(p1[0] + f * (p2[0] - p1[0])), float(p1[1] + f * (p2[1] - p1[1]))])
            el.append((prev, nid)); ew.append(float(w)); par.append(ei); prev = nid
        el.append((prev, int(j))); ew.append(float(w)); par.append(ei)
    return np.asarray(an, float), np.asarray(el, np.int64), np.asarray(ew, float), np.asarray(par, np.int64)


def _ke(E, a, iv, L):
    ke = np.zeros((len(L), 6, 6))
    ea, e3, e2, e1 = E * a / L, E * iv / (L ** 3), E * iv / (L ** 2), E * iv / L
    ke[:, 0, 0] = ke[:, 3, 3] = ea; ke[:, 0, 3] = ke[:, 3, 0] = -ea
    for r, col, val in ((1,1,12),(4,4,12),(1,4,-12),(4,1,-12)): ke[:, r, col] = val * e3
    for r, col, val in ((1,2,6),(2,1,6),(1,5,6),(5,1,6),(4,2,-6),(2,4,-6),(4,5,-6),(5,4,-6)): ke[:, r, col] = val * e2
    for r, col, val in ((2,2,4),(5,5,4),(2,5,2),(5,2,2)): ke[:, r, col] = val * e1
    return ke


def solve_1d_core(payload, n_modes=3, compute_grad=False):
    on = np.asarray(payload["nodes"], float); st = np.asarray(payload["struts"], np.int64)
    ws = np.asarray(payload["widths"], float); depth = float(payload.get("depth", 10.0))
    E = float(payload.get("youngs_modulus", 1.0)); n_sub = int(payload.get("n_subdiv", 2))
    vol = float(np.sum(np.hypot(on[st[:, 1], 0] - on[st[:, 0], 0], on[st[:, 1], 1] - on[st[:, 0], 1]) * ws * depth))
    nodes, el, ew, par = _subdiv(on, st, ws, n_sub)
    ne, ndof = len(el), 3 * len(nodes); ii, jj = el[:, 0], el[:, 1]
    dx, dy = nodes[jj, 0] - nodes[ii, 0], nodes[jj, 1] - nodes[ii, 1]
    Le = np.hypot(dx, dy); c, s = dx / Le, dy / Le; A, I = depth * ew, depth * (ew ** 3) / 12.0
    T = np.zeros((ne, 6, 6))
    for k in (0, 1, 3, 4): T[:, k, k] = c
    T[:, 0, 1] = T[:, 3, 4] = s; T[:, 1, 0] = T[:, 4, 3] = -s; T[:, 2, 2] = T[:, 5, 5] = 1.0
    dofs = np.stack([3*ii, 3*ii+1, 3*ii+2, 3*jj, 3*jj+1, 3*jj+2], axis=1)
    rows, cols = np.repeat(dofs, 6, axis=1).ravel(), np.tile(dofs, (1, 6)).ravel()
    K0 = sp.csc_matrix((np.einsum("eji,ejk,ekl->eil", T, _ke(E, A, I, Le), T).ravel(), (rows, cols)), (ndof, ndof))
    K0 = 0.5 * (K0 + K0.T)

    y0, y1 = float(on[:, 1].min()), float(on[:, 1].max()); H = max(y1 - y0, 1e-9)
    bot = np.where(nodes[:, 1] <= y0 + 1e-6)[0]; top = np.where(nodes[:, 1] >= y1 - 1e-6)[0]
    ang = math.radians(float(payload.get("load_angle_deg", 0.0)))
    delta = float(payload.get("applied_strain", 0.01)) * H; up = np.zeros(ndof); fixed = set()
    for n in bot: fixed.update((3*int(n), 3*int(n)+1, 3*int(n)+2))
    for n in top:
        fixed.update((3*int(n), 3*int(n)+1, 3*int(n)+2))
        up[3*int(n)], up[3*int(n)+1] = delta * math.sin(ang), -delta * math.cos(ang)
    free = np.array(sorted(set(range(ndof)) - fixed), dtype=np.int64)
    Kff = K0[free, :][:, free].tocsc(); lu = spla.splu(Kff)
    u = up.copy(); u[free] = lu.solve(-(K0[free, :] @ up)); fi = K0 @ u
    F = float(np.sum(fi[3*top]) * math.sin(ang) - np.sum(fi[3*top+1]) * math.cos(ang))

    ul = np.einsum("eij,ej->ei", T, u[dofs]); P_c = -(E * A / Le) * (ul[:, 3] - ul[:, 0])
    uk = np.zeros((ne, 6, 6)); f0 = 1.0 / (30.0 * Le)
    for r, col, val in ((1,1,36),(4,4,36),(1,4,-36),(4,1,-36)): uk[:, r, col] = val * f0
    for r, col, val in ((1,2,3),(2,1,3),(1,5,3),(5,1,3),(4,2,-3),(2,4,-3),(4,5,-3),(5,4,-3)): uk[:, r, col] = val * Le * f0
    for r, col, val in ((2,2,4),(5,5,4),(2,5,-1),(5,2,-1)): uk[:, r, col] = val * (Le ** 2) * f0
    ukg = np.einsum("eji,ejk,ekl->eil", T, uk, T)
    G = sp.csc_matrix(((P_c[:, None, None] * ukg).ravel(), (rows, cols)), (ndof, ndof))
    Gff = (0.5 * (G + G.T))[free, :][:, free].tocsc()
    kr = min(max(n_modes, 2), max(1, len(free) - 2))
    if len(free) <= 80:
        mu, vec = la.eigh(Gff.toarray(), Kff.toarray())
        ix = np.argsort(mu)[::-1]; ix = ix[mu[ix] > 1e-12][:kr]; mu, vec = mu[ix], vec[:, ix]
    else:
        Minv = spla.LinearOperator(Kff.shape, matvec=lu.solve, dtype=float)
        mu, vec = spla.eigsh(Gff, k=kr, M=Kff, Minv=Minv, which="LA", v0=np.sin(np.arange(1, len(free)+1.0)), tol=1e-9)
        ix = np.argsort(mu)[::-1]; mu, vec = mu[ix], vec[:, ix]; m = mu > 1e-12; mu, vec = mu[m], vec[:, m]
    lams = 1.0 / mu; Pm = lams * F
    out = {"critical_buckling_load": float(Pm[0]), "norm_critical_stress": float(Pm[0]*H/max(E*vol, 1e-18)),
           "axial_stiffness": float(F/delta), "mode_gap_ratio": float(lams[1]/lams[0]) if len(lams) >= 2 else 1.0}
    if not compute_grad: return out, None, Pm

    dA, dI = np.full(ne, depth), depth * (ew ** 2) / 4.0
    dke = np.einsum("eji,ejk,ekl->eil", T, _ke(E, dA, dI, Le), T); ue = u[dofs]
    dF = np.bincount(par, weights=np.einsum("ei,eij,ej->e", ue, dke, ue) / delta, minlength=len(st))
    dPm = []
    for m in range(len(lams)):
        lam = float(lams[m]); phi = np.zeros(ndof); phi[free] = vec[:, m]
        phi /= math.sqrt(max(float(phi[free] @ (Gff @ phi[free])), 1e-30)); pe = phi[dofs]
        qe = np.einsum("ei,eij,ej->e", pe, ukg, pe); dK = np.einsum("ei,eij,ej->e", pe, dke, pe)
        dG = (-(E * dA / Le) * (ul[:, 3] - ul[:, 0])) * qe
        rhs = np.zeros(ndof); cx = -(E * A / Le) * qe
        np.add.at(rhs, 3*ii, lam*cx*c); np.add.at(rhs, 3*ii+1, lam*cx*s)
        np.add.at(rhs, 3*jj, -lam*cx*c); np.add.at(rhs, 3*jj+1, -lam*cx*s)
        va = np.zeros(ndof); va[free] = lu.solve(rhs[free])
        dl = np.bincount(par, weights=dK - lam*dG - np.einsum("ei,eij,ej->e", va[dofs], dke, ue), minlength=len(st))
        dPm.append(dl * F + lam * dF)
    return out, dPm, Pm


def self_test():
    fr = {"nodes": [[0.,0.],[1.,0.],[0.,1.],[1.,1.],[0.,2.],[1.,2.]],
          "struts": [[0,2],[1,3],[2,3],[0,3],[2,4],[3,5],[4,5],[2,5]],
          "widths": [0.12,0.12,0.08,0.06,0.12,0.12,0.08,0.06], "depth": 2.0, "youngs_modulus": 1.0, "n_subdiv": 2}
    m, dP, _ = solve_1d_core(fr, n_modes=2, compute_grad=True)
    eps = 1e-6; wp, wm = list(fr["widths"]), list(fr["widths"]); wp[0] += eps; wm[0] -= eps
    fd = (solve_1d_core({**fr, "widths": wp})[0]["critical_buckling_load"] - solve_1d_core({**fr, "widths": wm})[0]["critical_buckling_load"]) / (2 * eps)
    assert m["critical_buckling_load"] > 0 and abs(dP[0][0] - fd) / max(abs(fd), 1e-9) < 2e-3
    return True
