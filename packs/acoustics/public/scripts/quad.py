"""Domain-neutral quadrature for the commons sum-rule observables (v4.4). Identical bytes in every commons pack.

Integrates  I = ∫_0^∞ f(λ) dλ  for integrands of the form ln(|ref| / |response|): bounded except for integrable log
singularities at exact zeros of the response, oscillating in k = 1/λ with period ~ 1/(2 L) (L = optical thickness), and
decaying at both ends. Two regions:
  k-region   λ < 8 L: ∫ f(1/k) / k² dk, stratified with one fixed-jitter node per stratum (dense in the first periods,
             where most of the weight sits), plus a tail estimate beyond the last block;
  low region λ >= 8 L: trapezoid in ln λ up to lam_hi, plus f(lam_hi) * lam_hi.
Singularity refinement: a node whose integrand is a spike (an exact or near zero of the response close to the node)
and HALO nodes on each side are replaced by dense midpoint averages over their strata / trapezoid intervals. Without this an adversary that
can move zeros (the court's own attack) parks a zero on a node and reads a fake 0.5-20 % excess (found twice in v4.4).
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

BLOCKS = ((0.25, 8, 4096), (8, 64, 256), (64, 400, 32), (400, 1600, 8), (1600, 6400, 2), (6400, 25600, 0.5))
N_LOW = 6000
CLIP = 1e-5
SPIKE_F, SPIKE_DF, DEEP_F, N_SUB, MAX_REFINE, HALO = 2.0, 0.2, 6.0, 128, 6000, 8
_M = [int(round((b - a) * n)) for a, b, n in BLOCKS]
_JITTER = np.random.default_rng(20261207).random(sum(_M))


def k_strata(period: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(left edges, widths, nodes) of the k strata."""
    lo, hw, nd, j = [], [], [], 0
    for (a, b, n), m in zip(BLOCKS, _M):
        h = period / n
        e = a * period + np.arange(m) * h
        lo.append(e); hw.append(np.full(m, h)); nd.append(e + _JITTER[j:j + m] * h); j += m
    return np.concatenate(lo), np.concatenate(hw), np.concatenate(nd)


def _spikes(f: np.ndarray) -> np.ndarray:
    nb = np.empty_like(f)
    nb[1:-1] = 0.5 * (f[:-2] + f[2:]); nb[0] = f[1]; nb[-1] = f[-2]
    flag = ((f > SPIKE_F) & (f - nb > SPIKE_DF)) | (f > DEEP_F)
    idx = np.flatnonzero(flag)
    if idx.size * (2 * HALO + 1) > MAX_REFINE:
        idx = idx[np.argsort(f[idx] - nb[idx])[::-1][:MAX_REFINE // (2 * HALO + 1)]]
    # a log singularity biases the nodes around it too (a fixed jitter lets an adversary choose the phase): refine a halo
    halo = (idx[:, None] + np.arange(-HALO, HALO + 1)[None, :]).ravel()
    return np.unique(halo[(halo >= 0) & (halo < f.size)])


def integrate(f: Callable[[np.ndarray], np.ndarray], L: float, lam_hi: float, *, diverge: float = 1e-6) -> tuple[float, float, dict]:
    """(value, ∫|f|, info). value is nan when f(lam_hi) has not decayed (|f| > diverge): the integral does not exist."""
    period = 1.0 / (2.0 * L)
    e, h, k = k_strata(period)
    fk = f(1.0 / k)
    gk, gabs = fk * h / k ** 2, np.abs(fk) * h / k ** 2
    ref_k = _spikes(fk)
    if ref_k.size:
        u = (np.arange(N_SUB) + 0.5) / N_SUB
        ks = e[ref_k, None] + u[None, :] * h[ref_k, None]
        fs = f((1.0 / ks).ravel()).reshape(ks.shape)
        gk[ref_k] = np.mean(fs / ks ** 2, axis=1) * h[ref_k]
        gabs[ref_k] = np.mean(np.abs(fs) / ks ** 2, axis=1) * h[ref_k]
    hi, hi_abs = float(np.sum(gk)), float(np.sum(gabs))
    last = fk[-int(BLOCKS[-1][2] * 400):]
    k_end = BLOCKS[-1][1] * period
    tail, tail_abs = float(np.mean(last)) / k_end, float(np.mean(np.abs(last))) / k_end
    lam = np.logspace(math.log10(4.0 / period), math.log10(lam_hi), N_LOW)
    fl = f(lam)
    if abs(fl[-1]) > diverge:
        return float("nan"), float("nan"), {"diverges": True}
    ul = np.log(lam); du = np.diff(ul)
    seg = 0.5 * (fl[:-1] * lam[:-1] + fl[1:] * lam[1:]) * du
    seg_abs = 0.5 * (np.abs(fl[:-1]) * lam[:-1] + np.abs(fl[1:]) * lam[1:]) * du
    ref_l = _spikes(fl)
    if ref_l.size:
        iv = np.unique(np.concatenate([ref_l - 1, ref_l]))
        iv = iv[(iv >= 0) & (iv < len(du))]
        u = (np.arange(N_SUB) + 0.5) / N_SUB
        us = ul[iv, None] + u[None, :] * du[iv, None]
        ls = np.exp(us)
        fs = f(ls.ravel()).reshape(ls.shape)
        seg[iv] = np.mean(fs * ls, axis=1) * du[iv]
        seg_abs[iv] = np.mean(np.abs(fs) * ls, axis=1) * du[iv]
    lo = float(np.sum(seg)) + float(fl[-1] * lam[-1])
    lo_abs = float(np.sum(seg_abs))
    return hi + tail + lo, hi_abs + tail_abs + lo_abs, {"refined": int(ref_k.size + ref_l.size)}
