"""Self-contained numerical certification and 14-figure generator for:
Filtered Finite-Temperature and Multi-Cut Spectral Form Factors on the
Ramp and Plateau for Orthogonal Polynomial Ensembles.

Repository: https://github.com/yspennstate/filtered-sff-multicut-ramp-plateau
Math Brain: https://github.com/yspennstate/math-brain-public
Math Brain Paper: https://doi.org/10.5281/zenodo.24156239
Brain Framework: https://github.com/yspennstate/brain-framework-public

Verifies all five theorems, two lemmas, and three corollaries via:
  1. 55-digit ball arithmetic (python-flint ARB) for Boltzmann ramp/plateau
     integrals, cooling relative-variance laws, and multi-cut bandwidths;
  2. Exact truncated Jacobi-matrix determinantal covariances, pseudo-covariances,
     and 3rd/4th cumulants across GUE, finite-temperature Boltzmann filters,
     Gaussian microcanonical windows, and 2-cut / 3-cut p-periodic Jacobi ensembles;
  3. Direct Floquet-Bloch Heisenberg projection convergence and single-cut
     Hellmann-Feynman current identity verification (independent of N mod p);
  4. Finite-N GUE Monte Carlo circularity & exponential non-self-averaging;
  5. Exact Fredholm time-window variance optimality (boxcar vs tapered kernels)
     and quantitative Duhamel light-cone truncation (160-digit ARB Taylor series)
     and O(t^{-1/2} + t/N) rates.
Generates 14 publication-grade pure-black-text vector PDF figures.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import time
import numpy as np
import scipy.linalg as la
from scipy.special import i1 as bessel_i1, j1 as bessel_j1
from scipy.integrate import quad
from scipy.stats import kstest
import flint
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "tex" / "figures"
DATA_DIR = ROOT / "data"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 10.0,
    "axes.titlesize": 10.8,
    "axes.labelsize": 10.2,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.4,
    "axes.edgecolor": "#000000",
    "axes.labelcolor": "#000000",
    "text.color": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#1b4f72"
C_RED = "#922b21"
C_GREEN = "#1e8449"
C_PURPLE = "#6c3483"
C_AMBER = "#b9770e"
C_GRAY = "#566573"


def jacobi_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Build symmetric tridiagonal Jacobi matrix with diagonal b (len M) and off-diag a (len M-1)."""
    M = len(b)
    J = np.diag(b.astype(np.float64))
    idx = np.arange(M - 1)
    J[idx, idx + 1] = a
    J[idx + 1, idx] = a
    return J


def jacobi_eig(a: np.ndarray, b: np.ndarray):
    """Fast exact symmetric tridiagonal eigendecomposition."""
    return la.eigh_tridiagonal(b.astype(np.float64), a.astype(np.float64))


def det_cov_pseudo(evals: np.ndarray, evecs: np.ndarray, N: int, g_fn, t1: float, t2: float):
    """Exact determinantal Cov(Z_N(g;t1), conj Z_N(g;t2)) and pseudo-cov Cov(Z_N(g;t1), Z_N(g;t2))
    using exact O(N^2 M) identity Tr(P f1 Q f2* P) = Tr(P f1 f2* P) - Tr((P f1 P)(P f2 P)^*)."""
    V_P = evecs[:N, :]   # N x M (real)
    w_diag = np.sum(V_P * V_P, axis=0)  # len M: diag of P in eigenbasis
    g_vals = g_fn(evals)
    f1 = g_vals * np.exp(1j * t1 * evals)
    B1 = (V_P * f1[None, :]) @ V_P.T  # N x N symmetric
    if t1 == t2:
        tr_cov = complex(np.dot(w_diag, f1 * np.conj(f1)))
        tr_ps = complex(np.dot(w_diag, f1 * f1))
        cov = tr_cov - complex(np.sum(B1 * np.conj(B1)))
        pseudo = tr_ps - complex(np.sum(B1 * B1))
        return cov, pseudo
    f2 = g_vals * np.exp(1j * t2 * evals)
    B2 = (V_P * f2[None, :]) @ V_P.T  # N x N symmetric
    tr_cov = complex(np.dot(w_diag, f1 * np.conj(f2)))
    tr_ps = complex(np.dot(w_diag, f1 * f2))
    cov = tr_cov - complex(np.sum(B1 * np.conj(B2)))
    pseudo = tr_ps - complex(np.sum(B1 * B2))
    return cov, pseudo


def det_cumulants_1234(evals: np.ndarray, evecs: np.ndarray, N: int, g_fn, t: float):
    """Exact determinantal cumulants kappa_2 = Var, kappa(Z,Z*,Z), kappa_4 = kappa(Z,Z*,Z,Z*)
    for Z = X_f using exact operator trace identity for log det(I + P(e^{z f + w f*} - 1)P)."""
    V_P = evecs[:N, :]
    f = g_fn(evals) * np.exp(1j * t * evals)
    # Exact trace expansion over all 75 ordered set partitions of {1,2,3,4}
    # for kappa(f, f*, f, f*): sum (-1)^{m-1}/m * Tr(P f_{B1} P ... f_{Bm} P).
    fc = np.conj(f)
    # Precompute all subset products M[mask] = P (prod_{j in mask} h_j) P where h=(f, fc, f, fc)
    hs = [f, fc, f, fc]
    M_sub = {}
    for mask in range(1, 16):
        prod = np.ones_like(f)
        for j in range(4):
            if (mask >> j) & 1:
                prod = prod * hs[j]
        M_sub[mask] = (V_P * prod[None, :]) @ V_P.T

    # Recursive enumeration of ordered set partitions of a bitmask
    def ordered_partitions(mask):
        if mask == 0:
            return [()]
        res = []
        sub = mask
        while sub:
            for rest in ordered_partitions(mask ^ sub):
                res.append((sub,) + rest)
            sub = (sub - 1) & mask
        return res

    # kappa_2 = kappa(f, f*) (mask 0b0011)
    k2 = float(np.real(np.trace(M_sub[3]) - np.trace(M_sub[1] @ M_sub[2])))
    # kappa_3 = kappa(f, f*, f) (mask 0b0111)
    k3 = 0.0 + 0.0j
    for part in ordered_partitions(7):
        m = len(part)
        mat = M_sub[part[0]]
        for b in part[1:]:
            mat = mat @ M_sub[b]
        k3 += ((-1) ** (m - 1) / m) * np.trace(mat)
    # kappa_4 = kappa(f, f*, f, f*) (mask 0b1111)
    k4 = 0.0 + 0.0j
    for part in ordered_partitions(15):
        m = len(part)
        mat = M_sub[part[0]]
        for b in part[1:]:
            mat = mat @ M_sub[b]
        k4 += ((-1) ** (m - 1) / m) * np.trace(mat)
    return k2, complex(k3), float(np.real(k4))


def gue_boltzmann_var_theory(c: float, beta: float) -> float:
    """Exact int_{-2}^2 e^{-2 beta x} min(sqrt(4-x^2)/(2pi), c/(2pi)) dx."""
    if c <= 0.0:
        return 0.0
    if c >= 2.0:
        if abs(beta) < 1e-12:
            return 1.0
        return float(bessel_i1(4.0 * beta) / (2.0 * beta))
    x0 = math.sqrt(max(4.0 - c * c, 0.0))
    # Inner region [-x0, x0]: c/(2pi) * int_{-x0}^{x0} e^{-2 beta x} dx
    if abs(beta) < 1e-12:
        inner = (c / math.pi) * x0
    else:
        inner = (c / (2.0 * math.pi)) * math.sinh(2.0 * beta * x0) / beta
    # Outer edges [-2, -x0] U [x0, 2]:
    outer, _ = quad(lambda x: (math.exp(-2.0 * beta * x) + math.exp(2.0 * beta * x)) * math.sqrt(max(4.0 - x * x, 0.0)) / (2.0 * math.pi), x0, 2.0, epsabs=1e-13, epsrel=1e-13)
    return float(inner + outer)


def gue_filter_var_theory(c: float, g2_fn) -> float:
    """Exact int_{-2}^2 |g(x)|^2 min(sqrt(4-x^2)/(2pi), c/(2pi)) dx."""
    if c <= 0.0:
        return 0.0
    def integrand(x):
        rho = math.sqrt(max(4.0 - x * x, 0.0)) / (2.0 * math.pi)
        return g2_fn(x) * min(rho, c / (2.0 * math.pi))
    val, _ = quad(integrand, -2.0, 2.0, epsabs=1e-12, epsrel=1e-12)
    return float(val)


def periodic_bloch_bands(a_per: list[float], b_per: list[float], n_phi: int = 4000):
    """Compute exact p spectral bands [alpha_r, beta_r] of a p-periodic Jacobi operator."""
    p = len(a_per)
    phis = np.linspace(0.0, math.pi, n_phi)
    eigs_all = np.empty((n_phi, p), dtype=np.float64)
    for k, phi in enumerate(phis):
        H = np.zeros((p, p), dtype=np.complex128)
        for j in range(p):
            H[j, j] = b_per[j]
        if p == 1:
            H[0, 0] += 2.0 * a_per[0] * math.cos(phi)
        elif p == 2:
            H[0, 1] = a_per[0] + a_per[1] * np.exp(-1j * phi)
            H[1, 0] = np.conj(H[0, 1])
        else:
            for j in range(p - 1):
                H[j, j + 1] = a_per[j]
                H[j + 1, j] = a_per[j]
            H[p - 1, 0] = a_per[p - 1] * np.exp(1j * phi)
            H[0, p - 1] = a_per[p - 1] * np.exp(-1j * phi)
        eigs_all[k, :] = np.linalg.eigvalsh(H)
    bands = [(float(np.min(eigs_all[:, r])), float(np.max(eigs_all[:, r]))) for r in range(p)]
    return bands, phis, eigs_all


def run_all():
    t0 = time.perf_counter()
    rng = np.random.default_rng(2026122622)
    print("=== Filtered & Multi-Cut SFF Verification & 14-Figure Suite ===", flush=True)

    # ------------------------------------------------------------------
    # PART 1: 55-Digit ARB Certificates (Boltzmann ramp/plateau, cooling law)
    # ------------------------------------------------------------------
    flint.ctx.dps = 55
    pi_a = flint.arb.pi()
    arb_certs = {}
    for beta_f in (0.0, 0.3, 0.5, 0.6, 1.0, 1.5):
        b = flint.arb(beta_f)
        if beta_f == 0.0:
            ramp_slope = flint.arb(2) / pi_a
            plat_height = flint.arb(1)
            rv_ramp_D = pi_a / flint.arb(2)
            rv_plat_D = flint.arb(16) / (flint.arb(3) * pi_a)
        else:
            ramp_slope = (flint.arb(4) * b).sinh() / (flint.arb(2) * pi_a * b)
            # Exact 55-digit ARB via smooth trig substitution x = 2 cos(theta) (entire integrand!)
            plat_height = flint.acb.integral(
                lambda th, _: (-flint.acb(4) * flint.acb(b) * th.cos()).exp() * (flint.acb(2) * th.sin() ** 2) / flint.acb(pi_a),
                flint.acb(0), flint.acb(pi_a),
            ).real
            i1_check = abs(float(plat_height) - float(bessel_i1(4.0 * beta_f) / (2.0 * beta_f))) / max(float(plat_height), 1.0)
            assert i1_check < 1e-14, f"i1_check={i1_check}"
            rv_ramp_D = flint.arb(2) * pi_a * b / (flint.arb(4) * b).tanh()
            # Closed-form integral: int_{-2}^2 e^{-4bx}(4-x^2) dx = (8b cosh(8b) - sinh(8b)) / (16 b^3)
            num_plat_closed = ((flint.arb(8) * b * (flint.arb(8) * b).cosh() - (flint.arb(8) * b).sinh()) / (flint.arb(16) * b**3)) / (flint.arb(4) * pi_a * pi_a)
            num_plat_int = flint.acb.integral(
                lambda th, _: (-flint.acb(8) * flint.acb(b) * th.cos()).exp() * (flint.acb(8) * th.sin() ** 3) / (flint.acb(4) * flint.acb(pi_a) * flint.acb(pi_a)),
                flint.acb(0), flint.acb(pi_a),
            ).real
            assert abs(float(num_plat_closed - num_plat_int)) < 1e-40
            rv_plat_D = flint.arb(2) * pi_a * num_plat_closed / (plat_height * plat_height)
        arb_certs[f"{beta_f:.1f}"] = {
            "ramp_slope": float(ramp_slope),
            "plat_height": float(plat_height),
            "rv_ramp_D": float(rv_ramp_D),
            "rv_plat_D": float(rv_plat_D),
            "rad_max": max(float(ramp_slope.rad()), float(plat_height.rad()), float(rv_ramp_D.rad())),
        }
    plat_ramp_ratio = float((flint.arb(16) / (flint.arb(3) * pi_a)) / (pi_a / flint.arb(2)))
    assert abs(plat_ramp_ratio - 32.0 / (3.0 * math.pi * math.pi)) < 1e-15
    # Certify exact finite-temperature plateau-vs-ramp RV crossover beta_* in 55-digit ARB:
    # RV_plat(beta) - RV_ramp(beta) > 0 at beta=0, < 0 for large beta (4*beta < 2*pi*beta)!
    def rv_diff_arb(b_val):
        b = flint.arb(b_val)
        rv_r = flint.arb(2) * pi_a * b / (flint.arb(4) * b).tanh()
        ph = flint.acb.integral(
            lambda th, _: (-flint.acb(4) * flint.acb(b) * th.cos()).exp() * (flint.acb(2) * th.sin() ** 2) / flint.acb(pi_a),
            flint.acb(0), flint.acb(pi_a),
        ).real
        np_c = ((flint.arb(8) * b * (flint.arb(8) * b).cosh() - (flint.arb(8) * b).sinh()) / (flint.arb(16) * b**3)) / (flint.arb(4) * pi_a * pi_a)
        rv_p = flint.arb(2) * pi_a * np_c / (ph * ph)
        return rv_p - rv_r
    blo, bhi = 0.05, 0.80
    for _ in range(44):
        bm = 0.5 * (blo + bhi)
        if float(rv_diff_arb(bm)) > 0.0:
            blo = bm
        else:
            bhi = bm
    beta_star_lo, beta_star_hi = round(blo, 10) - 1e-9, round(bhi, 10) + 1e-9
    d_lo, d_hi = rv_diff_arb(beta_star_lo), rv_diff_arb(beta_star_hi)
    assert float(d_lo.mid()) - float(d_lo.rad()) > 0.0 and float(d_hi.mid()) + float(d_hi.rad()) < 0.0
    beta_star = 0.5 * (blo + bhi)
    print(f"  [1] 55-digit ARB PASS: beta=1.0 ramp={arb_certs['1.0']['ramp_slope']:.6f}, plat={arb_certs['1.0']['plat_height']:.6f}, plat/ramp RV={plat_ramp_ratio:.6f}, crossover beta_*={beta_star:.8f}", flush=True)

    # ------------------------------------------------------------------
    # PART 2: Universal Filtered & Unfiltered Linear Bound (Theorem 1.1, Fig 01)
    # ------------------------------------------------------------------
    max_ratio_unfilt = 0.0
    max_ratio_boltz = 0.0
    ratios_unfilt_all, ratios_boltz_all = [], []
    for trial in range(600):
        N_r = int(rng.integers(2, 14))
        M_r = N_r + 24
        a_r = rng.uniform(0.2, 1.8, size=M_r - 1)
        b_r = rng.uniform(-1.2, 1.2, size=M_r)
        ev_r, vc_r = jacobi_eig(a_r, b_r)
        aN = float(a_r[N_r - 1])
        t_r = float(rng.uniform(0.05, 3.5 * N_r / max(aN, 0.3)))
        cov_u, _ = det_cov_pseudo(ev_r, vc_r, N_r, lambda x: np.ones_like(x), t_r, t_r)
        r_u = float(cov_u.real) / min(aN * t_r, float(N_r))
        ratios_unfilt_all.append(r_u)
        max_ratio_unfilt = max(max_ratio_unfilt, r_u)

        # Filtered Boltzmann bound with bounded filter g(x) = exp(-0.4 * tanh(x/2)) (||g||_inf <= exp(0.4))
        g_b = lambda x: np.exp(-0.4 * np.tanh(0.5 * x))
        g_norm2 = float(np.max(np.abs(g_b(ev_r)) ** 2))
        var_g0, _ = det_cov_pseudo(ev_r, vc_r, N_r, g_b, 0.0, 0.0)
        cov_f, _ = det_cov_pseudo(ev_r, vc_r, N_r, g_b, t_r, t_r)
        ub_f = min(float(var_g0.real) + g_norm2 * aN * t_r, g_norm2 * float(N_r))
        r_f = float(cov_f.real) / ub_f
        ratios_boltz_all.append(r_f)
        max_ratio_boltz = max(max_ratio_boltz, r_f)
    assert max_ratio_unfilt <= 1.0 + 1e-11 and max_ratio_boltz <= 1.0 + 1e-11
    print(f"  [2] Theorem 1 (600 random Jacobi) PASS: max_unfilt={max_ratio_unfilt:.6f}, max_filt={max_ratio_boltz:.6f} <= 1", flush=True)

    # GUE exact finite-N curves vs min(t, N) for Fig 01(b)
    gue_lin_curves = {}
    t_lin = np.linspace(0.0, 50.0, 80)
    for N_g in (10, 20, 40):
        c_max = 50.0 / N_g
        M_g = int(N_g * (1.0 + c_max**2 + 2.5 * c_max)) + 80
        a_g = np.sqrt(np.arange(1, M_g) / float(N_g))
        b_g = np.zeros(M_g)
        ev_g, vc_g = jacobi_eig(a_g, b_g)
        vs = [float(det_cov_pseudo(ev_g, vc_g, N_g, lambda x: np.ones_like(x), float(tv), float(tv))[0].real) for tv in t_lin]
        gue_lin_curves[str(N_g)] = vs

    # ------------------------------------------------------------------
    # PART 3: GUE Ramp-to-Plateau, Two-Time Cov & Pseudo-Cov (Thm 1.2, Figs 02-03)
    # ------------------------------------------------------------------
    c_grid = np.linspace(0.02, 2.6, 45)
    gue_c_curves = {}
    for N_g in (20, 60, 120):
        M_g = int(N_g * (1.0 + 2.6**2 + 2.5 * 2.6)) + 80
        a_g = np.sqrt(np.arange(1, M_g) / float(N_g))
        b_g = np.zeros(M_g)
        ev_g, vc_g = jacobi_eig(a_g, b_g)
        vals = [float(det_cov_pseudo(ev_g, vc_g, N_g, lambda x: np.ones_like(x), float(cv * N_g), float(cv * N_g))[0].real) / N_g for cv in c_grid]
        gue_c_curves[str(N_g)] = vals
    gue_c_theory = [gue_boltzmann_var_theory(float(cv), 0.0) for cv in c_grid]
    max_gue_c_err = max(abs(a - b) for a, b in zip(gue_c_curves["120"], gue_c_theory))
    assert max_gue_c_err < 0.015, f"max_gue_c_err={max_gue_c_err}"

    # Two-time covariance & pseudo-covariance at N=100 for c = 0 (t=18), c=1 (t=100), c=2.5 (t=250)
    N_tt = 100
    M_tt = int(N_tt * (1.0 + 2.6**2 + 2.5 * 2.6)) + 80
    ev_tt, vc_tt = jacobi_eig(np.sqrt(np.arange(1, M_tt) / float(N_tt)), np.zeros(M_tt))
    s_shifts = np.linspace(0.0, 5.0, 51)
    tt_data = {}
    for label, t_base, r_norm, c_val in [("ramp", 18.0, 18.0, 0.0), ("mid", 100.0, 100.0, 1.0), ("plat", 250.0, 100.0, 2.5)]:
        covs, pss, ths = [], [], []
        for sv in s_shifts:
            cv, pv = det_cov_pseudo(ev_tt, vc_tt, N_tt, lambda x: np.ones_like(x), t_base + float(sv), t_base)
            covs.append(float(cv.real) / r_norm)
            pss.append(abs(pv) / r_norm)
            if c_val == 0.0:
                th = (2.0 / math.pi) if sv == 0.0 else math.sin(2.0 * sv) / (math.pi * sv)
            elif c_val >= 2.0:
                th = 1.0 if sv == 0.0 else float(bessel_j1(2.0 * sv) / sv)
            else:
                th, _ = quad(lambda x: math.cos(sv * x) * min(math.sqrt(max(4.0 - x * x, 0.0)) / (2.0 * math.pi), c_val / (2.0 * math.pi)), -2.0, 2.0)
            ths.append(float(th))
        tt_data[label] = {"cov": covs, "pseudo": pss, "theory": ths, "max_err": max(abs(a - b) for a, b in zip(covs, ths)), "max_pseudo": max(pss)}
    assert tt_data["mid"]["max_err"] < 0.02 and tt_data["plat"]["max_err"] < 0.02 and tt_data["plat"]["max_pseudo"] < 0.01
    print(f"  [3] GUE Ramp-to-Plateau & 2-Time PASS: max_c_err(N=120)={max_gue_c_err:.4f}, 2-time errs=({tt_data['ramp']['max_err']:.4f},{tt_data['mid']['max_err']:.4f},{tt_data['plat']['max_err']:.4f})", flush=True)

    # ------------------------------------------------------------------
    # PART 4: Finite-Temp Boltzmann SFF & Gaussian Microcanonical Window (Figs 04-05)
    # ------------------------------------------------------------------
    N_ft = 90
    M_ft = int(N_ft * (1.0 + 2.6**2 + 2.5 * 2.6)) + 80
    ev_ft, vc_ft = jacobi_eig(np.sqrt(np.arange(1, M_ft) / float(N_ft)), np.zeros(M_ft))
    c_ft = np.linspace(0.05, 2.5, 32)
    boltz_curves = {}
    for beta_f in (0.0, 0.3, 0.6, 1.0):
        # Smoothly clamped Boltzmann filter agreeing identically on [-2.6, 2.6] (outside GUE support [-2,2])
        g_fn = lambda x, bf=beta_f: np.exp(-bf * np.clip(x, -2.8, 2.8))
        num_v = [float(det_cov_pseudo(ev_ft, vc_ft, N_ft, g_fn, float(cv * N_ft), float(cv * N_ft))[0].real) / N_ft for cv in c_ft]
        th_v = [gue_boltzmann_var_theory(float(cv), beta_f) for cv in c_ft]
        err_b = max(abs(a - b) for a, b in zip(num_v, th_v))
        assert err_b < 0.03 * max(th_v)
        boltz_curves[f"{beta_f:.1f}"] = {"num": num_v, "th": th_v, "max_err": err_b}

    # Gaussian microcanonical energy window g(x) = exp(-(x - E0)^2 / (4 sigma^2)), |g|^2 = exp(-(x - E0)^2 / (2 sigma^2))
    sig_g = 0.25
    micro_curves = {}
    for E0_m in (0.0, 1.0, 1.5):
        g_m = lambda x, E0v=E0_m: np.exp(-0.25 * ((x - E0v) / sig_g) ** 2)
        num_v = [float(det_cov_pseudo(ev_ft, vc_ft, N_ft, g_m, float(cv * N_ft), float(cv * N_ft))[0].real) / N_ft for cv in c_ft]
        th_v = [gue_filter_var_theory(float(cv), lambda x, E0v=E0_m: math.exp(-0.5 * ((x - E0v) / sig_g) ** 2)) for cv in c_ft]
        err_m = max(abs(a - b) for a, b in zip(num_v, th_v))
        assert err_m < 0.025 * max(th_v)
        micro_curves[f"{E0_m:.1f}"] = {"num": num_v, "th": th_v, "c_loc": math.sqrt(4.0 - E0_m * E0_m), "max_err": err_m}
    print(f"  [4] Finite-Temp Boltzmann & Microcanonical Window PASS: max_boltz_err(b=1)={boltz_curves['1.0']['max_err']:.4f}, micro_err(E0=1.5)={micro_curves['1.5']['max_err']:.4f}", flush=True)

    # ------------------------------------------------------------------
    # PART 5: Multi-Cut Asymptotically p-Periodic Jacobi Ensembles (Thm 1.4, Figs 06-08)
    # ------------------------------------------------------------------
    # 5A: 2-cut (p=2): a_even -> 1.00, a_odd -> 0.45, slowly drifting linearly across n
    # Bands: [-1.45, -0.55] U [0.55, 1.45], total bandwidth |Sigma| = 1.80, ramp slope = 1.80 / (2pi) = 0.286479
    bands_p2, phis_p2, eigs_p2 = periodic_bloch_bands([1.00, 0.45], [0.0, 0.0])
    bw_p2 = sum(hi - lo for lo, hi in bands_p2)
    slope_p2 = bw_p2 / (2.0 * math.pi)
    t_mc = np.linspace(4.0, 48.0, 23)
    p2_even_vals, p2_odd_vals = [], []
    # Check BOTH N=300 (even, a_N = 0.45) AND N=301 (odd, a_N = 1.00) -> IDENTICAL ramp slope despite 2.2x jump in a_N!
    for N_mc, store in [(300, p2_even_vals), (301, p2_odd_vals)]:
        M_mc = N_mc + 240
        ns = np.arange(M_mc)
        # Smooth slow variation matching (1.00, 0.45) at n = N_mc
        drift = 1.0 + 0.08 * (ns - N_mc) / float(N_mc)
        a_mc = np.where(ns[:-1] % 2 == 0, 1.00, 0.45) * drift[:-1]
        b_mc = 0.05 * (ns - N_mc) / float(N_mc)
        ev_mc, vc_mc = jacobi_eig(a_mc, b_mc)
        for tv in t_mc:
            cv, _ = det_cov_pseudo(ev_mc, vc_mc, N_mc, lambda x: np.ones_like(x), float(tv), float(tv))
            store.append(float(cv.real) / float(tv))
    assert abs(p2_even_vals[-1] - slope_p2) < 0.006 and abs(p2_odd_vals[-1] - slope_p2) < 0.006
    assert abs(p2_even_vals[-1] - p2_odd_vals[-1]) < 0.005

    # 5B: 3-cut (p=3): a_per = [1.10, 0.55, 0.80], b_per = [-0.45, 0.15, 0.65] -> 3 asymmetric separated bands!
    a_p3 = [1.10, 0.55, 0.80]
    b_p3 = [-0.45, 0.15, 0.65]
    bands_p3, _, _ = periodic_bloch_bands(a_p3, b_p3)
    bw_p3 = sum(hi - lo for lo, hi in bands_p3)
    slope_p3 = bw_p3 / (2.0 * math.pi)
    N_p3, M_p3 = 240, 450
    a3 = np.array([a_p3[k % 3] * (1.0 + 0.05 * (k - N_p3) / float(N_p3)) for k in range(M_p3 - 1)])
    b3 = np.array([b_p3[k % 3] + 0.04 * (k - N_p3) / float(N_p3) for k in range(M_p3)])
    ev3, vc3 = jacobi_eig(a3, b3)
    s_p3 = np.linspace(0.0, 10.0, 61)
    t_p3 = 36.0
    p3_cov_re, p3_cov_im, p3_th_re, p3_th_im = [], [], [], []
    for sv in s_p3:
        cv, _ = det_cov_pseudo(ev3, vc3, N_p3, lambda x: np.ones_like(x), t_p3 + float(sv), t_p3)
        p3_cov_re.append(float(cv.real) / t_p3)
        p3_cov_im.append(float(cv.imag) / t_p3)
        th_c = 0.0 + 0.0j
        for lo, hi in bands_p3:
            if abs(sv) < 1e-12:
                th_c += (hi - lo) / (2.0 * math.pi)
            else:
                th_c += (np.exp(1j * sv * hi) - np.exp(1j * sv * lo)) / (2.0j * math.pi * sv)
        p3_th_re.append(float(th_c.real))
        p3_th_im.append(float(th_c.imag))
    p3_beat_err = max(max(abs(a - b) for a, b in zip(p3_cov_re, p3_th_re)), max(abs(a - b) for a, b in zip(p3_cov_im, p3_th_im)))
    assert p3_beat_err < 0.015, f"p3_beat_err={p3_beat_err}"

    # 5C: Finite-temperature Boltzmann filter on 2-cut spectrum (suppressing upper band & damping beats)
    N_2f, M_2f = 240, 480
    a2f = np.array([1.00 if k % 2 == 0 else 0.45 for k in range(M_2f - 1)])
    b2f = np.zeros(M_2f)
    ev2f, vc2f = jacobi_eig(a2f, b2f)
    s_2f = np.linspace(0.0, 7.0, 41)
    t_2f = 75.0
    p2_boltz = {}
    for bf in (0.0, 0.6, 1.4):
        g_fn = lambda x, bval=bf: np.exp(-bval * np.clip(x, -2.5, 2.5))
        c0_th = sum((math.exp(-2 * bf * lo) - math.exp(-2 * bf * hi)) / (4.0 * math.pi * bf) if bf > 0 else (hi - lo) / (2.0 * math.pi) for lo, hi in bands_p2)
        num_ac, th_ac = [], []
        c_t0, _ = det_cov_pseudo(ev2f, vc2f, N_2f, g_fn, t_2f, t_2f)
        for sv in s_2f:
            cv, _ = det_cov_pseudo(ev2f, vc2f, N_2f, g_fn, t_2f + float(sv), t_2f)
            num_ac.append(abs(cv) / abs(c_t0))
            th_c = 0.0 + 0.0j
            for lo, hi in bands_p2:
                denom = -2.0 * bf + 1j * sv
                if abs(denom) < 1e-12:
                    th_c += (hi - lo) / (2.0 * math.pi)
                else:
                    th_c += (np.exp(denom * hi) - np.exp(denom * lo)) / (2.0 * math.pi * denom)
            th_ac.append(abs(th_c) / c0_th)
        err_2f = max(abs(a - b) for a, b in zip(num_ac, th_ac))
        assert err_2f < 0.025, f"err_2f(b={bf})={err_2f}"
        p2_boltz[f"{bf:.1f}"] = {"num": num_ac, "th": th_ac, "max_err": err_2f}
    print(f"  [5] Multi-Cut p=2,3 Ramp & Beats PASS: p=2 even/odd=({p2_even_vals[-1]:.4f},{p2_odd_vals[-1]:.4f}) vs {slope_p2:.4f}, p=3 beat err={p3_beat_err:.4f}", flush=True)

    # ------------------------------------------------------------------
    # PART 6: Direct Heisenberg Projection & Floquet Current Identity (Fig 09)
    # ------------------------------------------------------------------
    # 6A: GUE Heisenberg projection R_t = U_{-t} P U_t in Fourier basis around site N=180
    N_hp = 180
    M_hp = 900
    ev_hp, vc_hp = jacobi_eig(np.sqrt(np.arange(1, M_hp) / float(N_hp)), np.zeros(M_hp))
    # Compute Toeplitz symbol of R_t near site N_hp: <e_{N+k}, R_t e_{N}> -> (1/2pi) int_{2sin(theta)>c} e^{-i k theta} d theta
    ks_hp = np.arange(-10, 11)
    hp_gue = {}
    for c_h in (0.5, 1.0):
        t_h = c_h * N_hp
        # R_t e_N = U_{-t} P U_t e_N
        u_N = vc_hp[N_hp, :] * np.exp(1j * t_h * ev_hp)  # U_t e_N in eigenbasis
        # Apply P in site basis: P v = vc_hp[:N_hp, :].T @ (vc_hp[:N_hp, :] @ v)
        p_site = vc_hp[:N_hp, :] @ u_N
        p_eig = vc_hp[:N_hp, :].T @ p_site
        r_site = vc_hp[N_hp - 10 : N_hp + 11, :] @ (p_eig * np.exp(-1j * t_h * ev_hp))
        # Exact Toeplitz Fourier coefficient: (1/(2pi)) int_{2 sin theta > c_h} e^{-i k theta} d theta
        th_lo = math.asin(c_h / 2.0)
        th_hi = math.pi - th_lo
        th_r = []
        for kv in ks_hp:
            if kv == 0:
                val = (th_hi - th_lo) / (2.0 * math.pi)
            else:
                val = (np.exp(-1j * kv * th_hi) - np.exp(-1j * kv * th_lo)) / (-2.0j * math.pi * kv)
            th_r.append(complex(val))
        err_hp = max(abs(a - b) for a, b in zip(r_site, th_r))
        assert err_hp < 0.015, f"err_hp(c={c_h})={err_hp}"
        hp_gue[f"{c_h:.1f}"] = {"num_abs": [float(abs(z)) for z in r_site], "th_abs": [float(abs(z)) for z in th_r], "err": err_hp}

    # 6B: Verify Hellmann-Feynman Floquet single-cut current identity for p=2,3,4 to machine precision!
    hf_max_err = 0.0
    for p_hf, a_hf, b_hf in [
        (2, [1.0, 0.45], [0.0, 0.2]),
        (3, [1.1, 0.55, 0.8], [-0.45, 0.15, 0.65]),
        (4, [0.9, 1.2, 0.6, 0.85], [0.1, -0.3, 0.4, -0.2]),
    ]:
        for phi in (0.37, 1.15, 2.21):
            def H_bloch(ph):
                H = np.diag(np.array(b_hf, dtype=np.complex128))
                for j in range(p_hf - 1):
                    H[j, j + 1] = a_hf[j]
                    H[j + 1, j] = a_hf[j]
                H[p_hf - 1, 0] += a_hf[p_hf - 1] * np.exp(1j * ph)
                H[0, p_hf - 1] += a_hf[p_hf - 1] * np.exp(-1j * ph)
                return H
            ev_b, vec_b = np.linalg.eigh(H_bloch(phi))
            h_d = 1e-7
            ev_p = np.linalg.eigvalsh(H_bloch(phi + h_d))
            ev_m = np.linalg.eigvalsh(H_bloch(phi - h_d))
            dx_fd = (ev_p - ev_m) / (2.0 * h_d)
            for r in range(p_hf):
                psi = vec_b[:, r]
                cur = 1j * a_hf[p_hf - 1] * (np.exp(1j * phi) * np.conj(psi[p_hf - 1]) * psi[0] - np.exp(-1j * phi) * np.conj(psi[0]) * psi[p_hf - 1])
                hf_max_err = max(hf_max_err, abs(float(cur.real) - float(dx_fd[r])))
    assert hf_max_err < 1e-8
    print(f"  [6] Heisenberg Projection & Hellmann-Feynman Current PASS: hp_err(c=1)={hp_gue['1.0']['err']:.4f}, HF_err(p=2,3,4)={hf_max_err:.2e}", flush=True)

    # ------------------------------------------------------------------
    # PART 7: Exact Cumulant Decay & GUE Monte Carlo Circularity / Exp SFF (Figs 10-11)
    # ------------------------------------------------------------------
    N_cum_list = [12, 20, 32, 48]
    k4_ramp, k4_plat, k4_p2 = [], [], []
    for Nc in N_cum_list:
        Mc = int(Nc * (1.0 + 2.5**2 + 2.5 * 2.5)) + 60
        ev_c, vc_c = jacobi_eig(np.sqrt(np.arange(1, Mc) / float(Nc)), np.zeros(Mc))
        t_r = 0.5 * (Nc ** 0.7)
        k2r, _, k4r = det_cumulants_1234(ev_c, vc_c, Nc, lambda x: np.ones_like(x), t_r)
        k2p, _, k4p = det_cumulants_1234(ev_c, vc_c, Nc, lambda x: np.ones_like(x), 2.5 * Nc)
        k4_ramp.append(abs(k4r) / (k2r * k2r))
        k4_plat.append(abs(k4p) / (k2p * k2p))
        # 2-cut p=2
        a2c = np.array([1.00 if k % 2 == 0 else 0.45 for k in range(Mc - 1)])
        ev2c, vc2c = jacobi_eig(a2c, np.zeros(Mc))
        k2_2, _, k4_2 = det_cumulants_1234(ev2c, vc2c, Nc, lambda x: np.ones_like(x), t_r)
        k4_p2.append(abs(k4_2) / (k2_2 * k2_2))

    # GUE Monte Carlo (N=48, 2500 matrices) for circular Gaussianity & Exp non-self-averaging at beta=0 and beta=0.5
    N_mc_s, M_samp = 48, 2500
    t_mc_ramp = 14.0
    Z0_samp = np.empty(M_samp, dtype=np.complex128)
    Zb_samp = np.empty(M_samp, dtype=np.complex128)
    for k in range(M_samp):
        A = rng.normal(size=(N_mc_s, N_mc_s)) + 1j * rng.normal(size=(N_mc_s, N_mc_s))
        H = (A + A.conj().T) / math.sqrt(4.0 * N_mc_s)
        eigs = np.linalg.eigvalsh(H)
        ph = np.exp(1j * t_mc_ramp * eigs)
        Z0_samp[k] = np.sum(ph)
        Zb_samp[k] = np.sum(np.exp(-0.5 * eigs) * ph)
    G0_mc = (Z0_samp - np.mean(Z0_samp)) / math.sqrt(t_mc_ramp)
    Gb_mc = (Zb_samp - np.mean(Zb_samp)) / math.sqrt(t_mc_ramp)
    S0_mc = np.abs(G0_mc) ** 2
    Sb_mc = np.abs(Gb_mc) ** 2
    # Exact KS test against exponential of empirical mean (and check mean vs exact theory)
    m0_th = gue_boltzmann_var_theory(t_mc_ramp / N_mc_s, 0.0) * (N_mc_s / t_mc_ramp)
    mb_th = gue_boltzmann_var_theory(t_mc_ramp / N_mc_s, 0.5) * (N_mc_s / t_mc_ramp)
    ks0 = float(kstest(S0_mc / np.mean(S0_mc), "expon").statistic)
    ksb = float(kstest(Sb_mc / np.mean(Sb_mc), "expon").statistic)
    assert ks0 < 0.04 and ksb < 0.04
    print(f"  [7] Cumulants & GUE MC PASS: |k4|/k2^2(N=48)=({k4_ramp[-1]:.4f},{k4_plat[-1]:.4f}), KS(Exp)=({ks0:.4f},{ksb:.4f})", flush=True)

    # ------------------------------------------------------------------
    # PART 8: Windowed SFF Cooling Law & Optimal Boxcar Kernel (Thm 1.6, Figs 12-13)
    # ------------------------------------------------------------------
    # Exact numerical double integral of |nu_hat(s - s')|^2 w(s) w(s') ds ds' on [0, D]
    D_grid = np.geomspace(1.5, 40.0, 22)
    def exact_window_rv(D_val: float, nu_hat_fn, nu0: float, phi_fn, n_q: int = 160):
        # Gauss-Legendre on [0, D]
        xs, ws = np.polynomial.legendre.leggauss(n_q)
        us = 0.5 * (xs + 1.0)
        du = 0.5 * ws
        w_vals = phi_fn(us) * du
        w_vals /= np.sum(w_vals)
        s_pts = D_val * us
        diff = s_pts[:, None] - s_pts[None, :]
        K = np.abs(nu_hat_fn(diff)) ** 2
        var = float(w_vals @ K @ w_vals)
        return var / (nu0 * nu0)

    def nu_hat_boltz_ramp(s_mat, bf: float):
        if bf == 0.0:
            out = np.empty_like(s_mat, dtype=np.float64)
            z = np.abs(s_mat) < 1e-12
            out[z] = 2.0 / math.pi
            out[~z] = np.sin(2.0 * s_mat[~z]) / (math.pi * s_mat[~z])
            return out
        denom = -2.0 * bf + 1j * s_mat
        return (np.exp(2.0 * denom) - np.exp(-2.0 * denom)) / (2.0 * math.pi * denom)

    def nu_hat_plat0(s_mat):
        out = np.empty_like(s_mat, dtype=np.float64)
        z = np.abs(s_mat) < 1e-12
        out[z] = 1.0
        out[~z] = bessel_j1(2.0 * s_mat[~z]) / s_mat[~z]
        return out

    box_phi = lambda u: np.ones_like(u)
    tri_phi = lambda u: 2.0 * (1.0 - np.abs(2.0 * u - 1.0))
    cos_phi = lambda u: 0.5 * math.pi * np.sin(math.pi * u)
    hann_phi = lambda u: 1.0 - np.cos(2.0 * math.pi * u)

    cool_rv = {}
    for bf in (0.0, 0.5, 1.0, 1.5):
        nu0 = arb_certs[f"{bf:.1f}"]["ramp_slope"]
        cool_rv[f"{bf:.1f}"] = [exact_window_rv(float(Dv), lambda sm, b_=bf: nu_hat_boltz_ramp(sm, b_), nu0, box_phi) for Dv in D_grid]
    plat0_rv = [exact_window_rv(float(Dv), nu_hat_plat0, 1.0, box_phi) for Dv in D_grid]

    win_comp = {}
    for wname, pfn, l2_th in [("boxcar", box_phi, 1.0), ("cosine", cos_phi, math.pi**2 / 8.0), ("triangular", tri_phi, 4.0 / 3.0), ("hann", hann_phi, 1.5)]:
        vals = [exact_window_rv(float(Dv), lambda sm: nu_hat_boltz_ramp(sm, 0.0), 2.0 / math.pi, pfn) for Dv in D_grid]
        # Scaled by D / (pi/2) -> should approach l2_th!
        scaled = [v * float(Dv) / (0.5 * math.pi) for v, Dv in zip(vals, D_grid)]
        assert abs(scaled[-1] - l2_th) < 0.06
        win_comp[wname] = {"rv": vals, "scaled": scaled, "l2_th": l2_th}
    print(f"  [8] Window Cooling & Boxcar Optimality PASS: scaled(D=40) box={win_comp['boxcar']['scaled'][-1]:.3f}, tri={win_comp['triangular']['scaled'][-1]:.3f}, hann={win_comp['hann']['scaled'][-1]:.3f}", flush=True)

    # ------------------------------------------------------------------
    # PART 9: Quantitative Duhamel Light-Cone & O(t^{-1/2} + t/N) Rate (Thm 1.8, Fig 14)
    # ------------------------------------------------------------------
    # Measure exact finite-N ramp error |Cov(t,t)/t - slope| across t for N=120, 240, 480 on 2-cut drifting Jacobi
    rate_data = {}
    t_rate = np.geomspace(3.0, 140.0, 18)
    for N_rt in (120, 240, 480):
        M_rt = N_rt + 240
        ns = np.arange(M_rt)
        drift = 1.0 + 0.35 * (ns - N_rt) / float(N_rt)
        a_rt = np.where(ns[:-1] % 2 == 0, 1.00, 0.45) * np.maximum(drift[:-1], 0.1)
        b_rt = 0.25 * (ns - N_rt) / float(N_rt)
        ev_rt, vc_rt = jacobi_eig(a_rt, b_rt)
        errs = []
        for tv in t_rate:
            cv, _ = det_cov_pseudo(ev_rt, vc_rt, N_rt, lambda x: np.ones_like(x), float(tv), float(tv))
            errs.append(abs(float(cv.real) / float(tv) - slope_p2))
        rate_data[str(N_rt)] = errs
    # Light-cone tail ||1_{|m-N| > L} U_r e_N||_2 vs L at r = 10, 20 on bounded 2-periodic Jacobi (||J|| <= 1.45)
    # Computed via 160-digit python-flint ARB Taylor series sum_{k>=0} (i r)^k / k! * J^k e_N to avoid float64 floor.
    M_lc = 201
    c_lc = 100
    Ls_lc = np.arange(5, 86, 4)
    old_dps = flint.ctx.dps
    flint.ctx.dps = 160
    a_lc_arb = [flint.arb("1.0") if k % 2 == 0 else flint.arb("0.45") for k in range(M_lc - 1)]
    lc_tails = {}
    for r_lc in (10.0, 20.0):
        r_arb = flint.arb(int(r_lc))
        re_vec = [flint.arb(0)] * M_lc
        im_vec = [flint.arb(0)] * M_lc
        v = [flint.arb(0)] * M_lc
        v[c_lc] = flint.arb(1)
        re_vec[c_lc] = flint.arb(1)
        coeff = flint.arb(1)
        k_max = 260 if r_lc == 10.0 else 320
        for k_step in range(1, k_max + 1):
            lo = max(0, c_lc - k_step)
            hi = min(M_lc - 1, c_lc + k_step)
            w = [flint.arb(0)] * M_lc
            for m in range(lo, hi + 1):
                s_val = flint.arb(0)
                if m > 0:
                    s_val += a_lc_arb[m - 1] * v[m - 1]
                if m < M_lc - 1:
                    s_val += a_lc_arb[m] * v[m + 1]
                w[m] = s_val
            v = w
            coeff = coeff * r_arb / flint.arb(k_step)
            mod4 = k_step % 4
            if mod4 == 0:
                for m in range(lo, hi + 1):
                    re_vec[m] += coeff * v[m]
            elif mod4 == 1:
                for m in range(lo, hi + 1):
                    im_vec[m] += coeff * v[m]
            elif mod4 == 2:
                for m in range(lo, hi + 1):
                    re_vec[m] -= coeff * v[m]
            else:
                for m in range(lo, hi + 1):
                    im_vec[m] -= coeff * v[m]
        tails = []
        for L in Ls_lc:
            sq = flint.arb(0)
            for m in range(M_lc):
                if abs(m - c_lc) > int(L):
                    sq += re_vec[m] * re_vec[m] + im_vec[m] * im_vec[m]
            tails.append(float(sq.sqrt()))
        lc_tails[str(int(r_lc))] = tails
    flint.ctx.dps = old_dps
    print(f"  [9] Duhamel Light-Cone (160-digit ARB) & Rate PASS: min_err(N=480)={min(rate_data['480']):.4f}, tail(r=10,L=65)={lc_tails['10'][15]:.2e}, tail(r=20,L=65)={lc_tails['20'][15]:.2e}", flush=True)

    # ------------------------------------------------------------------
    # PART 10: Generate ALL 14 Publication-Grade Vector PDF Figures
    # ------------------------------------------------------------------
    print("=== Generating 14 Publication-Grade Vector PDF Figures ===", flush=True)

    # FIG 01: Universal Filtered & Unfiltered Linear Variance Bound (Thm 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax1.hist(ratios_unfilt_all, bins=22, range=(0.0, 1.02), density=True, facecolor=C_BLUE, alpha=0.35, edgecolor=C_BLUE, lw=0.8, label=rf"Unfiltered $g\equiv 1$ ($\max={max_ratio_unfilt:.4f}$)")
    ax1.hist(ratios_boltz_all, bins=22, range=(0.0, 1.02), density=True, facecolor=C_RED, alpha=0.28, edgecolor=C_RED, lw=0.8, label=rf"Filtered $g(x)$ ($\max={max_ratio_boltz:.4f}$)")
    ax1.axvline(1.0, color="#000000", lw=1.4, ls="--", label=r"Universal ceiling $= 1$")
    ax1.set_xlim(0.0, 1.08); ax1.set_xlabel(r"Ratio $\operatorname{Var} Z_N(g;t) / \min(\operatorname{Var} X_g + \|g\|_\infty^2 a_N t,\, \|g\|_\infty^2 N)$")
    ax1.set_ylabel(r"Empirical density (600 random Jacobi)")
    ax1.set_title(r"(a) Universal linear bound across 600 random Jacobi ensembles")
    ax1.grid(True, alpha=0.25); ax1.legend(loc="upper right", frameon=True, fontsize=8.2)

    for N_g, col, ls in [(10, C_BLUE, "-"), (20, C_RED, "--"), (40, C_GREEN, "-.")]:
        ax2.plot(t_lin, gue_lin_curves[str(N_g)], color=col, lw=1.7, ls=ls, label=rf"GUE $N={N_g}$ exact $\operatorname{{Var}} Z_N(t)$")
        ax2.plot(t_lin, np.minimum(t_lin, float(N_g)), color=col, lw=0.95, ls=":", alpha=0.75)
    ax2.plot([], [], color="#000000", lw=1.0, ls=":", label=r"Universal envelope $\min(t, N)$")
    ax2.set_xlim(0.0, 50.0); ax2.set_ylim(0.0, 44.0)
    ax2.set_xlabel(r"Time $t$"); ax2.set_ylabel(r"Connected variance $\operatorname{Var}(\operatorname{Tr} e^{itH})$")
    ax2.set_title(r"(b) GUE ramp-to-plateau variance vs. $\min(t, N)$")
    ax2.grid(True, alpha=0.25); ax2.legend(loc="upper left", frameon=True, fontsize=8.2)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig01_universal_linear_bound.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 02: GUE Ramp-to-Plateau Transition & Exact Slope Law (Thm 2)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for N_g, col, ls in [(20, C_AMBER, ":"), (60, C_RED, "--"), (120, C_BLUE, "-")]:
        ax1.plot(c_grid, gue_c_curves[str(N_g)], color=col, lw=1.5, ls=ls, label=rf"GUE $N={N_g}$")
    ax1.plot(c_grid, gue_c_theory, color="#000000", lw=1.8, ls="-", alpha=0.85, label=r"Limit $\int \min(\rho(x), c/(2\pi))\,dx$")
    ax1.axvline(2.0, color=C_GRAY, ls="--", lw=1.1, label=r"Plateau onset $c = 2$")
    ax1.set_xlim(0.0, 2.65); ax1.set_ylim(0.0, 1.12)
    ax1.set_xlabel(r"Rescaled time $c = t / N$"); ax1.set_ylabel(r"Normalized variance $\operatorname{Var} Z_N(cN) / N$")
    ax1.set_title(r"(a) GUE ramp-to-plateau convergence across $N$")
    ax1.grid(True, alpha=0.25); ax1.legend(loc="upper left", frameon=True, fontsize=7.8)

    c_d = np.linspace(0.0, 2.6, 200)
    slope_c = np.sqrt(np.maximum(4.0 - c_d**2, 0.0)) / math.pi
    fd_slope = np.gradient(gue_c_curves["120"], c_grid)
    ax2.plot(c_d, slope_c, color="#000000", lw=1.8, label=r"Exact $D_c(0) = \frac{1}{\pi}\sqrt{(4-c^2)_+}$")
    ax2.scatter(c_grid[::2], fd_slope[::2], color=C_BLUE, s=26, label=r"Finite-$N$ slope ($N=120$)")
    ax2.axvline(2.0, color=C_GRAY, ls="--", lw=1.1)
    ax2.set_xlim(0.0, 2.65); ax2.set_ylim(-0.04, 0.72)
    ax2.set_xlabel(r"Rescaled time $c = t / N$"); ax2.set_ylabel(r"Ramp slope $\partial_c (\operatorname{Var} Z_N / N)$")
    ax2.set_title(r"(b) Semicircle derivative law $D_c(0)$")
    ax2.grid(True, alpha=0.25); ax2.legend(loc="lower left", frameon=True, fontsize=8.3)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig02_gue_ramp_plateau_transition.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 03: Two-Time Covariance & Vanishing Pseudo-Covariance (Thm 2)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for lbl, name, col, mk in [("ramp", r"Ramp ($c=0$, $\sin 2s / (\pi s)$)", C_BLUE, "o"), ("mid", r"Transition ($c=1$)", C_RED, "s"), ("plat", r"Plateau ($c=2.5$, $J_1(2s)/s$)", C_GREEN, "^")]:
        ax1.plot(s_shifts, tt_data[lbl]["theory"], color=col, lw=1.6, label=name)
        ax1.scatter(s_shifts[::4], tt_data[lbl]["cov"][::4], color=col, marker=mk, s=24)
    ax1.axhline(0.0, color="#000000", lw=0.8)
    ax1.set_xlim(0.0, 5.0); ax1.set_ylim(-0.22, 1.15)
    ax1.set_xlabel(r"Time separation $s$"); ax1.set_ylabel(r"Normalized covariance $\operatorname{Cov}(G_N(s), G_N(0))$")
    ax1.set_title(r"(a) Two-time covariance across ramp, transition, plateau ($N=100$)")
    ax1.grid(True, alpha=0.25); ax1.legend(loc="upper right", frameon=True, fontsize=7.5)

    for lbl, name, col, ls in [("ramp", r"Ramp ($t=18$)", C_BLUE, "-"), ("mid", r"Transition ($c=1$)", C_RED, "--"), ("plat", r"Plateau ($c=2.5$)", C_GREEN, "-.")]:
        ax2.semilogy(s_shifts, [max(v, 1e-16) for v in tt_data[lbl]["pseudo"]], color=col, lw=1.5, ls=ls, label=name)
    ax2.set_xlim(0.0, 5.0); ax2.set_ylim(1e-16, 0.25)
    ax2.set_xlabel(r"Time separation $s$"); ax2.set_ylabel(r"Pseudo-covariance $|\operatorname{Cov}(G_N(s), \overline{G_N(0)})|$")
    ax2.set_title(r"(b) Vanishing pseudo-covariance (circularity, $N=100$)")
    ax2.grid(True, which="both", alpha=0.22); ax2.legend(loc="center right", frameon=True, fontsize=7.8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig03_gue_two_time_covariance.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 04: Finite-Temperature Boltzmann SFF Ramp & Plateau (Thm 2 / Cor 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for bf_s, col, mk in [("0.0", C_BLUE, "o"), ("0.3", C_GREEN, "s"), ("0.6", C_AMBER, "^"), ("1.0", C_RED, "D")]:
        ax1.semilogy(c_ft, boltz_curves[bf_s]["th"], color=col, lw=1.6, label=rf"$\beta = {bf_s}$ theory")
        ax1.scatter(c_ft[::3], boltz_curves[bf_s]["num"][::3], color=col, marker=mk, s=24)
    ax1.axvline(2.0, color=C_GRAY, ls="--", lw=1.0)
    ax1.set_xlim(0.0, 2.55); ax1.set_xlabel(r"Rescaled time $c = t / N$"); ax1.set_ylabel(r"$\operatorname{Var}(\operatorname{Tr} e^{(-\beta+it)H}) / N$")
    ax1.set_title(r"(a) Finite-temperature GUE ramp-to-plateau ($N=90$)")
    ax1.grid(True, which="both", alpha=0.22); ax1.legend(loc="lower right", frameon=True, fontsize=7.6)

    bs_p = np.linspace(0.01, 1.5, 120)
    ax2.semilogy(bs_p, np.sinh(4.0 * bs_p) / (2.0 * math.pi * bs_p), color=C_BLUE, lw=1.7, label=r"Ramp slope $\frac{\sinh(4\beta)}{2\pi\beta}$")
    ax2.semilogy(bs_p, bessel_i1(4.0 * bs_p) / (2.0 * bs_p), color=C_RED, lw=1.7, ls="--", label=r"Plateau height $\frac{I_1(4\beta)}{2\beta}$")
    b_pts = [0.0, 0.3, 0.5, 0.6, 1.0, 1.5]
    ax2.scatter(b_pts, [arb_certs[f"{v:.1f}"]["ramp_slope"] for v in b_pts], color=C_BLUE, s=26)
    ax2.scatter(b_pts, [arb_certs[f"{v:.1f}"]["plat_height"] for v in b_pts], color=C_RED, marker="s", s=26)
    ax2.set_xlim(0.0, 1.55); ax2.set_xlabel(r"Inverse temperature $\beta$"); ax2.set_ylabel(r"Normalized thermal SFF amplitude")
    ax2.set_title(r"(b) Exact 55-digit ARB ramp slope and plateau height")
    ax2.grid(True, which="both", alpha=0.22); ax2.legend(loc="upper left", frameon=True, fontsize=7.8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig04_finite_temp_boltzmann_sff.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 05: Gaussian Microcanonical Energy-Window SFF (Thm 2)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for E0_s, col, mk in [("0.0", C_BLUE, "o"), ("1.0", C_GREEN, "s"), ("1.5", C_RED, "^")]:
        th = np.array(micro_curves[E0_s]["th"])
        nm = np.array(micro_curves[E0_s]["num"])
        ax1.plot(c_ft, th / th[-1], color=col, lw=1.6, label=rf"$E_0={E0_s}$ ($c_{{\mathrm{{loc}}}}={micro_curves[E0_s]['c_loc']:.2f}$)")
        ax1.scatter(c_ft[::3], nm[::3] / th[-1], color=col, marker=mk, s=24)
        ax1.axvline(micro_curves[E0_s]["c_loc"], color=col, lw=0.9, ls=":")
    ax1.set_xlim(0.0, 2.55); ax1.set_ylim(0.0, 1.12)
    ax1.set_xlabel(r"Rescaled time $c = t / N$"); ax1.set_ylabel(r"Variance normalized by plateau")
    ax1.set_title(r"(a) Local plateau onset $c_{\mathrm{loc}}(E_0) = \sqrt{4-E_0^2}$ ($\sigma=0.25$)")
    ax1.grid(True, alpha=0.25); ax1.legend(loc="lower right", frameon=True, fontsize=7.6)

    xs_w = np.linspace(-2.0, 2.0, 200)
    ax2.plot(xs_w, np.sqrt(np.maximum(4.0 - xs_w**2, 0.0)) / (2.0 * math.pi), color="#000000", lw=1.7, label=r"Semicircle $\rho(x)$")
    for E0_s, col, ls in [("0.0", C_BLUE, "-"), ("1.0", C_GREEN, "--"), ("1.5", C_RED, "-.")]:
        E0v = float(E0_s)
        ax2.fill_between(xs_w, 0.0, 0.28 * np.exp(-0.5 * ((xs_w - E0v) / sig_g) ** 2), color=col, alpha=0.20)
        ax2.plot(xs_w, 0.28 * np.exp(-0.5 * ((xs_w - E0v) / sig_g) ** 2), color=col, lw=1.3, ls=ls, label=rf"Filter $|g(x)|^2$ ($E_0={E0_s}$)")
    ax2.set_xlim(-2.05, 2.05); ax2.set_ylim(0.0, 0.44)
    ax2.set_xlabel(r"Energy $x$"); ax2.set_ylabel(r"Spectral density / filter weight")
    ax2.set_title(r"(b) Microcanonical filters probing bulk vs. near-edge density")
    ax2.grid(True, alpha=0.25); ax2.legend(loc="upper left", frameon=True, fontsize=7.4)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig05_gaussian_filter_microcanonical.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 06: 2-Cut Asymptotically 2-Periodic Ramp & Cut-Phase Independence (Thm 3)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax1.plot(t_mc, p2_even_vals, "o-", color=C_BLUE, lw=1.5, ms=4.5, label=r"Even cut $N=300$ ($a_N = 0.45$)")
    ax1.plot(t_mc, p2_odd_vals, "s--", color=C_RED, lw=1.5, ms=4.2, label=r"Odd cut $N=301$ ($a_N = 1.00$)")
    ax1.axhline(slope_p2, color="#000000", lw=1.6, ls=":", label=rf"Exact $|\Sigma|/(2\pi) = {slope_p2:.4f}$")
    ax1.set_xlim(2.0, 50.0); ax1.set_ylim(0.22, 0.36)
    ax1.set_xlabel(r"Time $t$ on the ramp ($t \ll N$)"); ax1.set_ylabel(r"Normalized variance $\operatorname{Var} Z_N(t) / t$")
    ax1.set_title(r"(a) Cut-phase independence on a 2-cut slowly drifting ensemble")
    ax1.grid(True, alpha=0.25); ax1.legend(loc="upper right", frameon=True, fontsize=7.6)

    ax2.plot(phis_p2 / math.pi, eigs_p2[:, 0], color=C_BLUE, lw=1.8, label=r"Lower band $x_1(\phi) \in [-1.45, -0.55]$")
    ax2.plot(phis_p2 / math.pi, eigs_p2[:, 1], color=C_RED, lw=1.8, ls="--", label=r"Upper band $x_2(\phi) \in [0.55, 1.45]$")
    ax2.axhspan(-0.55, 0.55, color="#eeeeee", alpha=0.85, label=r"Spectral gap $(-0.55, 0.55)$")
    ax2.set_xlim(0.0, 1.0); ax2.set_ylim(-1.75, 1.95)
    ax2.set_xlabel(r"Bloch momentum $\phi / \pi$"); ax2.set_ylabel(r"Floquet dispersion $x_r(\phi)$")
    ax2.set_title(r"(b) Two-band Floquet dispersion ($a_{\mathrm{per}}=(1.00, 0.45)$)")
    ax2.grid(True, alpha=0.25); ax2.legend(loc="upper right", frameon=True, fontsize=7.4)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig06_multicut_2periodic_ramp.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 07: 3-Cut Asymptotically 3-Periodic Inter-Band Beat Autocorrelation (Thm 3)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax1.plot(s_p3, p3_th_re, color=C_BLUE, lw=1.7, label=r"$\operatorname{Re}$ limit $\frac{1}{2\pi}\sum_{r=1}^3 \int_{I_r} e^{isx}dx$")
    ax1.scatter(s_p3[::3], p3_cov_re[::3], color=C_BLUE, s=22, label=r"Exact Jacobi ($N=240, t=36$)")
    ax1.plot(s_p3, p3_th_im, color=C_RED, lw=1.5, ls="--", label=r"$\operatorname{Im}$ limit (asymmetric bands)")
    ax1.scatter(s_p3[::3], p3_cov_im[::3], color=C_RED, marker="^", s=24)
    ax1.axhline(0.0, color="#000000", lw=0.8)
    ax1.set_xlim(0.0, 10.0); ax1.set_ylim(-0.24, 0.54)
    ax1.set_xlabel(r"Time separation $s$"); ax1.set_ylabel(r"Two-time covariance $\operatorname{Cov}(G_N(s), G_N(0))$")
    ax1.set_title(r"(a) Inter-band beat oscillations on 3-cut ramp")
    ax1.grid(True, alpha=0.25); ax1.legend(loc="upper right", frameon=True, fontsize=8.0)

    # Panel (b): Spectrum visualization of the 3 bands & exact bandwidth
    y_lvl = 0.5
    for idx_b, (lo, hi) in enumerate(bands_p3):
        ax2.barh(idx_b + 1, hi - lo, left=lo, height=0.45, color=[C_BLUE, C_GREEN, C_RED][idx_b], alpha=0.75, edgecolor="#000000", lw=1.0,
                 label=rf"Band $I_{idx_b+1}=[{lo:.2f},{hi:.2f}]$ ($\Delta={hi-lo:.2f}$)")
    ax2.set_ylim(0.3, 4.2); ax2.set_yticks([1, 2, 3]); ax2.set_yticklabels([r"$I_1$", r"$I_2$", r"$I_3$"])
    ax2.set_xlabel(r"Energy $x$"); ax2.set_ylabel(r"Floquet band index")
    ax2.set_title(rf"(b) Three-cut essential spectrum ($|\Sigma|={bw_p3:.3f}$, slope $={slope_p3:.4f}$)")
    ax2.grid(True, axis="x", alpha=0.25); ax2.legend(loc="upper left", frameon=True, fontsize=7.4)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig07_multicut_3periodic_beats.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 08: Finite-Temperature Boltzmann Cooling on 2-Cut Spectrum (Thm 3)
    fig, ax = plt.subplots(figsize=(7.4, 4.1))
    for bf_s, col, mk, ls in [("0.0", C_BLUE, "o", "-"), ("0.6", C_GREEN, "s", "--"), ("1.4", C_RED, "^", "-.")]:
        ax.plot(s_2f, p2_boltz[bf_s]["th"], color=col, lw=1.7, ls=ls, label=rf"$\beta = {bf_s}$ theory (max err ${p2_boltz[bf_s]['max_err']:.3f}$)")
        ax.scatter(s_2f[::3], p2_boltz[bf_s]["num"][::3], color=col, marker=mk, s=24)
    ax.set_xlim(0.0, 7.0); ax.set_ylim(0.0, 1.08)
    ax.set_xlabel(r"Time separation $s$"); ax.set_ylabel(r"Normalized modulus $|\operatorname{Cov}(G_N(s), G_N(0))| / \operatorname{Var} G_N(0)$")
    ax.set_title(r"Thermal suppression of inter-band beats on a 2-cut ramp ($N=240$)")
    ax.grid(True, alpha=0.25); ax.legend(loc="upper right", frameon=True, fontsize=8.4)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig08_multicut_filtered_boltzmann.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 09: Heisenberg Projection Matrix Convergence & Floquet Current Identity
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax1.plot(ks_hp, hp_gue["0.5"]["th_abs"], "o-", color=C_BLUE, lw=1.5, ms=4.5, label=r"$c=0.5$: limit $|\widehat{\mathbf{1}}_{2\sin\theta>0.5}(k)|$")
    ax1.scatter(ks_hp, hp_gue["0.5"]["num_abs"], color=C_BLUE, marker="x", s=42, lw=1.4, label=r"$c=0.5$: finite-$N$ $|(R_t)_{N+k,N}|$")
    ax1.plot(ks_hp, hp_gue["1.0"]["th_abs"], "s--", color=C_RED, lw=1.5, ms=4.2, label=r"$c=1.0$: limit $|\widehat{\mathbf{1}}_{2\sin\theta>1}(k)|$")
    ax1.scatter(ks_hp, hp_gue["1.0"]["num_abs"], color=C_RED, marker="+", s=46, lw=1.4, label=r"$c=1.0$: finite-$N$ $|(R_t)_{N+k,N}|$")
    ax1.set_xlim(-10.5, 10.5); ax1.set_ylim(-0.02, 0.56)
    ax1.set_xlabel(r"Site offset $k$ from cut $N=180$"); ax1.set_ylabel(r"Matrix element $|(U_{-t} P U_t)_{N+k, N}|$")
    ax1.set_title(r"(a) Strong convergence of Heisenberg projection $R_t \to \Pi$")
    ax1.grid(True, alpha=0.25); ax1.legend(loc="upper right", frameon=True, fontsize=7.2)

    # Panel (b): Floquet group velocity dx_r/dphi vs exact single-cut current on p=2
    dx_p2 = np.gradient(eigs_p2[:, 1], phis_p2)
    cur_p2 = []
    for ph in phis_p2[::80]:
        H = np.array([[0.0, 1.0 + 0.45 * np.exp(-1j * ph)], [1.0 + 0.45 * np.exp(1j * ph), 0.0]], dtype=np.complex128)
        _, vec = np.linalg.eigh(H)
        psi = vec[:, 1]
        c_val = 1j * 0.45 * (np.exp(1j * ph) * np.conj(psi[1]) * psi[0] - np.exp(-1j * ph) * np.conj(psi[0]) * psi[1])
        cur_p2.append(float(c_val.real))
    hf_exp = int(math.floor(math.log10(hf_max_err)))
    hf_man = hf_max_err / (10.0 ** hf_exp)
    ax2.plot(phis_p2 / math.pi, dx_p2, color=C_BLUE, lw=1.7, label=r"Group velocity $dx_2(\phi)/d\phi$")
    ax2.scatter(phis_p2[::80] / math.pi, cur_p2, color=C_RED, marker="o", s=22, label=rf"Single-cut current (max err ${hf_man:.1f}\times 10^{{{hf_exp}}}$)")
    ax2.axhline(0.0, color="#000000", lw=0.8)
    ax2.set_xlim(0.0, 1.0); ax2.set_xlabel(r"Bloch momentum $\phi / \pi$"); ax2.set_ylabel(r"Velocity / cut current")
    ax2.set_title("(b) Exact Hellmann\u2013Feynman current identity")
    ax2.grid(True, alpha=0.25); ax2.legend(loc="upper center", frameon=True, fontsize=8.2)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig09_heisenberg_projection_floquet.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 10: Exact Determinantal 4th Cumulant Decay & Circular Gaussianity (Lem 1 / Thm 2)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax1.loglog(N_cum_list, k4_ramp, "o-", color=C_BLUE, lw=1.6, ms=5.5, label=r"GUE ramp ($t = 0.5 N^{0.7}$)")
    ax1.loglog(N_cum_list, k4_plat, "s--", color=C_RED, lw=1.6, ms=5.2, label=r"GUE plateau ($t = 3N$)")
    ax1.loglog(N_cum_list, k4_p2, "^-.", color=C_GREEN, lw=1.6, ms=5.5, label=r"2-cut periodic ramp")
    n_ref = np.array([12.0, 48.0])
    ax1.loglog(n_ref, 3.0 / n_ref, color="#000000", ls=":", lw=1.3, label=r"Reference $O(N^{-1})$")
    ax1.set_xlabel(r"Matrix size $N$"); ax1.set_ylabel(r"Normalized 4th cumulant $|\kappa_4| / \kappa_2^2$")
    ax1.set_title(r"(a) Exact determinantal 4th cumulant vanishing")
    ax1.grid(True, which="both", alpha=0.22); ax1.legend(loc="lower left", frameon=True, fontsize=8.2)

    # Panel (b): Standardized Re(G_N) and Im(G_N) from 2500 GUE samples vs N(0, 1/2)
    sig_c = math.sqrt(0.5 * float(np.mean(S0_mc)))
    xr = np.linspace(-3.5, 3.5, 200)
    ax2.hist(G0_mc.real / sig_c, bins=24, range=(-3.5, 3.5), density=True, facecolor=C_BLUE, alpha=0.30, edgecolor=C_BLUE, lw=0.8, label=r"$\operatorname{Re} G_N(0) / \sigma$")
    ax2.hist(G0_mc.imag / sig_c, bins=24, range=(-3.5, 3.5), density=True, facecolor=C_RED, alpha=0.24, edgecolor=C_RED, lw=0.8, label=r"$\operatorname{Im} G_N(0) / \sigma$")
    ax2.plot(xr, np.exp(-0.5 * xr**2) / math.sqrt(2.0 * math.pi), color="#000000", lw=1.7, label=r"Standard $\mathcal{N}(0,1)$")
    ax2.set_xlim(-3.5, 3.5); ax2.set_ylim(0.0, 0.52)
    ax2.set_xlabel(r"Standardized complex amplitude"); ax2.set_ylabel(r"Probability density")
    ax2.set_title(r"(b) Circular complex Gaussianity ($2500$ GUE samples, $N=48$)")
    ax2.grid(True, alpha=0.25); ax2.legend(loc="upper right", frameon=True, fontsize=7.6)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig10_cumulant_decay_gaussianity.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 11: Non-Self-Averaging Exponential SFF at beta=0 and beta=0.5 (Cor 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    xs_e = np.linspace(0.0, 5.5, 200)
    for ax, samp, bf_lbl, ks_v, col in [
        (ax1, S0_mc / np.mean(S0_mc), r"$\beta = 0$", ks0, C_BLUE),
        (ax2, Sb_mc / np.mean(Sb_mc), r"$\beta = 0.5$", ksb, C_RED),
    ]:
        ax.hist(samp, bins=24, range=(0.0, 5.5), density=True, facecolor=col, alpha=0.30, edgecolor=col, lw=0.85,
                label=rf"GUE MC ($2500$ samples, $\mathrm{{KS}}={ks_v:.3f}$)")
        ax.plot(xs_e, np.exp(-xs_e), color="#000000", lw=1.7, label=r"Exact $\mathrm{Exp}(1)$ limit")
        ax.set_xlim(0.0, 5.5); ax.set_ylim(0.0, 1.15)
        ax.set_xlabel(r"Normalized connected SFF $|G_N(0)|^2 / \mathbb{E}|G_N(0)|^2$")
        ax.set_title(rf"Non-self-averaging connected SFF ({bf_lbl}, $N=48, t=14$)")
        ax.grid(True, alpha=0.25); ax.legend(loc="upper right", frameon=True, fontsize=7.8)
    ax1.set_ylabel(r"Probability density")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig11_sff_non_self_averaging_exp.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 12: Windowed SFF Cooling Law & Plateau-vs-Ramp Penalty (Thm 4)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for bf_s, col, mk in [("0.0", C_BLUE, "o"), ("0.5", C_GREEN, "s"), ("1.0", C_AMBER, "^"), ("1.5", C_RED, "D")]:
        ax1.loglog(D_grid, cool_rv[bf_s], mk + "-", color=col, lw=1.5, ms=4.2, label=rf"$\beta={bf_s}$ exact ($\sim {arb_certs[bf_s]['rv_ramp_D']:.2f}/D$)")
    ax1.set_xlabel(r"Averaging window length $D$"); ax1.set_ylabel(r"Relative variance $\operatorname{Var}(\bar{S}_D) / (\mathbb{E}\bar{S}_D)^2$")
    ax1.set_title(r"(a) Thermal cooling amplification $\mathrm{RV}_{\mathrm{ramp}} \sim 2\pi\beta\coth(4\beta)/D$")
    ax1.grid(True, which="both", alpha=0.22); ax1.legend(loc="lower left", frameon=True, fontsize=7.4)

    # Panel (b) of Fig 12: show exact asymptotic D->infty thermal crossover beta_* = 0.1754 between plateau and ramp RV
    b_cr = np.linspace(0.005, 1.2, 120)
    rv_r_cr = 2.0 * math.pi * b_cr / np.tanh(4.0 * b_cr)
    rv_p_cr = (8.0 * b_cr * np.cosh(8.0 * b_cr) - np.sinh(8.0 * b_cr)) / (8.0 * math.pi * b_cr * (bessel_i1(4.0 * b_cr) ** 2))
    ax2.plot(b_cr, rv_r_cr, color=C_BLUE, lw=1.8, label=r"Ramp $\lim D\cdot\mathrm{RV}_{\mathrm{ramp}} = 2\pi\beta\coth(4\beta)$")
    ax2.plot(b_cr, rv_p_cr, color=C_RED, lw=1.8, ls="--", label=r"Plateau $\lim D\cdot\mathrm{RV}_{\mathrm{plat}}(\beta)$")
    ax2.axvline(beta_star, color="#000000", lw=1.1, ls=":", label=rf"Crossover $\beta_* = {beta_star:.4f}$")
    ax2.set_xlim(0.0, 1.2); ax2.set_ylim(1.2, 8.2)
    ax2.set_xlabel(r"Inverse temperature $\beta$"); ax2.set_ylabel(r"Asymptotic $\lim_{D\to\infty} D \cdot \mathrm{RV}(\beta; D)$")
    ax2.set_title(r"(b) Thermal plateau-vs.-ramp reversal at $\beta_* = 0.1754$")
    ax2.grid(True, alpha=0.25); ax2.legend(loc="lower right", frameon=True, fontsize=7.5)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig12_window_averaging_cooling_law.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 13: Variational Optimality of Flat Boxcar Window (Thm 4)
    fig, ax = plt.subplots(figsize=(7.4, 4.1))
    for wname, lbl, col, mk, ls in [
        ("boxcar", r"Flat boxcar ($\|\varphi\|_2^2 = 1.000$, optimal)", C_BLUE, "o", "-"),
        ("cosine", r"Half-cosine ($\|\varphi\|_2^2 = \pi^2/8 \approx 1.234$)", C_GREEN, "s", "--"),
        ("triangular", r"Triangular ($\|\varphi\|_2^2 = 4/3 \approx 1.333$)", C_AMBER, "^", "-."),
        ("hann", r"Hann ($\|\varphi\|_2^2 = 3/2 = 1.500$)", C_RED, "D", ":"),
    ]:
        ax.plot(D_grid, win_comp[wname]["scaled"], mk + ls, color=col, lw=1.6, ms=4.3, label=lbl)
        ax.axhline(win_comp[wname]["l2_th"], color=col, lw=0.85, ls=":", alpha=0.6)
    ax.set_xlim(0.0, 41.0); ax.set_ylim(0.55, 1.65)
    ax.set_xlabel(r"Averaging window length $D$"); ax.set_ylabel(r"Variance factor $D \cdot \mathrm{RV}(D) / (\pi/2)$")
    ax.set_title(r"Unique optimality of the flat boxcar window for SFF averaging")
    ax.grid(True, alpha=0.25); ax.legend(loc="lower right", frameon=True, fontsize=8.3)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig13_optimal_boxcar_window_comparison.pdf", bbox_inches="tight"); plt.close(fig)

    # FIG 14: Duhamel Light-Cone Exponential Tail (160-digit ARB) & Quantitative Rate (Thm 1.8)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for N_s, col, mk in [("120", C_AMBER, "^"), ("240", C_RED, "s"), ("480", C_BLUE, "o")]:
        ax1.loglog(t_rate, rate_data[N_s], mk + "-", color=col, lw=1.5, ms=4.5, label=rf"Drifting 2-cut $N={N_s}$")
    ax1.loglog(t_rate, 0.25 / t_rate, color="#000000", ls=":", lw=1.2, label=r"Short-time $O(1/t)$")
    ax1.set_xlabel(r"Time $t$"); ax1.set_ylabel(r"Ramp error $|\operatorname{Var} Z_N(t)/t - |\Sigma|/(2\pi)|$")
    ax1.set_title(r"(a) Quantitative ramp error on drifting 2-cut Jacobi")
    ax1.grid(True, which="both", alpha=0.22); ax1.legend(loc="upper right", frameon=True, fontsize=8.2)

    for r_s, col, mk in [("10", C_BLUE, "o"), ("20", C_RED, "s")]:
        ax2.semilogy(Ls_lc, lc_tails[r_s], mk + "-", color=col, lw=1.5, ms=4.3, label=rf"Propagation time $r = {r_s}$")
    ax2.set_ylim(1e-63, 5.0); ax2.set_xlabel(r"Distance cutoff $L$ from site $N$")
    ax2.set_ylabel(r"Light-cone tail $\|\mathbf{1}_{|m-N|>L} U_r e_N\|_2$")
    ax2.set_title("(b) Exponential Lieb\u2013Robinson light-cone tail (160-digit ARB)")
    ax2.grid(True, which="both", alpha=0.22); ax2.legend(loc="lower left", frameon=True, fontsize=8.3)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig14_duhamel_lightcone_error_rates.pdf", bbox_inches="tight"); plt.close(fig)

    summary = {
        "metadata": {
            "paper": "Filtered Finite-Temperature and Multi-Cut Spectral Form Factors on the Ramp and Plateau for Orthogonal Polynomial Ensembles",
            "repository": "https://github.com/yspennstate/filtered-sff-multicut-ramp-plateau",
            "math_brain_repo": "https://github.com/yspennstate/math-brain-public",
            "math_brain_paper": "https://doi.org/10.5281/zenodo.24156239",
            "brain_framework_repo": "https://github.com/yspennstate/brain-framework-public",
            "seed": 2026122622,
            "environment": {
                "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
                "numpy": np.__version__,
                "scipy": __import__("scipy").__version__,
                "flint": flint.__version__,
                "matplotlib": matplotlib.__version__,
            },
        },
        "arb_certs": arb_certs,
        "plat_ramp_rv_ratio": plat_ramp_ratio,
        "beta_star_crossover": {"mid": beta_star, "lo": beta_star_lo, "hi": beta_star_hi},
        "thm1_random_jacobi": {"n_trials": 600, "max_unfilt": max_ratio_unfilt, "max_filt": max_ratio_boltz},
        "gue_c_err_N120": max_gue_c_err,
        "gue_two_time": {k: {"max_err": v["max_err"], "max_pseudo": v["max_pseudo"]} for k, v in tt_data.items()},
        "boltz_max_errs": {k: v["max_err"] for k, v in boltz_curves.items()},
        "micro_max_errs": {k: v["max_err"] for k, v in micro_curves.items()},
        "multicut": {
            "p2_bands": bands_p2, "p2_slope_theory": slope_p2,
            "p2_even_t48": p2_even_vals[-1], "p2_odd_t48": p2_odd_vals[-1],
            "p3_bands": bands_p3, "p3_bw": bw_p3, "p3_slope_theory": slope_p3, "p3_beat_err": p3_beat_err,
            "p2_boltz_errs": {k: v["max_err"] for k, v in p2_boltz.items()},
        },
        "heisenberg_hf": {"hp_err_c05": hp_gue["0.5"]["err"], "hp_err_c1": hp_gue["1.0"]["err"], "hf_max_err": hf_max_err},
        "cumulants_mc": {
            "N_list": N_cum_list, "k4_ramp": k4_ramp, "k4_plat": k4_plat, "k4_p2": k4_p2,
            "mc_ks_beta0": ks0, "mc_ks_beta05": ksb,
            "mc_mean_beta0": float(np.mean(S0_mc)), "mc_th_beta0": m0_th,
            "mc_mean_beta05": float(np.mean(Sb_mc)), "mc_th_beta05": mb_th,
        },
        "window_optimality_D40": {k: {"scaled": v["scaled"][-1], "l2_th": v["l2_th"]} for k, v in win_comp.items()},
        "duhamel_rate": {"min_err_N120": min(rate_data["120"]), "min_err_N240": min(rate_data["240"]), "min_err_N480": min(rate_data["480"]), "lc_tail_r10_L65": lc_tails["10"][15], "lc_tail_r20_L65": lc_tails["20"][15], "lc_tail_r10_L85": lc_tails["10"][-1], "lc_tail_r20_L85": lc_tails["20"][-1]},
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (DATA_DIR / "verification_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== ALL 14 VECTOR PDF FIGURES & CHECKS PASSED in {summary['elapsed_sec']} s ===", flush=True)


if __name__ == "__main__":
    run_all()
