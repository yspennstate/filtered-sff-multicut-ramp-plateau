# Filtered, Finite-Temperature, and Multi-Cut Spectral Form Factors on the Ramp and Plateau for Orthogonal Polynomial Ensembles

Paper: [main.pdf](tex/main.pdf)

**Author:** Yitzchak Shmalo
**Zenodo DOI:** [10.5281/zenodo.25668610](https://doi.org/10.5281/zenodo.25668610)

## Summary of Main Results

This repository accompanies the preprint proving **6 Theorems, 2 Lemmas, 3 Corollaries, and 2 Remarks** on filtered, finite-temperature, and multi-cut spectral form factors (SFFs) of orthogonal polynomial ensembles:

1. **Universal Non-Asymptotic Linear Variance Bound & Sharp Unfiltered Constant (Theorems 1.1 and 2.2):** For any orthogonal polynomial ensemble with essentially self-adjoint Jacobi matrix $J$ and any bounded filter $g \in L^\infty(\mu)$,
   $$\operatorname{Var}\operatorname{Tr}(g(H)e^{itH}) \le \min\bigl(\operatorname{Var}\operatorname{Tr} g(H) + a_N\Gamma_N(g)|t|,\; \|g\|_\infty^2 N\bigr).$$
   For the unfiltered SFF ($g \equiv 1$), the Grassmannian principal-angle speed limit $\sum_{j=1}^N \theta_j \le a_N |t|$ implies $\operatorname{Var} Z_N(t) \le \Psi_N(a_N|t|) \le \min(\kappa_* a_N|t|,\, a_N^2 t^2,\, N)$ (and $\sin^2(a_N t)$ for $a_N|t| \le \pi/2$), determining the sharp universal constant $C_* = \kappa_* = \max_{x>0}(\sin^2 x)/x = 0.7246113537767\ldots$ for every $N \ge 1$ (Theorem 2.2).
2. **Functional Circular Gaussian Process Limit for Filtered & Uncut Boltzmann GUE (Theorem 1.2, Corollary 1.3):** Via an exact harmonic-oscillator Glauber--Heisenberg identity (Lemma 3.1), the centered SFF process converges weakly in $C([-S,S];\mathbb{C})$ across all $c = t/N \in [0,\infty]$, including the uncut Boltzmann partition function $\operatorname{Tr} e^{(-\beta+it)H}$ (exact ramp slope $\sinh(4\beta)/(2\pi\beta)$, plateau height $I_1(4\beta)/(2\beta)$) and Gaussian microcanonical windows (local plateau onset $c_{\mathrm{loc}}(E_0) = \sqrt{4 - E_0^2}$).
3. **Multi-Cut Asymptotically $p$-Periodic Ramp Universality & Inter-Band Beats (Theorem 1.4, Corollary 1.5):** A Floquet--Bloch Hellmann--Feynman current identity proves cut-phase independence ($N \bmod p$) with slope $|\Sigma|/(2\pi)$ and exact multi-band beat autocorrelations.
4. **Windowed Cooling and Unique Thermal Noise Reversal $\beta_*$ (Theorem 1.6, Remark 1.7, Corollary 1.9):** Proves exact $1/D$ cooling, Cauchy--Schwarz optimality of the flat boxcar kernel (Remark 1.7), and a unique thermal plateau-vs.-ramp noise reversal at $\beta_* \in [0.1753964214,\, 0.1753964234]$ (analytic power-series uniqueness + 55-digit ARB root certification).
5. **Quantitative Cumulant Decay, Lieb--Robinson Light Cone, Duhamel Rates, and Rajchman Plateau Attainment (Theorem 1.8, Lemma 2.1, Remark 5.1).**

## Repository Contents

- `tex/main.tex`, `tex/main.pdf`: Full LaTeX manuscript (with 14 vector PDF figures, Open Problems section, and 1-symbol-per-row linked Notation table).
- `tex/figures/fig01_*.pdf` through `fig14_*.pdf`: All 14 publication-grade vector PDF figures.
- `code/verify_and_plot.py`: Self-contained Python script (`python-flint` 55-digit ARB, exact determinantal covariances & 4th cumulants, 600 random Jacobi tests, 2500-sample GUE MC, Floquet current identity, window double integrals, and all 14 figures).
- `data/verification_summary.json`: Machine-readable verification outputs.
- `data/verified_refs.json`: Reference metadata for external arXiv and Crossref entries.

## Reproducing the Figures

Run the self-contained verification and plotting script (fixed seed `2026122622`):

```bash
python code/verify_and_plot.py
```

| Figure | File | Summary JSON Key(s) | Main Result Illustrated |
|---|---|---|---|
| Fig. 1 | `tex/figures/fig01_universal_linear_bound.pdf` | `thm1_random_jacobi` | Theorem 1.1 universal linear bound across 600 random Jacobi ensembles & GUE |
| Fig. 2 | `tex/figures/fig02_gue_ramp_plateau_transition.pdf` | `gue_c_err_N120` | Theorem 1.2 GUE ramp-to-plateau collapse & semicircle slope law |
| Fig. 3 | `tex/figures/fig03_gue_two_time_covariance.pdf` | `gue_two_time` | Theorem 1.2 & Lemma 3.1 two-time covariance and circularity |
| Fig. 4 | `tex/figures/fig04_finite_temp_boltzmann_sff.pdf` | `boltz_max_errs`, `arb_certs` | Corollary 1.3(1) uncut Boltzmann GUE SFF & 55-digit ARB formulas |
| Fig. 5 | `tex/figures/fig05_gaussian_filter_microcanonical.pdf` | `micro_max_errs` | Corollary 1.3(2) microcanonical Gaussian window & local onset $c_{\mathrm{loc}}(E_0)$ |
| Fig. 6 | `tex/figures/fig06_multicut_2periodic_ramp.pdf` | `multicut.p2_*` | Theorem 1.4 cut-phase independence on a $2$-cut drifting Jacobi ensemble |
| Fig. 7 | `tex/figures/fig07_multicut_3periodic_beats.pdf` | `multicut.p3_*` | Theorem 1.4 three-cut inter-band beat autocorrelations |
| Fig. 8 | `tex/figures/fig08_multicut_filtered_boltzmann.pdf` | `multicut.p2_boltz_errs` | Corollary 1.5(2) thermal suppression of multi-cut inter-band beats |
| Fig. 9 | `tex/figures/fig09_heisenberg_projection_floquet.pdf` | `heisenberg_hf` | Lemma 3.1(2) Heisenberg projection convergence & Floquet current identity |
| Fig. 10 | `tex/figures/fig10_cumulant_decay_gaussianity.pdf` | `cumulants_mc.k4_*` | Lemma 2.1(2) & Theorem 1.8(1) exact 4th-cumulant decay & Gaussianity |
| Fig. 11 | `tex/figures/fig11_sff_non_self_averaging_exp.pdf` | `cumulants_mc.mc_*` | Corollary 1.5(1) $\mathrm{Exp}(1)$ non-self-averaging ($2500$ GUE samples) |
| Fig. 12 | `tex/figures/fig12_window_averaging_cooling_law.pdf` | `arb_certs`, `beta_star_crossover`, `plat_ramp_rv_ratio` | Theorem 1.6 $1/D$ window cooling & unique thermal reversal $\beta_*$ |
| Fig. 13 | `tex/figures/fig13_optimal_boxcar_window_comparison.pdf` | `window_optimality_D40` | Remark 1.7 flat boxcar vs. half-cosine, triangular, and Hann windows |
| Fig. 14 | `tex/figures/fig14_duhamel_lightcone_error_rates.pdf` | `duhamel_rate` | Theorem 1.8(2) quantitative Duhamel rate & Lieb--Robinson light cone |

## Related Programs

- Math Brain description: https://github.com/yspennstate/math-brain-public
- Math Brain paper: https://doi.org/10.5281/zenodo.24156239
- Brain Framework: https://github.com/yspennstate/brain-framework-public
