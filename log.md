# PC-586 Chronological Log and Bug-Catch Record

This log records every mathematical, numerical, and implementation bug identified and resolved during the development and Slurm verification of this repository.

1. **Theorem 1 — `finite_R_checks` Baker series truncation (`scripts/prove_theorem_1.py`):**
   - *Symptom:* In job `64174776`, $X = 60$ produced `E_X_minus_E_atom = -3.232e-07` and `gamma_eff/gamma_ball = -10.0126`.
   - *Root cause:* The analytical near-origin integral $\int_0^{x_a} x^{-1/2}\phi(x)^{5/2}\,dx$ stopped at $O(x_a^{3/2})$, omitting the $O(B_X^2 x_a^2)$ term ($\sim 3.8\times 10^{-7}$ contribution to $E_X$).
   - *Fix:* Substituted $x = t^2$ ($x^{-1/2}dx = 2\,dt$) and computed the exact degree-20 Baker series for $\phi(t^2)^{5/2}$ in 80-dps Arb via $2gf' = 5g'f$; increased Gauss–Legendre panels to 24; added an exact Pohozaev–virial cross-check $\int_0^X x^{-1/2}\phi^{5/2}\,dx = \frac{5}{7}B_X + \frac{4}{7}X^{1/2}\phi(X)^{5/2}$ asserted to $<10^{-20}$. Result: `ratio_to_limit` climbed monotonically `0.0549 -> 0.1612 -> 0.3267 -> 0.5097` across $X = 15, 30, 60, 120$.

2. **Theorem 2 — `hybr` finite-difference stall and incorrect physical assumption (`scripts/prove_theorem_2.py`, `scripts/run_tamper_tests.py`):**
   - *Symptom:* Job `64174776` failed at `a = 1.5` with MINPACK `"not making good progress"` at `tol = 1e-13`; after replacing the solver, job `64190264` raised `AssertionError: Unexpected dimer instability at a=4.0: -0.01934`.
   - *Root cause (solver):* Finite-difference Jacobian approximation on a stiff 201-variable system stalled near machine-noise precision.
   - *Root cause (physics):* The previous comment/assertion assumed pure-TF-style uniform repulsion ($P > 0, E'' > 0, \kappa_{\mathrm{dim}} > 0$ for all $a$). In reality, 1D periodic TFW ($Z=c_{\mathrm{TF}}=1, p=3$) **binds**: $E(a)$ reaches a unique zero-pressure equilibrium $a_{\mathrm{eq}} = 2.03247047$ ($D_{\mathrm{coh}} \approx 0.20673$, $E'' > 0$, $\kappa_{\mathrm{dim}} > 0$), enters tension ($P < 0$) for $a > a_{\mathrm{eq}}$, and crosses a spinodal inflection $a_{\mathrm{infl}} = 3.50798753$ above which $E'' < 0$ and $\kappa_{\mathrm{dim}} < 0$ (dimerization instability under excessive tension).
   - *Fix:* Implemented exact analytic Jacobians and damped positive-preserving Newton in both `solve_1d_cell` and `solve_dimer_supercell`; verified $\delta = 0$ supercell matches $2E_{\mathrm{cell}}$ to $3.4\times 10^{-16}\text{–}6.2\times 10^{-14}$; located $a_{\mathrm{eq}}$ and $a_{\mathrm{infl}}$; updated Group C tamper tests (`T13`–`T18`) to enforce exact regime signs.

3. **Theorem 3 & C++17 cross-check — wrong `zeta` scaling in `v_en_aa` (`scripts/prove_theorem_3.py`, `cpp/cross_check.cpp`):**
   - *Symptom:* Job `64190619` failed `optimize_h2` assertion against `-1.13907 Ha`; direct diagnostic printed `HLW (1.166, 1.406) = -1.402 Ha` (below the exact $\mathrm{H}_2$ ground state!).
   - *Root cause:* Both Python (`lines 130, 163`) and C++17 (`line 92`) wrote `v_en_aa = -zeta * zeta + v_ab_other`. For nuclear charge $Z = 1$, $\langle 1s_\zeta | -1/r_a | 1s_\zeta \rangle = -\zeta$, not $-\zeta^2$.
   - *Fix:* Corrected to `-zeta + v_ab_other` in both files. Result: `HLW = -1.13908299 Ha`, `Weinbaum = -1.14793712 Ha` (`virial = -2.293e-21`, $E/2 = -0.57396856 < -0.5\,\mathrm{Ha}$).

4. **Theorem 4 — `python-flint` `gamma_upper` argument order, `arb.__pow__(2)` on zero-straddling balls, and unbalanced Ewald cutoffs (`scripts/prove_theorem_4.py`):**
   - *Symptom:* Job `64191523` failed `self_duality` by `1.417668...` (`E(BCC, 1/2) = +232.85`); after fixing `gamma_upper`, `BCC` still depended on `alpha` and `sd_diff = 0.053`; job `64191707` passed all physics checks but hit conservative tail radius `fe_err = [2e-48 +/- 8.07e-49] < 1e-55`.
   - *Root cause (1):* `a.gamma() - a.gamma_lower(x)` passed order `a` as `self`, whereas `python-flint` defines `arb.gamma_lower(self, s)` / `arb.gamma_upper(self, s)` with `z` as `self`.
   - *Root cause (2):* For `BCC`/`FCC` vectors with cancelling coordinates (`h - h = [+/- 2.97e-81]`), `v[0] ** 2` returned `NaN` in `python-flint 0.9.0`, and `if float(x_arg) < 220.0:` silently dropped those vectors!
   - *Root cause (3):* `Rc = Gc = 7` left BCC tail radius at `2.49e-48`; `HCP_ideal` (`alpha=0.9`) and `Diamond` (`alpha=1.2`) had unbalanced real/reciprocal tails.
   - *Fix:* Switched to `x.gamma_upper(a)`, replaced `** 2` with `x * x` + explicit `is_finite()` assertions, and balanced cutoffs (`SC/BCC/FCC`: `Rc=Gc=8, alpha=1.0`; `HCP_ideal`: `Rc=Gc=10, alpha=0.56`; `Diamond`: `Rc=Gc=8, alpha=0.62`). Result: `sd_err = 0.000e+00`, `fe_err = 5.874e-61`, `arb_rad <= 4.93e-63` ($s=1/2,3/4,3$) and `<= 8.97e-59` ($s=7/2$).

5. **ISO C++17 cross-check accuracy (`cpp/cross_check.cpp`):**
   - *Symptom:* Job `64191871` failed `T1_B_rel_err = 2.30e-8 < 1e-8` due to `x_max = 40.0, steps = 20000`.
   - *Fix:* Increased to `x_max = 100.0, steps = 50000`. Result: `T1_B_rel_err = 4.22e-11` (`T3 K = 3.01e-16`, `T4 = 1.49e-16..1.07e-15`).

6. **3D Brezis–Lieb solver symmetry-plane double counting & boundary reflection (`cpp/tf_brezis_lieb.cpp`):**
   - *Symptom:* Job `64191871` gave `vol_check = 1.0094..1.0188` (`O(1/N)` excess) and `FCC` `gamma_stress = 1,200,114 > BCC = 1,176,633` (`ds_rel = 3.61%`), plus 40-iteration cap needed on finest grids.
   - *Root cause:* `vol_weight_sector` / `edge_weight_sector` gave weight `1` instead of exact $O_h$ orbit weight on diagonal/symmetry ties (`x=y`, `y=z`, `z=0`, WS planes); `sample_w_and_grad` snapped reflected corners to the nearest grid node.
   - *Fix:* Added exact `sector_weight`, `std::abs`-folded trilinear interpolation on reflected corners, and raised max Newton iterations to `40`. Result (job `64192073`): `vol_check` = `1.000000` (SC), `0.999268` (BCC), `1.000010` (FCC); `dual`, `stress`, and pairwise $r^{-7}$ all agree on `FCC < BCC < SC`; `FCC` `ds_rel` dropped from `3.61%` to `2.14%`; `36/36` tamper tests passed.

7. **Audit metadata note (`scripts/audit_literature.py`):**
   - Updated HLS (2009) manual citation page note from `PNG p. 28` to `PNG pp. 28-29` (Sec. 2.3 spans p. 28; Theorems 9–10 are on p. 29).

8. **Prior open submission check:**
   - Checked `OpenRSI-Foundation/physics-commons` (`--state all`) and identified distinct open partial result `#14426` (infinite recurrent local limits and $O(K^{2/3})$ finite-size excess energy bounds; currently `needs-info`). This work does not build on `#14426`.
