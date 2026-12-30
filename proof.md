# PC-586 Partial Result: Mathematical Proof and Numerical Certification

**Problem.** `PC-586` (`PC-000586`), *Ground-state crystallization of neutral Coulomb matter with movable nuclei* (Simon 1984; Simon 2000 `mp_arc 00-78` Problem 13; Hainzl–Lewin–Solovej 2009 Theorem 10; Blanc–Lewin 2015 Section 3.3; Lewin 2025 Open Problems 4–5).

**Status.** Strictly a **partial result**. The full 3D quantum crystallization conjecture — proving that minimizing configurations of $K$ movable infinitely massive nuclei of charge $Z$ and $KZ$ spin-$\frac{1}{2}$ electrons converge locally (as $K \to \infty$, up to rigid motions) to a nonempty 3D periodic crystal — remains **open**.

---

## Theorem 1: 3D Thomas–Fermi Scaling, Teller Obstruction, and Exact Spherical Brezis–Lieb Constant

**Implementation:** `scripts/prove_theorem_1.py` $\to$ `data/results_t1.json` (SymPy + 80-dps `python-flint` Arb).

### 1.1 Exact scaling and prefactors

For spin-$\frac{1}{2}$ electrons ($\hbar = m = e = 1$), the 3D Thomas–Fermi (TF) kinetic constant and Poisson coupling are derived symbolically:
$$c_{\mathrm{TF}} = \frac{3}{10}(3\pi^2)^{2/3}, \qquad \alpha = \left(\frac{3}{5c_{\mathrm{TF}}}\right)^{3/2} = \frac{2\sqrt{2}}{3\pi^2}, \qquad \kappa = 4\pi\alpha = \frac{8\sqrt{2}}{3\pi},$$
with Bohr-like length unit $b_1 = \frac{1}{2}\left(\frac{3\pi}{4}\right)^{2/3}$ satisfying the exact cancellation $\kappa^2 b_1^3 = 1$. The rescaled radial potential $\phi(x) = r\Phi(r)/Z$ ($x = r/b_1$) solves the Thomas–Fermi ODE
$$\phi''(x) = x^{-1/2}\phi(x)^{3/2}, \qquad \phi(0) = 1, \qquad \lim_{x\to\infty}\phi(x) = 0.$$
Near $x = 0$, setting $t = \sqrt{x}$ gives $t\phi_{tt} - \phi_t = 4t^2\phi^{3/2}$, generating the exact Baker fractional Frobenius series to $x^{10}$ ($t^{20}$):
$$\phi(x) = 1 - Bx + \frac{4}{3}x^{3/2} - \frac{2}{5}Bx^{5/2} + \frac{1}{3}x^3 + \frac{3}{70}B^2 x^{7/2} - \frac{2}{15}Bx^4 + \left(\frac{B^3}{252} + \frac{2}{27}\right)x^{9/2} + \frac{B^2}{175}x^5 + \cdots.$$
Linearizing around the exact singular Sommerfeld solution $\phi_0(x) = 144/x^3$ via $\phi = \phi_0(1 - \varepsilon x^{-\lambda})$ yields the exact indicial polynomial $\lambda^2 + 7\lambda - 6 = 0$, with positive root $\lambda = \frac{\sqrt{73}-7}{2} = 0.77200187265876558\ldots$ and growing-mode exponent $\mu = \lambda + 7 = \frac{7+\sqrt{73}}{2} = 7.77200187265876558\ldots$.

Certified 80-dps Arb shooting with convergence across $(x_{\mathrm{start}}, x_m, x_{\mathrm{end}}) \in \{(0.02, 4, 100), (0.01, 5, 160), (0.005, 6, 240)\}$ yields:
- $B = -\phi'(0) = 1.58807102261137531271866501\ldots$ (convergence diff $1.685\times 10^{-20}$),
- $a_{\mathrm{S}} = 13.2709738480277149067328751\ldots$ (convergence diff $3.519\times 10^{-11}$),
- $e_0 = \frac{3}{7}B/b_1 = 0.76874512421366167224690127\ldots\,\mathrm{Ha}$ (so $E_{\mathrm{TF}}(Z) = -e_0 Z^{7/3}\,\mathrm{Ha}$).

### 1.2 No-binding corollary (prior results credited)

Crediting Teller (1962), Lieb–Simon (1977), Brezis–Lieb (1979), Baxter (1980), and Lieb (1981): for any $K \ge 2$ movable nuclei of charge $Z$ and $KZ$ electrons in unconfined $\mathbb{R}^3$, the strict convexity/superadditivity $(a+b)^{3/2} > a^{3/2} + b^{3/2}$ ($a,b>0$) implies superposition is a supersolution of the TF PDE, yielding $\inf_{\mathbf{R}} E_{\mathrm{TF}}(\mathbf{R}; Z, KZ) = K E_{\mathrm{TF}}^{\mathrm{atom}}(Z)$, never attained at finite separations. Pure 3D TF therefore requires positive pressure/fixed volume, a binding correction (TFW/TFD), or dimension $d = 1$ (Blanc–Le Bris 2002) to exhibit a finite-density crystal.

### 1.3 Exact universal spherical Brezis–Lieb constant $\Gamma_{\mathrm{ball}}$

Rescaling the TF potential to the universal charge-independent Brezis–Lieb PDE $\Delta u = u^{3/2}$ with $u(\mathbf{y}) \sim 144/|\mathbf{y}|^4$ ($\mathbf{y}\to 0$) and $\partial_n u = 0$ on $\partial\mathcal{W}$ gives exact energy and Hadamard/Maxwell stress prefactors:
$$C_E = \frac{1}{4\pi\kappa^4} = \frac{81\pi^3}{65536}, \qquad C_S = \frac{1}{56\pi\kappa^4} = \frac{81\pi^3}{917504}.$$
For the unit-volume ball $B_{R_0}$, $R_0 = (3/(4\pi))^{1/3} = 0.6203504908994\ldots$, independent shooting of $u = u_0 + w$ (Hadamard stress integral) and evaluation of the strictly concave subtracted dual functional $\mathcal{J}_{\mathrm{ball}}[w]$ (with exact exterior tail $C_E c_{\mathrm{ext,ball}} = 516{,}465.805258136\ldots$ and analytic small-$r$ tail) agree to relative error $7.495\times 10^{-20}$:
- $\beta_{\mathrm{ball}} = 39.40440007880534\ldots$,
- $\Gamma_{\mathrm{ball}}^{\mathrm{stress}} = 1{,}089{,}785.83564043828451\ldots$,
- $\Gamma_{\mathrm{ball}}^{\mathrm{dual}} = 1{,}089{,}785.83564043828460\ldots$ (convergence diff $5.350\times 10^{-28}$).

**Finite-$X$ cell energy cross-check.** Shooting the finite-radius Neumann cell $\phi'(X) = \phi(X)/X$ with the exact degree-20 Baker integral of $x^{-1/2}\phi(x)^{5/2}dx = 2\phi(t^2)^{5/2}dt$ near $x = 0$, we verify the exact Pohozaev–virial identity
$$\int_0^X x^{-1/2}\phi(x)^{5/2}\,dx = \frac{5}{7}B_X + \frac{4}{7}X^{1/2}\phi(X)^{5/2}$$
to $<10^{-20}$ at every $X$, giving $\Gamma_{\mathrm{eff}}(X)/\Gamma_{\mathrm{ball}} = 0.054948$ ($X=15$), $0.161198$ ($X=30$), $0.326680$ ($X=60$), and $0.509688$ ($X=120$), monotonically approaching $1$ from below.

---

## Theorem 2: 1D Periodic Thomas–Fermi–von Weizsäcker (TFW) Benchmark

**Implementation:** `scripts/prove_theorem_2.py` $\to$ `data/results_t2.json`. Credits Blanc & Le Bris (2002, *Nonlinear Anal.* 48, 791–803), Baxter (1963), Kunz (1974), Brascamp–Lieb (1975), and Jansen–Jung (2014).

On the 1D periodic neutral cell $[-a/2, a/2]$ with $Z = c_{\mathrm{TF}} = 1$, fermionic exponent $p = 3$ ($\rho^3 = u^6$), and energy
$$E(a) = 2\int_0^{a/2}\left[(u')^2 + \frac{c_{\mathrm{TF}}}{p}u^{2p} + \frac{1}{4}(V')^2\right]dx, \qquad 2\int_0^{a/2} u^2\,dx = Z, \qquad -V'' = 2(Z\delta_0 - u^2),$$
SymPy verifies that the Beltrami Hamiltonian $H = (u')^2 - \frac{c_{\mathrm{TF}}}{p}u^{2p} + (V_{\mathrm{rev}}+\mu)u^2 - \frac{1}{4}(V')^2$ satisfies $dH/dx \equiv 0$ on shell, yielding the exact cell pressure
$$P(a) = -\frac{dE}{da} = H(a/2) = \mu\, u(a/2)^2 - \frac{c_{\mathrm{TF}}}{p} u(a/2)^{2p}.$$

Using a conservative cell-centered finite-volume discretization with **exact analytic Jacobians** and damped Newton (ensuring $u > 0$, $\max|r| \le 5.2\times 10^{-13}$):
- **Unique zero-pressure crystal equilibrium:** $a_{\mathrm{eq}} = 2.03247047$, $E_{\min} = 0.24804503$ (vs isolated-atom estimate $E(20) = 0.45477273$, cohesive binding $D_{\mathrm{coh}} = 0.20672769$), $P_{\mathrm{Beltrami}}(a_{\mathrm{eq}}) = -2.89\times 10^{-14}$, $E''(a_{\mathrm{eq}}) = 0.111561 > 0$.
- **Tensile spinodal inflection:** $a_{\mathrm{infl}} = 3.50798753$, $P_{\min} = -0.04987938$.
- **Beltrami vs centered FD pressure ($da = 10^{-3}$, $N=300$):**

| $a$ | Regime | $E(a)$ | $P_{\mathrm{Beltrami}}$ | $P_{\mathrm{FD}}$ | Rel. err | $E''(a)$ | $\kappa_{\mathrm{dim}}$ |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5 | compression | 0.27254383 | +0.1158042 | +0.1158030 | $1.04\times 10^{-5}$ | +0.391886 | +2.227703 (stable) |
| 2.0 | compression | 0.24810517 | +0.0037500 | +0.0037487 | $3.54\times 10^{-4}$ | +0.119524 | +1.319179 (stable) |
| 3.0 | tension (convex) | 0.27777558 | $-0.0467574$ | $-0.0467588$ | $2.84\times 10^{-5}$ | +0.013871 | +0.339700 (stable) |
| 4.0 | tension (spinodal) | 0.32683128 | $-0.0479772$ | $-0.0479785$ | $2.69\times 10^{-5}$ | $-0.007005$ | $-0.019343$ (unstable) |
| 6.0 | tension (spinodal) | 0.40184203 | $-0.0259752$ | $-0.0259766$ | $5.18\times 10^{-5}$ | $-0.010901$ | — |

The $\delta = 0$ dimer supercell ($M = 240$) reproduces $2E_{\mathrm{cell}}(a)$ ($N = 120$) to $3.4\times 10^{-16}\text{–}6.2\times 10^{-14}$. Above $a_{\mathrm{infl}}$, the fixed-density 1D chain exhibits the expected tensile spinodal dimerization instability ($\kappa_{\mathrm{dim}} < 0$), confirming why Blanc–Le Bris crystallization holds at finite equilibrium/compressed density while failing under overstretched tension. In 3D, Voronoi boundaries carry nonzero tangential electric fields $\nabla_\perp\Phi \neq 0$, destroying the exact neutral-cell decomposition and introducing non-convex lattice competition.

---

## Theorem 3: 3D Quantum Born–Oppenheimer Bounds, $\mathrm{H}_2$ Binding, He, London $C_6$, and Stability of Matter

**Implementation:** `scripts/prove_theorem_3.py` $\to$ `data/results_t3.json`.

- **Virial & polarizability (SymPy):** Exact dilation identity $2T + V_{en} + V_{ee} + V_{nn} = 0$, and exact Dalgarno–Lewis solution $\psi_1 = -z(1 + r/2)\psi_0$ yielding $\alpha_{\mathrm{H}} = 9/2$.
- **Certified $\mathrm{H}_2$ binding ($Z = 1, K = 2$, 80-dps Arb with exact Sugiura integrals):**
  - Heitler–London ($\zeta = 1, R = 1.64$): $E = -1.1159695939\,\mathrm{Ha}$.
  - Wang optimized ($\zeta = 1.16612841, R = 1.41398553\,a_0$): $E = -1.1390829943\,\mathrm{Ha}$.
  - Weinbaum optimized ($\zeta = 1.19378469, R = 1.43042401\,a_0$): $E = -1.1479371155\,\mathrm{Ha}$, $E/2 = -0.5739685577\,\mathrm{Ha} < -0.5\,\mathrm{Ha}$, $D_e = 0.1479371155\,\mathrm{Ha}$, $c_{\mathrm{ion}}/c_{\mathrm{cov}} = 0.264476$, virial residual $-2.293\times 10^{-21}$.
  - Reference exchange integral $K(\zeta=1, R=2) = 0.18415645713222624874$ (agrees with independent C++17 to $3.01\times 10^{-16}$).
- **He 3-term Hylleraas benchmark ($Z=2$):** Exact 1-term $-729/256 = -2.84765625\,\mathrm{Ha}$; 3-term optimal $k = 3.63213535$, $E = -2.9024320290\,\mathrm{Ha}$, virial $-4.441\times 10^{-10}$.
- **London dispersion $C_6(\mathrm{H},\mathrm{H})$:** Exact Casimir–Polder spectral sum $C_6 = \frac{3}{2}\sum_{m,n} g_m g_n/(\omega_m + \omega_n)$ in a rational $L=1$ basis ($M=6,10,14$ at 50-dps mpmath) satisfies $\alpha_0 = 4.5$ and TRK sum rule $1.0$ identically, converging to $C_6(\mathrm{H},\mathrm{H}) = 6.4990267054\,\mathrm{Ha}\,a_0^6$.
- **Explicit Young-optimized stability-of-matter lower bound:** Combining $T[\Psi] \ge \lambda c_{\mathrm{TF}}\int\rho^{5/3}$, Lieb–Oxford (1981) $C_{\mathrm{LO}} = 1.68$, and Teller's (1962) no-binding lower bound $E_{\mathrm{TF}}(\mathbf{R};Z,KZ) \ge -K e_0 Z^{7/3}$ gives the closed-form lower bound
  $$e_{\mathrm{BO}}(Z) \ge -\frac{1}{\lambda}\left(\sqrt{e_0}\,Z^{7/6} + \frac{C_{\mathrm{LO}}}{2\sqrt{c_{\mathrm{TF}}}}\,Z^{1/2}\right)^2,$$
  evaluated for both the proved FHJN (2021) constant $\lambda_{\mathrm{FHJN}} = 1.456^{-2/3} = 0.77844109$ and the conjectured semiclassical $\lambda = 1$ at $Z \in \{1,2,6,10,26,79,118\}$ (e.g., $Z=1$: $-2.4199\,\mathrm{Ha}$ proved, $-1.8838\,\mathrm{Ha}$ semiclassical).

---

## Theorem 4: Certified 3D Epstein Zeta / Madelung Atlas

**Implementation:** `scripts/prove_theorem_4.py` $\to$ `data/results_t4.json` (80-dps Arb with `x.gamma_upper(s)`, pure multiplication `x*x` to avoid zero-straddling `arb.__pow__(2)` `NaN`, and explicit `is_finite()` checks). Explicitly credits Sarnak–Strömbergsson (2006), Luo–Wei (`arXiv:2609.17356v1`, 15 Sep 2026), and late-2026 completions for global Bravais lattice optimality.

Using balanced Ewald cutoffs (`SC/BCC/FCC`: $R_c=G_c=8, \alpha=1.0$, tail $\le 4.94\times 10^{-70}$; `HCP_ideal`: $R_c=G_c=10, \alpha=0.56$, tail $\le 4.49\times 10^{-69}$; `Diamond`: $R_c=G_c=8, \alpha=0.62$, tail $\le 3.81\times 10^{-71}$), certified Arb ball radii are $\le 4.93\times 10^{-63}$ for $s = 1/2, 3/4, 3$ and $\le 8.97\times 10^{-59}$ for $s = 7/2$.

- **Coulomb ordering ($2s = 1$):** `BCC < FCC < HCP_ideal < SC < Diamond`
  - $\alpha_{\mathrm{BCC}} = 1.79185851136353\,\mathrm{Ry}/r_s$, $\alpha_{\mathrm{FCC}} = 1.79174723039022\,\mathrm{Ry}/r_s$, relative gap $6.210366\times 10^{-5}$.
- **Brezis–Lieb pairwise ordering ($2s = 7$):** `FCC < HCP_ideal < BCC < SC < Diamond`
  - $E(\mathrm{FCC}, 7/2) = 5.9509306889$, $E(\mathrm{HCP}_{\mathrm{ideal}}, 7/2) = 5.9513579084$, $E(\mathrm{BCC}, 7/2) = 6.0035935311$, $E(\mathrm{SC}, 7/2) = 7.4670577809$.
- **Exact dualities & functional equation:**
  - $|E(\mathrm{BCC}, 3/4) - E(\mathrm{FCC}, 3/4)| = 0.000\times 10^0$ (`E = -4.92060161687771...`).
  - $|\Theta(1, L_{\mathrm{B}}) - \Theta(1, L_{\mathrm{F}})| = 2.783\times 10^{-79}$ (`1.23153626618414785686...`).
  - $|\pi^{-1/2}\Gamma(1/2)E(\mathrm{BCC}, 1/2) - \pi^{-1}\Gamma(1)E(\mathrm{FCC}, 1)| = 5.874\times 10^{-61}$.

---

## Universal 3D Brezis–Lieb Nonlinear PDE Solver & ISO C++17 Cross-Check

**Implementations:** `cpp/tf_brezis_lieb.cpp` $\to$ `data/brezis_lieb_3d.json`, `cpp/cross_check.cpp` $\to$ `data/cpp_cross_check.json`, validated by `scripts/check_cross_check.py` $\to$ `data/results_cross_check.json`. Both compile with **zero warnings** under `g++ -std=c++17 -O2 -Wall -Wextra -Werror`.

- **Cross-check vs Arb:** `T1 B` rel err $4.22\times 10^{-11}$, `T1 e0` rel err $4.22\times 10^{-11}$, `T3 K(1,2)` rel err $3.01\times 10^{-16}$, `T4` Ewald rel err $1.49\times 10^{-16}\text{–}1.07\times 10^{-15}$.
- **1D spherical benchmark ($N = 800$):** $\Gamma_{\mathrm{ball}}^{\mathrm{dual}} = 1{,}089{,}783.39$ (rel $2.25\times 10^{-6}$), $\Gamma_{\mathrm{ball}}^{\mathrm{stress}} = 1{,}089{,}779.44$ (rel $5.87\times 10^{-6}$).
- **2D axisymmetric diatom ($N_t=80, N_\theta=60, t_{\max}=4.5$):** $\Gamma_2 = 513{,}131.74$ (refinement drift $1.02\times 10^{-3}$, far-field tail fraction $1.56\times 10^{-13}$).
- **3D periodic Bravais lattices ($N = 40$, exact $O_h$-weighted 1/48th octahedral sector):**

| Lattice | `vol_check` | $\Gamma_{\mathrm{dual}}$ | $\Gamma_{\mathrm{stress}}$ | Dual/stress rel | $\frac{1}{2}\Gamma_2 E(L,7/2)$ | $\eta_L$ (dual) | $\Gamma_{\mathrm{dual}}/\Gamma_{\mathrm{ball}}$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FCC | 1.000010 | 1,167,015.35 | 1,191,949.40 | $2.14\times 10^{-2}$ | 1,526,805.70 | 0.76435 | 1.07087 |
| BCC | 0.999268 | 1,189,079.90 | 1,196,795.14 | $6.49\times 10^{-3}$ | 1,540,317.19 | 0.77197 | 1.09111 |
| SC  | 1.000000 | 1,584,531.57 | 1,597,039.38 | $7.89\times 10^{-3}$ | 1,915,792.16 | 0.82709 | 1.45398 |

All three evaluations (`dual`, `stress`, pairwise $r^{-7}$) yield `FCC < BCC < SC`, all strictly exceed $\Gamma_{\mathrm{ball}}$, and many-body TF screening reduces the lattice repulsion coefficient by $17.3\%$ (SC), $22.8\%$ (BCC), and $23.6\%$ (FCC) relative to pairwise summation. **Caveat:** at $N = 40$, the residual dual-vs-stress gap on FCC is $2.14\%$ (with $h = 0.0198$ vs SC $h = 0.0125$; last-refinement dual drift $0.46\%$), so finer meshes or unstructured FEM would be needed to tighten the numerical FCC-vs-BCC margin further.

---

## Dynamic Primary-Source Audit & Open Boundary

`scripts/audit_literature.py` $\to$ `data/audit_report.json` runs `10` dynamic `checked_by_calculation` checks (zero hardcoded `verified`/`confirmed` booleans) and lists `29` `manual_reading_only` citations (including all 4 card sources and Crossref-verified classic DOIs). Exactly `1` entry (`AUD-07`) is programmatically flagged: `arXiv:2612.26837v1` (Pescia et al., 16 Dec 2026) appeared `11` days after PC-586's `2026-12-05` check date; it studies 3D jellium ($r_s^* = 100 \pm 2$, up to $N = 226$) rather than movable nuclei, so **PC-586 remains open**.
