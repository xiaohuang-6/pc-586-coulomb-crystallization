# PC-586 Partial Result: Mathematical Proof and Numerical Verification

**Problem.** `PC-586` (`PC-000586`), *Ground-state crystallization of neutral Coulomb matter with movable nuclei* (Simon 1984; Simon 2000 `mp_arc 00-78` Problem 13; Hainzl–Lewin–Solovej 2009 Theorem 10; Blanc–Lewin 2015 Section 3.3; Lewin 2025 Open Problems 4–5).

**Status.** Strictly a **partial result**. The full 3D quantum crystallization conjecture — proving that minimizing configurations of $K$ movable infinitely massive nuclei of charge $Z$ and $KZ$ spin-$\frac{1}{2}$ electrons converge locally (as $K \to \infty$, up to rigid motions) to a nonempty 3D periodic crystal — remains **open**.

**Epistemic note on error enclosures.** This document distinguishes strictly between (a) *symbolic exact identities* proved algebraically in SymPy, (b) *rigorous Arb interval enclosures* with proved analytic truncation bounds (Theorem 4 Ewald/theta sums only), and (c) *high-precision numerical estimates* reported with grid/cutoff refinement differences rather than rigorous ODE/PDE/integral enclosures (Theorems 1, 2, 3 numerical values, and the C++17 Brezis–Lieb PDE solver).

---

## Theorem 1: 3D Thomas–Fermi Scaling, Teller Obstruction, and Spherical Brezis–Lieb Constant

**Implementation:** `scripts/prove_theorem_1.py` $\to$ `data/results_t1.json` (SymPy symbolic derivations + 120-dps/80-dps `python-flint` Arb floating-ball shooting).

### 1.1 Exact scaling and prefactors (symbolic)

For spin-$\frac{1}{2}$ electrons ($\hbar = m = e = 1$), the 3D Thomas–Fermi (TF) kinetic constant and Poisson coupling are derived symbolically:
$$c_{\mathrm{TF}} = \frac{3}{10}(3\pi^2)^{2/3}, \qquad \alpha = \left(\frac{3}{5c_{\mathrm{TF}}}\right)^{3/2} = \frac{2\sqrt{2}}{3\pi^2}, \qquad \kappa = 4\pi\alpha = \frac{8\sqrt{2}}{3\pi},$$
with Bohr-like length unit $b_1 = \frac{1}{2}\left(\frac{3\pi}{4}\right)^{2/3}$ satisfying the exact cancellation $\kappa^2 b_1^3 = 1$. The rescaled radial potential $\phi(x) = r\Phi(r)/Z$ ($x = r/b_1$) solves the Thomas–Fermi ODE
$$\phi''(x) = x^{-1/2}\phi(x)^{3/2}, \qquad \phi(0) = 1, \qquad \lim_{x\to\infty}\phi(x) = 0.$$
Near $x = 0$, setting $t = \sqrt{x}$ gives $t\phi_{tt} - \phi_t = 4t^2\phi^{3/2}$, generating the exact Baker fractional Frobenius series to $x^{10}$ ($t^{20}$) in SymPy (and $t^{40} = x^{20}$ in 120-dps Arb shooting):
$$\phi(x) = 1 - Bx + \frac{4}{3}x^{3/2} - \frac{2}{5}Bx^{5/2} + \frac{1}{3}x^3 + \frac{3}{70}B^2 x^{7/2} - \frac{2}{15}Bx^4 + \left(\frac{B^3}{252} + \frac{2}{27}\right)x^{9/2} + \frac{B^2}{175}x^5 + \cdots.$$
Linearizing around the exact singular Sommerfeld solution $\phi_0(x) = 144/x^3$ via $\phi = \phi_0(1 - \varepsilon x^{-\lambda})$ yields the exact indicial polynomial $\lambda^2 + 7\lambda - 6 = 0$, with positive root $\lambda = \frac{\sqrt{73}-7}{2} = 0.77200187265876558393582416311985\ldots$ and growing-mode exponent $\mu = \lambda + 7 = \frac{7+\sqrt{73}}{2} = 7.77200187265876558393582416312\ldots$.

High-precision 120-dps Arb shooting ($K_{\mathrm{som}} = 32$ Sommerfeld terms, $N_{\mathrm{bak}} = 40$ Baker terms up to $x^{20}$, matching residuals $\le 7.8\times 10^{-76}$ across $(x_{\mathrm{start}}, x_m, x_{\mathrm{end}}) \in \{(0.005, 5, 400), (0.0025, 6, 700), (0.001, 7, 1100)\}$; numerical refinement differences only, not a rigorous ODE interval enclosure) yields:
- $B = -\phi'(0) = 1.58807102261137531271868450942395010945274662\ldots$ (finest two grids diff $7.545\times 10^{-50}$),
- $a_{\mathrm{S}} = 13.2709738480269351535316838537621484374934787\ldots$ (finest two grids diff $1.953\times 10^{-49}$),
- $e_0 = \frac{3}{7}B/b_1 = 0.768745124213661672246910710013288505894695828\ldots\,\mathrm{Ha}$ (so $E_{\mathrm{TF}}(Z) = -e_0 Z^{7/3}\,\mathrm{Ha}$).

### 1.2 No-binding corollary (prior results credited)

Crediting Teller (1962), Lieb–Simon (1977), Brezis–Lieb (1979), Baxter (1980), and Lieb (1981): for any $K \ge 2$ movable nuclei of charge $Z$ and $KZ$ electrons in unconfined $\mathbb{R}^3$, the strict convexity/superadditivity $(a+b)^{3/2} > a^{3/2} + b^{3/2}$ ($a,b>0$) implies superposition is a supersolution of the TF PDE, yielding $\inf_{\mathbf{R}} E_{\mathrm{TF}}(\mathbf{R}; Z, KZ) = K E_{\mathrm{TF}}^{\mathrm{atom}}(Z)$, never attained at finite separations. Pure 3D TF therefore requires positive pressure/fixed volume, a binding correction (TFW/TFD), or dimension $d = 1$ (Blanc–Le Bris 2002) to exhibit a finite-density crystal.

### 1.3 Universal spherical Brezis–Lieb constant $\Gamma_{\mathrm{ball}}$

Rescaling the TF potential to the universal charge-independent Brezis–Lieb PDE $\Delta u = u^{3/2}$ with $u(\mathbf{y}) \sim 144/|\mathbf{y}|^4$ ($\mathbf{y}\to 0$) and $\partial_n u = 0$ on $\partial\mathcal{W}$ gives exact symbolic energy and Hadamard/Maxwell stress prefactors:
$$C_E = \frac{1}{4\pi\kappa^4} = \frac{81\pi^3}{65536}, \qquad C_S = \frac{1}{56\pi\kappa^4} = \frac{81\pi^3}{917504}.$$
For the unit-volume ball $B_{R_0}$, $R_0 = (3/(4\pi))^{1/3} = 0.62035049089940001667\ldots$, two independent 80-dps Arb evaluations — shooting of $u = u_0 + w$ (Hadamard stress integral) and the strictly concave subtracted dual functional $\mathcal{J}_{\mathrm{ball}}[w]$ (with exact exterior tail $C_E c_{\mathrm{ext,ball}} = 516{,}465.80525813600117\ldots$ and analytic small-$r$ tail) — agree to relative difference $7.495\times 10^{-20}$ (numerical shooting/quadrature; not a rigorous ODE interval enclosure):
- $\beta_{\mathrm{ball}} = 39.404400078805340323\ldots$,
- $\Gamma_{\mathrm{ball}}^{\mathrm{stress}} = 1{,}089{,}785.8356404382845\ldots$,
- $\Gamma_{\mathrm{ball}}^{\mathrm{dual}} = 1{,}089{,}785.8356404382846\ldots$ (convergence diff $5.350\times 10^{-28}$).

**Finite-$X$ cell energy cross-check.** Shooting the finite-radius Neumann cell $\phi'(X) = \phi(X)/X$ with the exact degree-20 Baker integral of $x^{-1/2}\phi(x)^{5/2}dx = 2\phi(t^2)^{5/2}dt$ near $x = 0$, the Pohozaev–virial identity
$$\int_0^X x^{-1/2}\phi(x)^{5/2}\,dx = \frac{5}{7}B_X + \frac{4}{7}X^{1/2}\phi(X)^{5/2}$$
holds to $1.761\times 10^{-23}$ at every $X$, giving $\Gamma_{\mathrm{eff}}(X)/\Gamma_{\mathrm{ball}} = 0.054948$ ($X=15$), $0.161198$ ($X=30$), $0.326680$ ($X=60$), and $0.509688$ ($X=120$), monotonically approaching $1$ from below.

---

## Theorem 2: 1D Periodic Thomas–Fermi–von Weizsäcker (TFW) Benchmark

**Implementation:** `scripts/prove_theorem_2.py` $\to$ `data/results_t2.json`. Credits Blanc & Le Bris (2002, *Nonlinear Anal.* 48, 791–803), Baxter (1963), Kunz (1974), Brascamp–Lieb (1975), and Jansen–Jung (2014).

On the 1D periodic neutral cell $[-a/2, a/2]$ with $Z = c_{\mathrm{TF}} = 1$, fermionic exponent $p = 3$ ($\rho^3 = u^6$), and energy
$$E(a) = 2\int_0^{a/2}\left[(u')^2 + \frac{c_{\mathrm{TF}}}{p}u^{2p} + \frac{1}{4}(V')^2\right]dx, \qquad 2\int_0^{a/2} u^2\,dx = Z, \qquad -V'' = 2(Z\delta_0 - u^2),$$
SymPy verifies that the Beltrami Hamiltonian $H = (u')^2 - \frac{c_{\mathrm{TF}}}{p}u^{2p} + (V_{\mathrm{rev}}+\mu)u^2 - \frac{1}{4}(V')^2$ satisfies $dH/dx \equiv 0$ on shell, yielding the exact cell pressure
$$P(a) = -\frac{dE}{da} = H(a/2) = \mu\, u(a/2)^2 - \frac{c_{\mathrm{TF}}}{p} u(a/2)^{2p}.$$

Using a conservative cell-centered finite-volume discretization with **exact analytic Jacobians** and damped positive-preserving Newton (`max|r| <= 5.25e-13`; float64 bisection, not a rigorous interval enclosure or global uniqueness proof):
- **Observed single zero-pressure equilibrium on the scanned interval $a \in [1.0, 12.0]$:** $a_{\mathrm{eq}} = 2.032470$ (`N=200`: $2.032481$, `N=300`: $2.032470$, `N=600`: $2.032464$; drift `300 vs 600` $= 6.05\times 10^{-6}$), $E_{\min} = 0.24804503$ (vs isolated-atom estimate $E(20) = 0.45477273$, cohesive binding $D_{\mathrm{coh}} = 0.20672769$), $P_{\mathrm{Beltrami}}(a_{\mathrm{eq}}) = -2.89\times 10^{-14}$, $E''(a_{\mathrm{eq}}) = 0.111561 > 0$.
- **Tensile spinodal inflection on $[3.1, 4.0]$:** $a_{\mathrm{infl}} = 3.507988$ (`N=600`: $3.507982$; drift $= 5.08\times 10^{-6}$), $P_{\min} = -0.04987938$.
- **Beltrami vs centered FD pressure ($da = 10^{-3}$, $N=300$):**

| $a$ | Regime | $E(a)$ | $P_{\mathrm{Beltrami}}$ | $P_{\mathrm{FD}}$ | Rel. err | $E''(a)$ | $\kappa_{\mathrm{dim}}$ |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5 | compression | 0.27254383 | +0.1158042 | +0.1158030 | $1.04\times 10^{-5}$ | +0.391886 | +2.227703 (stable) |
| 2.0 | compression | 0.24810517 | +0.0037500 | +0.0037487 | $3.54\times 10^{-4}$ | +0.119524 | +1.319179 (stable) |
| 3.0 | tension (convex) | 0.27777558 | $-0.0467574$ | $-0.0467588$ | $2.84\times 10^{-5}$ | +0.013871 | +0.339700 (stable) |
| 4.0 | tension (spinodal) | 0.32683128 | $-0.0479772$ | $-0.0479785$ | $2.69\times 10^{-5}$ | $-0.007005$ | $-0.019343$ (unstable) |
| 6.0 | tension (spinodal) | 0.40184203 | $-0.0259752$ | $-0.0259766$ | $5.18\times 10^{-5}$ | $-0.010901$ | — |

The $\delta = 0$ dimer supercell ($M = 240$) reproduces $2E_{\mathrm{cell}}(a)$ ($N = 120$) to $3.4\times 10^{-16}\text{–}6.2\times 10^{-14}$. Above $a_{\mathrm{infl}}$, the fixed-density 1D chain exhibits a tensile spinodal dimerization instability ($\kappa_{\mathrm{dim}} < 0$), matching the physical picture that Blanc–Le Bris crystallization holds at finite equilibrium/compressed density while breaking down under overstretched tension. In 3D, Voronoi boundaries carry nonzero tangential electric fields $\nabla_\perp\Phi \neq 0$, destroying the exact neutral-cell decomposition and introducing non-convex lattice competition.

---

## Theorem 3: 3D Quantum Born–Oppenheimer Bounds, $\mathrm{H}_2$ Variational Upper Bound, He, London $C_6$, and Stability of Matter

**Implementation:** `scripts/prove_theorem_3.py` $\to$ `data/results_t3.json`.

- **Virial & polarizability (symbolic, SymPy):** Exact dilation identity $2T + V_{en} + V_{ee} + V_{nn} = 0$, and exact Dalgarno–Lewis solution $\psi_1 = -z(1 + r/2)\psi_0$ yielding $\alpha_{\mathrm{H}} = 9/2$.
- **$\mathrm{H}_2$ variational upper bound ($Z = 1, K = 2$, 80-dps Arb arithmetic with 75-dps `mpmath` `ei`; no interval enclosure):**
  - Heitler–London ($\zeta = 1, R = 1.64$): $E = -1.1159695939\,\mathrm{Ha}$.
  - Wang optimized ($\zeta = 1.16612841, R = 1.41398553\,a_0$): $E = -1.1390829943\,\mathrm{Ha}$.
  - Weinbaum optimized ($\zeta = 1.19378469, R = 1.43042401\,a_0$): $E = -1.1479371155\,\mathrm{Ha}$, $E/2 = -0.5739685577\,\mathrm{Ha} < -0.5\,\mathrm{Ha}$, $D_e = 0.1479371155\,\mathrm{Ha}$, $c_{\mathrm{ion}}/c_{\mathrm{cov}} = 0.264476$, virial residual $-2.293\times 10^{-21}$.
  - Reference exchange integral $K(\zeta=1, R=2) = 0.18415645713222624874$ (agrees with independent C++17 to $3.01\times 10^{-16}$).
- **He 3-term Hylleraas benchmark ($Z=2$):** Exact 1-term $-729/256 = -2.84765625\,\mathrm{Ha}$; 3-term optimal $k = 3.63213535$, $E = -2.9024320290\,\mathrm{Ha}$, virial $-4.441\times 10^{-10}$.
- **London dispersion $C_6(\mathrm{H},\mathrm{H})$ (basis convergence, no rigorous enclosure):** Exact Casimir–Polder spectral sum $C_6 = \frac{3}{2}\sum_{m,n} g_m g_n/(\omega_m + \omega_n)$ in a rational $L=1$ basis ($M=6,10,14$ at 50-dps `mpmath`) satisfies $\alpha_0 = 4.5$ and TRK sum rule $1.0$, converging to $C_6(\mathrm{H},\mathrm{H}) = 6.4990267054\,\mathrm{Ha}\,a_0^6$.
- **Explicit Young-optimized stability-of-matter lower bound:** Combining $T[\Psi] \ge \lambda c_{\mathrm{TF}}\int\rho^{5/3}$, Lieb–Oxford (1981) $C_{\mathrm{LO}} = 1.68$, and Teller's (1962) no-binding lower bound $E_{\mathrm{TF}}(\mathbf{R};Z,KZ) \ge -K e_0 Z^{7/3}$ gives the closed-form lower bound
  $$e_{\mathrm{BO}}(Z) \ge -\frac{1}{\lambda}\left(\sqrt{e_0}\,Z^{7/6} + \frac{C_{\mathrm{LO}}}{2\sqrt{c_{\mathrm{TF}}}}\,Z^{1/2}\right)^2,$$
  evaluated for both the proved FHJN (2021) constant $\lambda_{\mathrm{FHJN}} = 1.456^{-2/3} = 0.77844109$ and the conjectured semiclassical $\lambda = 1$ at $Z \in \{1,2,6,10,26,79,118\}$ (e.g., $Z=1$: $-2.4199\,\mathrm{Ha}$ proved, $-1.8838\,\mathrm{Ha}$ semiclassical).

---

## Theorem 4: Rigorous Arb-Enclosed 3D Epstein Zeta / Madelung Atlas

**Implementation:** `scripts/prove_theorem_4.py` $\to$ `data/results_t4.json` (80-dps Arb with `x.gamma_upper(s)`, pure multiplication `x*x` to avoid zero-straddling `arb.__pow__(2)` `NaN`, and explicit `is_finite()` checks). Explicitly credits Sarnak–Strömbergsson (2006), Luo–Wei (`arXiv:2609.17356v1`, 15 Sep 2026), and late-2026 completions for global Bravais lattice optimality.

**Rigorous analytic tail enclosure.** For every lattice basis $B$ with Gram matrix $G = B^\top B$, we bound $\lambda_{\min}(G) \ge 1/\|G^{-1}\|_F$ (conservative lower endpoint of the Arb ball), shell count $(2k+1)^3 - (2k-1)^3 \le 26k^2$, incomplete gamma tail $\Gamma(a, x) \le 2x^{a-1}e^{-x}$ for $x \ge \max(1, 2(a-1))$, geometric shell ratio $\le 1/2$, and explicit `exp(-220)` bounds for any terms skipped inside the box with argument $\ge 220$. Cutoffs (`SC`: $R_c=G_c=9, \alpha=1.0$; `BCC`: $R_c=11, G_c=10, \alpha=1.0$; `FCC`: $R_c=10, G_c=11, \alpha=1.0$; `HCP_ideal`: $R_c=13, G_c=10, \alpha=0.56$; `Diamond`: $R_c=G_c=11, \alpha=0.62$) produce rigorous Arb ball radii $\le 1.52\times 10^{-68}$ for $s = 1/2, 3/4, 3$ and $\le 8.97\times 10^{-59}$ for $s = 7/2$.

- **Coulomb ordering ($2s = 1$):** `BCC < FCC < HCP_ideal < SC < Diamond`
  - $\alpha_{\mathrm{BCC}} = 1.79185851136353\,\mathrm{Ry}/r_s$, $\alpha_{\mathrm{FCC}} = 1.79174723039022\,\mathrm{Ry}/r_s$, relative gap $6.210366\times 10^{-5}$.
- **Brezis–Lieb pairwise ordering ($2s = 7$):** `FCC < HCP_ideal < BCC < SC < Diamond`
  - $E(\mathrm{FCC}, 7/2) = 5.9509306889$, $E(\mathrm{HCP}_{\mathrm{ideal}}, 7/2) = 5.9513579084$, $E(\mathrm{BCC}, 7/2) = 6.0035935311$, $E(\mathrm{SC}, 7/2) = 7.4670577809$.
- **Exact dualities & functional equation (rigorous Arb ball upper endpoints):**
  - $|E(\mathrm{BCC}, 3/4) - E(\mathrm{FCC}, 3/4)| \le 2.092\times 10^{-81}$ (`E = -4.92060161687771...`).
  - $|\Theta(1, L_{\mathrm{B}}) - \Theta(1, L_{\mathrm{F}})| \le 2.337\times 10^{-70}$ (`1.23153626618414785686...`).
  - $|\pi^{-1/2}\Gamma(1/2)E(\mathrm{BCC}, 1/2) - \pi^{-1}\Gamma(1)E(\mathrm{FCC}, 1)| \le 5.874\times 10^{-61}$.

---

## Universal 3D Brezis–Lieb Nonlinear PDE Solver & ISO C++17 Cross-Check

**Implementations:** `cpp/tf_brezis_lieb.cpp` $\to$ `data/brezis_lieb_3d.json`, `cpp/cross_check.cpp` $\to$ `data/cpp_cross_check.json`, validated by `scripts/check_cross_check.py` $\to$ `data/results_cross_check.json`. Both compile with **zero warnings** under `g++ -std=c++17 -O2 -Wall -Wextra -Werror`.

- **Cross-check vs Arb:** `T1 B` rel err $4.22\times 10^{-11}$, `T1 e0` rel err $4.22\times 10^{-11}$, `T3 K(1,2)` rel err $3.01\times 10^{-16}$, `T4` Ewald rel err $1.49\times 10^{-16}\text{–}1.07\times 10^{-15}$.
- **1D spherical benchmark ($N = 800$):** $\Gamma_{\mathrm{ball}}^{\mathrm{dual}} = 1{,}089{,}783.39$ (rel $2.25\times 10^{-6}$), $\Gamma_{\mathrm{ball}}^{\mathrm{stress}} = 1{,}089{,}779.44$ (rel $5.87\times 10^{-6}$).
- **2D axisymmetric diatom ($N_t=80, N_\theta=60, t_{\max}=4.5$):** $\Gamma_2 = 513{,}131.74$ (refinement drift $1.02\times 10^{-3}$, far-field tail fraction $1.56\times 10^{-13}$).
- **3D periodic Bravais lattices — convergent 8-mesh study ($N = 16..80$, exact $O_h$-weighted 1/48th sector):**
  Two discretization bugs flagged during review of the initial $N \le 40$ solver were fixed: (i) boundary flux quadrature was changed from fixed `M_tri = 24` (which aliased whenever $N > 24$) to `M_tri = max(48, 3N)` with Neumann-reflected outside flux corners on `BCC`/`FCC`; (ii) the Hadamard Maxwell stress integral was replaced with an exact **on-face triangle-element** discretization using only sector face nodes (exact 2D Gram-matrix linear-element $|\nabla_\perp u|^2$, 3-edge-midpoint rule for $0.8\,u^{5/2}$, zero ghost corners, exact surface area asserted to $< 10^{-12}$ on every solve).

| $N$ | SC $\Gamma_{\mathrm{dual}}$ | SC $\Gamma_{\mathrm{stress}}$ | SC rel | BCC $\Gamma_{\mathrm{dual}}$ | BCC $\Gamma_{\mathrm{stress}}$ | BCC rel | FCC $\Gamma_{\mathrm{dual}}$ | FCC $\Gamma_{\mathrm{stress}}$ | FCC rel |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 1,577,726.96 | 1,566,254.09 | 0.727% | 1,149,344.81 | 1,133,113.49 | 1.412% | 1,117,627.68 | 1,075,733.13 | 3.749% |
| 24 | 1,581,002.92 | 1,575,783.92 | 0.330% | 1,165,990.81 | 1,155,635.06 | 0.888% | 1,138,831.14 | 1,111,870.55 | 2.367% |
| 32 | 1,582,166.55 | 1,579,182.16 | 0.189% | 1,174,752.95 | 1,167,144.13 | 0.648% | 1,150,142.54 | 1,130,319.92 | 1.723% |
| 40 | 1,582,708.21 | 1,580,766.42 | 0.123% | 1,180,157.05 | 1,174,140.29 | 0.510% | 1,157,169.90 | 1,141,537.36 | 1.351% |
| 48 | 1,583,003.27 | 1,581,630.06 | 0.087% | 1,183,822.57 | 1,178,845.37 | 0.420% | 1,161,953.18 | 1,149,020.90 | 1.113% |
| 56 | 1,583,181.46 | 1,582,151.84 | 0.065% | 1,186,472.08 | 1,182,227.38 | 0.358% | 1,165,421.75 | 1,154,408.55 | 0.945% |
| 64 | 1,583,297.23 | 1,582,490.93 | 0.051% | 1,188,476.53 | 1,184,775.95 | 0.311% | 1,168,052.44 | 1,158,462.61 | 0.821% |
| 80 | 1,583,433.49 | 1,582,890.14 | **0.034%** | 1,191,307.99 | 1,188,361.99 | **0.247%** | 1,171,774.83 | 1,164,168.41 | **0.649%** |

Summary at $N = 80$ (numerical PDE estimates, not rigorous error enclosures):

| Lattice | `vol_check` | $\Gamma_{\mathrm{dual}}$ | $\Gamma_{\mathrm{stress}}$ | Dual/stress rel | $\frac{1}{2}\Gamma_2 E(L,7/2)$ | $\eta_L$ (dual) | $\Gamma_{\mathrm{dual}}/\Gamma_{\mathrm{ball}}$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FCC | 1.000002 | 1,171,774.83 | 1,164,168.41 | $6.49\times 10^{-3}$ | 1,526,805.70 | 0.76747 | 1.07523 |
| BCC | 0.999634 | 1,191,307.99 | 1,188,361.99 | $2.47\times 10^{-3}$ | 1,540,317.19 | 0.77342 | 1.09316 |
| SC  | 1.000000 | 1,583,433.49 | 1,582,890.14 | $3.43\times 10^{-4}$ | 1,915,792.16 | 0.82652 | 1.45298 |

Dual-vs-stress gaps decrease strictly monotonically across all eight meshes on all three lattices (`SC` exhibits $O(h^2)$ convergence; tilted-face `BCC`/`FCC` exhibit $O(h)$ convergence). Both estimators yield `FCC < BCC < SC` at every $N \in \{16,\dots,80\}$, all strictly exceed $\Gamma_{\mathrm{ball}}$, and many-body TF screening reduces repulsion by $17.3\%$ (SC), $22.7\%$ (BCC), and $23.3\%$ (FCC) relative to pairwise $r^{-7}$ summation. (Informal $1/N$ Richardson extrapolations of `N=64,80` — non-rigorous — give `FCC`: dual $1{,}186{,}664$ vs stress $1{,}186{,}992$, `BCC`: dual $1{,}202{,}634$ vs stress $1{,}202{,}706$, `SC`: $O(1/N^2)$ extrap $1{,}583{,}676$.)

---

## Dynamic Primary-Source Audit & Open Boundary

`scripts/audit_literature.py` $\to$ `data/audit_report.json` runs `10` dynamic `checked_by_calculation` checks (zero hardcoded `verified`/`confirmed` booleans) and lists `29` `manual_reading_only` citations (including all 4 card sources and Crossref-verified classic DOIs). Exactly `1` entry (`AUD-07`) is programmatically flagged: `arXiv:2612.26837v1` (Pescia et al., 16 Dec 2026) appeared `11` days after PC-586's `2026-12-05` check date; it studies 3D jellium ($r_s^* = 100 \pm 2$, up to $N = 226$) rather than movable nuclei, so **PC-586 remains open**.
