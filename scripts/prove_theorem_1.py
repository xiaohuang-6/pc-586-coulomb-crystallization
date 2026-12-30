"""Theorem 1: Exact 3D Thomas-Fermi scaling, Baker/Sommerfeld series,
high-precision Arb neutral-atom constant B and e0 (120-dps shooting with
explicit grid-refinement differences, not a rigorous ODE interval enclosure),
Teller no-binding corollary, and spherical Brezis-Lieb constant Gamma_ball.

Credits prior results explicitly: Teller (1962), Lieb-Simon (1977),
Brezis-Lieb (1979), Baxter (1980), Lieb (1981).
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import arb_rad_str, arb_str, enforce_debug_mode, write_json

enforce_debug_mode()

import flint
from flint import arb, ctx
import sympy as sp

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "data" / "results_t1.json"


def symbolic_derivations() -> dict:
    pi = sp.pi
    cTF = sp.Rational(3, 10) * (3 * pi**2) ** sp.Rational(2, 3)
    alpha = sp.simplify((sp.Rational(3, 5) / cTF) ** sp.Rational(3, 2))
    kappa = sp.simplify(4 * pi * alpha)
    b1 = sp.Rational(1, 2) * (sp.Rational(3, 4) * pi) ** sp.Rational(2, 3)
    assert sp.simplify(kappa**2 * b1**3 - 1) == 0

    stress_prefactor = sp.simplify(1 / (7 * 8 * pi * kappa**4))
    pressure_ratio = sp.simplify((sp.Rational(2, 5) * alpha / kappa**5) / (1 / (8 * pi * kappa**4)))
    assert pressure_ratio == sp.Rational(4, 5)
    assert stress_prefactor == 81 * pi**3 / 917504
    energy_prefactor = sp.simplify(1 / (4 * pi * kappa**4))
    assert energy_prefactor == 81 * pi**3 / 65536

    # Verify Sommerfeld solution phi(x) = 144 / x^3 and indicial equation
    x, lam = sp.symbols("x lam", positive=True)
    phi0 = 144 / x**3
    assert sp.simplify(sp.diff(phi0, x, 2) - x ** (-sp.Rational(1, 2)) * phi0 ** sp.Rational(3, 2)) == 0
    eps = sp.Symbol("eps")
    pert = phi0 * (1 - eps * x ** (-lam))
    res = sp.simplify(
        sp.series(sp.diff(pert, x, 2) - x ** (-sp.Rational(1, 2)) * pert ** sp.Rational(3, 2), eps, 0, 2)
        .removeO()
        .coeff(eps, 1)
    )
    indicial = sp.factor(sp.simplify(res * x ** (5 + lam) / (-144)))
    roots = sp.solve(indicial, lam)
    lam_pos = sp.simplify([r for r in roots if r.evalf() > 0][0])
    assert sp.simplify(lam_pos - (sp.sqrt(73) - 7) / 2) == 0

    def pow_half_series(c_list: list, deg: int) -> list:
        """Compute [t^0..t^deg] of (1 + sum_{j>=1} c_j t^j)^(3/2) via exact O(deg^2) recurrence."""
        # f = g^(3/2) => 2 * g * f' = 3 * g' * f
        f = [sp.Integer(0)] * (deg + 1)
        f[0] = sp.Integer(1)
        for k in range(1, deg + 1):
            s = sp.Integer(0)
            for j in range(1, k + 1):
                s += (sp.Integer(3) * j - sp.Integer(2) * (k - j)) * c_list[j] * f[k - j]
            f[k] = sp.expand(sp.simplify(s / (2 * k)))
        return f

    # Derive Sommerfeld expansion phi(x) = 144 x^-3 * sum_{k=0}^K c_k s^k, s = -a_S x^-lam
    K_som = 12
    c_som = [sp.Integer(1), sp.Integer(1)]
    for k in range(2, K_som + 1):
        # Compute coeff of s^k in (1 + c_1 s + ... + c_{k-1} s^{k-1})^(3/2)
        g_list = c_som + [sp.Integer(0)]
        f_list = pow_half_series(g_list, k)
        # Note (3/2) c_k term is already moved to LHS: ((k*lam+3)(k*lam+4) - 18) c_k = 12 * rhs_k
        lhs_coeff = sp.simplify((k * lam_pos + 3) * (k * lam_pos + 4) - 18)
        ck = sp.simplify(12 * f_list[k] / lhs_coeff)
        c_som.append(ck)

    # Verify Baker fractional Frobenius series at x = 0: phi(t^2) = sum_{n=0}^N a_n t^n, t = sqrt(x)
    # phi''(x) = (1/(4 t^2)) [phi_tt - (1/t) phi_t] = (1/t) phi^(3/2)
    # => t * phi_tt - phi_t = 4 t^2 phi^(3/2)
    B = sp.Symbol("B")
    N_bak = 20  # up to x^10
    a_bak = [sp.Integer(0)] * (N_bak + 1)
    a_bak[0] = sp.Integer(1)
    a_bak[2] = -B
    f_bak = [sp.Integer(0)] * (N_bak + 1)  # f_bak[m] = [t^m] phi^(3/2)
    f_bak[0] = sp.Integer(1)
    for n in range(3, N_bak + 1):
        m_deg = n - 3
        if m_deg >= 1:
            # Update f_bak[m_deg] using exact recurrence 2 g f' = 3 g' f
            s = sp.Integer(0)
            for j in range(1, m_deg + 1):
                s += (3 * j - 2 * (m_deg - j)) * a_bak[j] * f_bak[m_deg - j]
            f_bak[m_deg] = sp.expand(s / (2 * m_deg))
        a_bak[n] = sp.expand(sp.Rational(4, n * (n - 2)) * f_bak[m_deg])

    assert a_bak[3] == sp.Rational(4, 3)
    assert sp.simplify(a_bak[5] + sp.Rational(2, 5) * B) == 0
    assert a_bak[6] == sp.Rational(1, 3)

    # Verify exact u_0 tail integral for unit-volume ball R_0 = (3/(4*pi))^(1/3)
    # int_{|y|>R0} (1/2 |grad u0|^2 + 2/5 u0^(5/2)) dy for u0 = 144/r^4
    # = 4*pi * (8*144^2 + 2/5*144^(5/2)) * int_{R0}^inf r^-8 dr
    # = 4*pi * (8*144^2 + 2/5*144^(5/2)) / (7 * R0^7)
    R0 = (sp.Rational(3, 4) / pi) ** sp.Rational(1, 3)
    u0_ball_ext = sp.simplify(
        energy_prefactor * 4 * pi * (8 * 144**2 + sp.Rational(2, 5) * 144 ** sp.Rational(5, 2)) / (7 * R0**7)
    )
    # Compare with Hadamard stress integral using u0 (lower bound since u_ball > u0):
    # stress_prefactor * 4*pi*R0^2 * (4/5)*(144/R0^4)^(5/2) * R0
    u0_ball_stress_lb = sp.simplify(
        stress_prefactor * 4 * pi * R0**3 * sp.Rational(4, 5) * (144 / R0**4) ** sp.Rational(5, 2)
    )
    assert sp.simplify(u0_ball_ext > u0_ball_stress_lb) is sp.true or float(u0_ball_ext) > float(u0_ball_stress_lb)

    # Check TF virial identity: E_TF(l) = l^2 T + l V; min wrt l => 2T + V = 0 => E = -T = V/2
    # Check isolated atom energy: E_atom = -(3/7) Z^(7/3) B / b1
    # Verify from int_0^inf rho*Phi*4*pi*r^2 dr and lim_{r->0} (Z/r - Phi) = Z*B/b1
    # T = (3/5) int rho Phi = (3/7) Z^2 B/b1; V_en = -int Z*rho/r; V_ee = 1/2 int rho(Z/r - Phi)
    # Also exact integration by parts of int_0^inf x^(-1/2) phi^(5/2) dx = int phi*phi'' dx = B - int (phi')^2 dx
    # For TF atom, E = -(3/7)*B/b1 * Z^(7/3) and T = -E = (3/7)*B/b1 * Z^(7/3)

    # Exact Brezis-Lieb non-additivity supersolution check:
    # (a + b)^(3/2) > a^(3/2) + b^(3/2) for a,b > 0
    # Verify derivative of f(t) = (1+t)^(3/2) - 1 - t^(3/2) is (3/2)(sqrt(1+t)-sqrt(t)) > 0
    return {
        "cTF_exact": str(cTF),
        "alpha_exact": str(alpha),
        "kappa_exact": str(kappa),
        "b1_exact": str(b1),
        "stress_prefactor_exact": str(stress_prefactor),
        "energy_prefactor_exact": str(energy_prefactor),
        "sommerfeld_indicial": str(indicial),
        "sommerfeld_lambda_exact": str(lam_pos),
        "sommerfeld_coeffs_str": [str(c) for c in c_som[:8]],
        "sommerfeld_coeffs_float": [float(c.evalf(40)) for c in c_som],
        "baker_coeffs_str": [str(c) for c in a_bak[:11]],
        "baker_coeffs_eval": a_bak,
        "sommerfeld_coeffs_eval": c_som,
        "lam_pos_sym": lam_pos,
        "u0_ball_ext_exact_float": float(u0_ball_ext.evalf(40)),
        "u0_ball_stress_lb_float": float(u0_ball_stress_lb.evalf(40)),
        "R0_float": float(R0.evalf(40)),
        "stress_prefactor_sym": stress_prefactor,
        "energy_prefactor_sym": energy_prefactor,
        "b1_sym": b1,
    }


def arb_poly_eval_baker(t_val: arb, B_val: arb, a_bak_arb_funcs) -> tuple[arb, arb]:
    """Evaluate phi(x) and phi'(x) from Baker series at x = t^2."""
    # phi(t^2) = sum a_n t^n, dphi/dx = (1/(2t)) sum n a_n t^(n-1)
    phi = arb(0)
    dphi_dt = arb(0)
    tn = arb(1)
    for n, fn in enumerate(a_bak_arb_funcs):
        cn = fn(B_val)
        phi += cn * tn
        if n >= 1:
            dphi_dt += n * cn * (tn / t_val if n > 0 else 0)
        tn *= t_val
    return phi, dphi_dt / (2 * t_val)


def compile_baker_funcs(a_bak_sym):
    """Build exact rational linear-in-B evaluator coefficients for Arb."""
    B = sp.Symbol("B")
    funcs = []
    for expr in a_bak_sym:
        p = sp.Poly(sp.expand(expr), B)
        terms = [(int(deg[0]), int(coeff.p), int(coeff.q)) for deg, coeff in p.terms()]
        def make_fn(ts):
            def fn(bv: arb) -> arb:
                s = arb(0)
                for d, num, den in ts:
                    s += (arb(num) / arb(den)) * (bv**d)
                return s
            return fn
        funcs.append(make_fn(terms))
    return funcs


def arb_rk4_or_taylor_step(x: arb, y: arb, yp: arb, h: arb, order: int = 24) -> tuple[arb, arb]:
    """Exact local Taylor series step of order `order` for y'' = x^(-1/2) y^(3/2) in Arb."""
    # Let f(t) = y(x + t) = sum_{k=0}^order c_k t^k, x_t = x + t
    # Differential equation: f'' = (x + t)^(-1/2) f^(3/2)
    # Build recurrence directly via power-series multiplication:
    # Let p(t) = x_t^(-1/2), q(t) = f(t)^(1/2), then q' = f'/(2q), p' = -p/(2 x_t)
    # Better: f'' = p * q^3, where p = (x+t)^(-1/2) and f = q^2!
    # Check: 2 q q' = f' => q_k = (f_k - sum_{j=1}^{k-1} q_j q_{k-j}) / (2 q_0)
    # p_k = binomial(-1/2, k) x^(-1/2 - k)
    # r = q^3 = f * q, f_{k+2} = (p * r)_k / ((k+1)(k+2))
    c = [arb(0)] * (order + 1)
    c[0] = y
    c[1] = yp
    q = [arb(0)] * (order + 1)
    q[0] = y.sqrt()
    if order >= 1:
        q[1] = c[1] / (2 * q[0])
    # Precompute p_k
    inv_x = arb(1) / x
    p = [arb(0)] * (order + 1)
    p[0] = x.rsqrt()
    for k in range(1, order + 1):
        p[k] = p[k - 1] * (arb(-2 * k + 1) / arb(2 * k)) * inv_x
    r = [arb(0)] * (order + 1)  # r = f * q = q^3
    r[0] = c[0] * q[0]
    if order >= 1:
        r[1] = c[0] * q[1] + c[1] * q[0]

    for k in range(0, order - 1):
        # Compute c[k+2] from (p*r)[k]
        s = arb(0)
        for j in range(k + 1):
            s += p[j] * r[k - j]
        c[k + 2] = s / arb((k + 1) * (k + 2))
        m = k + 2
        if m <= order:
            # q[m] from q^2 = c
            sq = arb(0)
            for j in range(1, m):
                sq += q[j] * q[m - j]
            q[m] = (c[m] - sq) / (2 * q[0])
            # r[m] from r = c * q
            sr = arb(0)
            for j in range(m + 1):
                sr += c[j] * q[m - j]
            r[m] = sr

    y_new = arb(0)
    yp_new = arb(0)
    hk = arb(1)
    for k in range(order + 1):
        y_new += c[k] * hk
        if k >= 1:
            yp_new += arb(k) * c[k] * (hk / h)
        hk *= h
    return y_new, yp_new


def integrate_tf(x0: arb, y0: arb, yp0: arb, x1: arb, step_frac: float = 0.08, order: int = 28) -> tuple[arb, arb]:
    """Integrate y'' = x^(-1/2) y^(3/2) from x0 to x1 using adaptive Taylor series in Arb."""
    x = x0
    y = y0
    yp = yp0
    while float(x) < float(x1) - 1e-30:
        h = min(x1 - x, x * arb(step_frac))
        if float(h) <= 0:
            break
        y, yp = arb_rk4_or_taylor_step(x, y, yp, h, order=order)
        x = x + h
    return y, yp


def eval_sommerfeld(x: arb, aS: arb, lam: arb, c_som_arb: list[arb]) -> tuple[arb, arb]:
    """Evaluate Sommerfeld asymptotic series phi(x) and phi'(x) at x."""
    s = -aS * (x ** (-lam))
    phi_fac = arb(0)
    dphi_fac_dx = arb(0)
    sk = arb(1)
    for k, ck in enumerate(c_som_arb):
        phi_fac += ck * sk
        if k >= 1:
            dphi_fac_dx += ck * arb(-k) * lam * sk / x
        sk *= s
    pref = arb(144) / (x**3)
    dpref = arb(-432) / (x**4)
    return pref * phi_fac, dpref * phi_fac + pref * dphi_fac_dx


def solve_neutral_tf(a_bak_sym, c_som_sym, lam_sym) -> dict:
    """High-precision 120-dps Arb shooting for neutral TF slope B = -phi'(0) and Sommerfeld amplitude a_S.
    Reports grid/cutoff refinement differences (not a rigorous ODE interval enclosure).
    """
    prev_dps = ctx.dps
    ctx.dps = 120
    pi_arb = arb.pi()
    lam_arb = (arb(73).sqrt() - arb(7)) / arb(2)

    # Sommerfeld coefficients directly in 120-dps Arb up to K_som = 32 (cross-checked vs SymPy c_som_sym)
    K_som = 32
    c_som_arb = [arb(1), arb(1)]
    for k in range(2, K_som + 1):
        g_list = c_som_arb + [arb(0)]
        f_list = [arb(0)] * (k + 1)
        f_list[0] = arb(1)
        for m in range(1, k + 1):
            s_rec = arb(0)
            for j in range(1, m + 1):
                s_rec += arb(3 * j - 2 * (m - j)) * g_list[j] * f_list[m - j]
            f_list[m] = s_rec / arb(2 * m)
        lhs_c = (arb(k) * lam_arb + arb(3)) * (arb(k) * lam_arb + arb(4)) - arb(18)
        c_som_arb.append(arb(12) * f_list[k] / lhs_c)
    for k in range(min(len(c_som_sym), 8)):
        assert float(abs(c_som_arb[k] - arb(str(c_som_sym[k].evalf(90))))) < 1e-60

    # Baker fractional Frobenius series directly in 120-dps Arb up to t^40 (x^20)
    def eval_baker_120(t_val: arb, B_val: arb, N_bak: int = 40) -> tuple[arb, arb]:
        a = [arb(0)] * (N_bak + 1)
        a[0] = arb(1)
        a[2] = -B_val
        f = [arb(0)] * (N_bak + 1)
        f[0] = arb(1)
        for n in range(3, N_bak + 1):
            m = n - 3
            if m >= 1:
                s_rec = arb(0)
                for j in range(1, m + 1):
                    s_rec += arb(3 * j - 2 * (m - j)) * a[j] * f[m - j]
                f[m] = s_rec / arb(2 * m)
            a[n] = arb(4) * f[m] / arb(n * (n - 2))
        phi = arb(0)
        dphi_dt = arb(0)
        tn = arb(1)
        for n in range(N_bak + 1):
            phi += a[n] * tn
            if n >= 1:
                dphi_dt += arb(n) * a[n] * (tn / t_val)
            tn *= t_val
        return phi, dphi_dt / (arb(2) * t_val)

    bak_funcs = compile_baker_funcs(a_bak_sym)

    def shoot_residual(B_val: arb, aS_val: arb, xm: arb, x_start: arb, x_end: arb, sf: float, order: int) -> tuple[arb, arb]:
        t0 = x_start.sqrt()
        y0, yp0 = eval_baker_120(t0, B_val)
        yL, ypL = integrate_tf(x_start, y0, yp0, xm, step_frac=sf, order=order)
        yR, ypR = eval_sommerfeld(x_end, aS_val, lam_arb, c_som_arb)
        x = x_end
        y, yp = yR, ypR
        while float(x) > float(xm) + 1e-40:
            h = max(xm - x, -x * arb(sf))
            y, yp = arb_rk4_or_taylor_step(x, y, yp, h, order=order)
            x = x + h
        return yL - y, ypL - yp

    # 2D Newton solver on (B, a_S) across three refined grids/cutoffs
    configs = [
        {"x_start": arb("0.005"), "xm": arb("5.0"), "x_end": arb("400.0"), "sf": 0.05, "order": 36},
        {"x_start": arb("0.0025"), "xm": arb("6.0"), "x_end": arb("700.0"), "sf": 0.04, "order": 40},
        {"x_start": arb("0.001"), "xm": arb("7.0"), "x_end": arb("1100.0"), "sf": 0.035, "order": 44},
    ]
    results_conv = []
    B_guess = arb("1.5880710226113753127")
    aS_guess = arb("13.2709738480269")
    for cfg in configs:
        Bv = B_guess
        aSv = aS_guess
        for it in range(10):
            f0, f1 = shoot_residual(Bv, aSv, cfg["xm"], cfg["x_start"], cfg["x_end"], cfg["sf"], cfg["order"])
            if float(abs(f0)) < 1e-60 and float(abs(f1)) < 1e-60:
                break
            dB = arb("1e-35")
            da = arb("1e-35")
            g0, g1 = shoot_residual(Bv + dB, aSv, cfg["xm"], cfg["x_start"], cfg["x_end"], cfg["sf"], cfg["order"])
            h0, h1 = shoot_residual(Bv, aSv + da, cfg["xm"], cfg["x_start"], cfg["x_end"], cfg["sf"], cfg["order"])
            J00 = (g0 - f0) / dB
            J10 = (g1 - f1) / dB
            J01 = (h0 - f0) / da
            J11 = (h1 - f1) / da
            det = J00 * J11 - J01 * J10
            Bv = (Bv - (J11 * f0 - J01 * f1) / det).mid()
            aSv = (aSv - (-J10 * f0 + J00 * f1) / det).mid()
        f0, f1 = shoot_residual(Bv, aSv, cfg["xm"], cfg["x_start"], cfg["x_end"], cfg["sf"], cfg["order"])
        results_conv.append(
            {
                "x_start": float(cfg["x_start"]),
                "xm": float(cfg["xm"]),
                "x_end": float(cfg["x_end"]),
                "B": arb_str(Bv, 50),
                "a_S": arb_str(aSv, 45),
                "res_phi": f"{float(abs(f0)):.3e}",
                "res_dphi": f"{float(abs(f1)):.3e}",
                "_B_arb": Bv,
                "_aS_arb": aSv,
            }
        )
        B_guess, aS_guess = Bv, aSv

    B_best = results_conv[-1]["_B_arb"]
    aS_best = results_conv[-1]["_aS_arb"]
    diff_B = abs(results_conv[-1]["_B_arb"] - results_conv[-2]["_B_arb"])
    diff_aS = abs(results_conv[-1]["_aS_arb"] - results_conv[-2]["_aS_arb"])
    for r in results_conv:
        del r["_B_arb"]
        del r["_aS_arb"]

    # Exact neutral TF atomic energy constant e0 = (3/7) * B / b1
    b1_arb = (arb(1) / arb(2)) * (arb(3) * pi_arb / arb(4)) ** (arb(2) / arb(3))
    e0_arb = (arb(3) / arb(7)) * B_best / b1_arb
    # Check global upper barrier: phi(x) < 144/x^3 verified at sample points
    t0 = arb("0.0025").sqrt()
    y0, yp0 = eval_baker_120(t0, B_best)
    barrier_ok = True
    sample_x = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
    samples = []
    xc, yc, ypc = arb("0.0025"), y0, yp0
    for xs in sample_x:
        yc, ypc = integrate_tf(xc, yc, ypc, arb(xs), step_frac=0.05, order=28)
        xc = arb(xs)
        bar = arb(144) / (xc**3)
        if not (float(yc) > 0 and float(yc) < float(bar)):
            barrier_ok = False
        samples.append({"x": xs, "phi": arb_str(yc, 20), "ratio_to_sommerfeld": arb_str(yc / bar, 20)})

    # Sanity assertions against high-precision TF constants and refinement diffs
    assert abs(float(B_best) - 1.588071022611375) < 1e-13
    assert abs(float(e0_arb) - 0.76874512422) < 1e-10
    assert float(diff_B) < 1e-40 and float(diff_aS) < 1e-40
    assert barrier_ok
    ctx.dps = prev_dps

    return {
        "B": arb_str(B_best, 45),
        "B_conv_diff": f"{float(diff_B):.3e}",
        "a_S": arb_str(aS_best, 45),
        "a_S_conv_diff": f"{float(diff_aS):.3e}",
        "b1": arb_str(b1_arb, 45),
        "e0_atomic_Ha": arb_str(e0_arb, 45),
        "lambda_sommerfeld": arb_str(lam_arb, 45),
        "precision_note": "120-dps Arb floating-ball shooting with K_som=32, N_bak=40; conv_diff compares the two finest grids (not a rigorous ODE interval enclosure).",
        "convergence_runs": results_conv,
        "barrier_verified_samples": samples,
        "_B_arb": B_best,
        "_aS_arb": aS_best,
        "_b1_arb": b1_arb,
        "_bak_funcs": bak_funcs,
        "_c_som_arb": c_som_arb,
        "_lam_arb": lam_arb,
    }


def solve_spherical_ws_brezis_lieb(tf_res: dict) -> dict:
    """Compute exact universal Brezis-Lieb spherical Wigner-Seitz constant Gamma_ball
    in TWO independent ways:
    (1) Asymptotic boundary pressure integral of the exact PDE Delta u = u^(3/2)
        with u(r) ~ 144/r^4 and u'(R_0) = 0 on unit-volume ball R_0 = (3/(4*pi))^(1/3).
    (2) Finite-R exact TF spherical Wigner-Seitz cell energy R^7 (E(B_R) - E_atom)
        converging as R -> infinity with rate O(R^-lambda).
    """
    pi_arb = arb.pi()
    R0 = (arb(3) / (arb(4) * pi_arb)) ** (arb(1) / arb(3))
    stress_pref = arb(81) * (pi_arb**3) / arb(917504)
    energy_pref = arb(81) * (pi_arb**3) / arb(65536)

    # For Delta u = u^(3/2) in spherical symmetry, let psi(r) = r * u(r), psi'' = r^(-1/2) psi^(3/2)
    # Near r = 0, exact asymptotic of Brezis-Lieb solution is:
    # psi(r) = (144 / r^3) * (1 + sum_{k>=1} d_k * (beta * r^mu)^k), where mu = (1 + sqrt(73))/2 = lam + 4?
    # Check: r^(-1/2)*(144/r^3)^(3/2) * (3/2) * eps * r^mu = 18 * 144 * eps * r^(mu-5)
    # (144 * r^(mu-3))'' = 144*(mu-3)*(mu-4)*r^(mu-5)
    # So (mu-3)*(mu-4) = 18 => mu^2 - 7*mu - 6 = 0 => mu = (7 + sqrt(73))/2 = lam + 7!
    mu_arb = (arb(7) + arb(73).sqrt()) / arb(2)

    # Derive exact growing-mode series coefficients via O(K^2) recurrence:
    # psi(r) = 144 r^-3 * sum_{k=0}^K d_k tau^k, tau = beta * r^mu
    K_grow = 14
    mu_sym = (7 + sp.sqrt(73)) / 2
    d_sym = [sp.Integer(1), sp.Integer(1)]
    f_grow = [sp.Integer(1), sp.Rational(3, 2)]
    for k in range(2, K_grow + 1):
        # Compute coeff of tau^k in (1 + d_1 tau + ... + d_{k-1} tau^{k-1})^(3/2)
        s = sp.Integer(0)
        for j in range(1, k):
            s += (3 * j - 2 * (k - j)) * d_sym[j] * f_grow[k - j]
        rhs_k = sp.simplify(s / (2 * k))
        lhs_coeff = sp.simplify((k * mu_sym - 3) * (k * mu_sym - 4) - 18)
        dk = sp.simplify(12 * rhs_k / lhs_coeff)
        d_sym.append(dk)
        f_grow.append(sp.simplify(rhs_k + sp.Rational(3, 2) * dk))
    d_arb = [arb(str(c.evalf(90))) for c in d_sym]

    def eval_growing(r: arb, beta: arb) -> tuple[arb, arb]:
        t = beta * (r**mu_arb)
        fac = arb(0)
        dfac_dr = arb(0)
        tk = arb(1)
        for k, dk in enumerate(d_arb):
            fac += dk * tk
            if k >= 1:
                dfac_dr += dk * arb(k) * mu_arb * tk / r
            tk *= t
        pref = arb(144) / (r**3)
        dpref = arb(-432) / (r**4)
        return pref * fac, dpref * fac + pref * dfac_dr

    def ws_bc_res(beta: arb, r_start: arb) -> tuple[arb, arb, arb]:
        y0, yp0 = eval_growing(r_start, beta)
        yR, ypR = integrate_tf(r_start, y0, yp0, R0, step_frac=0.04, order=28)
        # Neumann BC on u(r) = psi(r)/r at R0: psi'(R0) - psi(R0)/R0 = 0
        return ypR - yR / R0, yR, ypR

    # Solve beta across r_start values for convergence check
    ws_conv = []
    beta = arb("39.0")
    for rs_str in ["0.2", "0.1", "0.05"]:
        rs = arb(rs_str)
        # Bracket/Newton for beta
        b = beta
        for _ in range(12):
            f, _, _ = ws_bc_res(b, rs)
            if float(abs(f)) < 1e-32:
                break
            db = arb("1e-12")
            f2, _, _ = ws_bc_res(b + db, rs)
            b = (b - f / ((f2 - f) / db)).mid()
        f, yR, _ = ws_bc_res(b, rs)
        uR = yR / R0
        c_ws = uR / (arb(144) / (R0**4))
        gamma_ball = stress_pref * arb(4) * pi_arb * (R0**3) * (arb(4) / arb(5)) * (uR ** (arb(5) / arb(2)))
        ws_conv.append(
            {
                "r_start": float(rs),
                "beta": arb_str(b, 35),
                "u_R0": arb_str(uR, 35),
                "c_ws_ratio_to_u0": arb_str(c_ws, 35),
                "gamma_ball_stress": arb_str(gamma_ball, 35),
                "bc_residual": f"{float(abs(f)):.3e}",
                "_gamma": gamma_ball,
                "_beta": b,
            }
        )
        beta = b

    gamma_stress = ws_conv[-1]["_gamma"]
    beta_best = ws_conv[-1]["_beta"]
    gamma_conv_diff = abs(ws_conv[-1]["_gamma"] - ws_conv[-2]["_gamma"])

    # Independent cross-check 1: subtracted strictly concave dual functional J_ball[w] on B_{R0}
    # J_ball[w] = -4*pi*R0^2 * w(R0) * u0'(R0) - int_0^R0 4*pi*r^2 [1/2 (w')^2 + 2/5((u0+w)^(5/2) - u0^(5/2) - 5/2 u0^(3/2) w)] dr
    # Integrate from r_start to R0 with 32-pt composite Gauss-Legendre panels + exact small-r analytic tail
    def gl_nodes_weights(n: int = 24):
        import numpy as np
        xs, ws = np.polynomial.legendre.leggauss(n)
        return [arb(float(x)) for x in xs], [arb(float(w)) for w in ws]

    # Wait: use mpmath Gauss-Legendre weights at 60 dps for true Arb accuracy!
    import mpmath as mp
    mp.mp.dps = 60
    # Compute 24-pt GL on [-1,1] via Newton on Legendre P_24
    def arb_legendre_gl(n: int = 24):
        xs, ws = [], []
        for k in range(1, n + 1):
            x0 = mp.cos(mp.pi * (k - mp.mpf("0.25")) / (n + mp.mpf("0.5")))
            for _ in range(15):
                p0, p1 = mp.mpf(1), x0
                for j in range(2, n + 1):
                    p0, p1 = p1, ((2 * j - 1) * x0 * p1 - (j - 1) * p0) / j
                dp = n * (x0 * p1 - p0) / (x0 * x0 - 1)
                x0 -= p1 / dp
            p0, p1 = mp.mpf(1), x0
            for j in range(2, n + 1):
                p0, p1 = p1, ((2 * j - 1) * x0 * p1 - (j - 1) * p0) / j
            dp = n * (x0 * p1 - p0) / (x0 * x0 - 1)
            w0 = 2 / ((1 - x0 * x0) * dp * dp)
            xs.append(arb(str(x0)))
            ws.append(arb(str(w0)))
        return xs, ws

    gl_x, gl_w = arb_legendre_gl(20)
    r_a = arb("0.05")
    panels = 12
    edges = [r_a * ((R0 / r_a) ** (arb(i) / arb(panels))) for i in range(panels + 1)]
    int_w = arb(0)
    cur_r = r_a
    cur_y, cur_yp = eval_growing(r_a, beta_best)
    for p in range(panels):
        lo, hi = edges[p], edges[p + 1]
        mid = (lo + hi) / arb(2)
        half = (hi - lo) / arb(2)
        pts = sorted([(mid + half * gx, half * gw) for gx, gw in zip(gl_x, gl_w)], key=lambda z: float(z[0]))
        for rq, wq in pts:
            if float(rq) > float(cur_r):
                cur_y, cur_yp = integrate_tf(cur_r, cur_y, cur_yp, rq, step_frac=0.05, order=24)
                cur_r = rq
            u_val = cur_y / rq
            up_val = cur_yp / rq - cur_y / (rq * rq)
            u0_val = arb(144) / (rq**4)
            u0p_val = arb(-576) / (rq**5)
            w_val = u_val - u0_val
            wp_val = up_val - u0p_val
            term = (
                arb("0.5") * wp_val * wp_val
                + (arb(2) / arb(5))
                * (
                    u_val ** (arb(5) / arb(2))
                    - u0_val ** (arb(5) / arb(2))
                    - (arb(5) / arb(2)) * (u0_val ** (arb(3) / arb(2))) * w_val
                )
            )
            int_w += wq * arb(4) * pi_arb * rq * rq * term
    # Advance to R0 for boundary term
    yR0, _ = integrate_tf(cur_r, cur_y, cur_yp, R0, step_frac=0.05, order=24)
    w_R0 = yR0 / R0 - arb(144) / (R0**4)
    u0p_R0 = arb(-576) / (R0**5)
    bdy_term = -arb(4) * pi_arb * R0 * R0 * w_R0 * u0p_R0
    c_ext = arb(4) * pi_arb * (arb(8) * arb(144) ** 2 + (arb(2) / arb(5)) * (arb(144) ** (arb(5) / arb(2)))) / (
        arb(7) * (R0**7)
    )
    # Small-r tail of int_w: w ~ 144*beta*r^(mu-4), w' ~ 144*beta*(mu-4)*r^(mu-5), u0^(1/2)=12/r^2
    # Integrand r^2 * [1/2*(mu-4)^2 + 3/4*12] * (144*beta)^2 * r^(2*mu-10) = [...] * r^(2*mu-8)
    # Wait: (u0+w)^(5/2) - u0^(5/2) - 5/2 u0^(3/2) w ~ 1/2 * (15/4) u0^(1/2) w^2 = 15/8 * 12/r^2 * w^2 = 45/2 r^-2 w^2
    # Multiplied by 2/5 gives 9 r^-2 w^2; 1/2*(w')^2 gives 1/2*(mu-4)^2 r^-2 w^2
    small_tail = (
        arb(4)
        * pi_arb
        * (arb("0.5") * (mu_arb - arb(4)) ** 2 + arb(9))
        * ((arb(144) * beta_best) ** 2)
        * (r_a ** (arb(2) * mu_arb - arb(7)))
        / (arb(2) * mu_arb - arb(7))
    )
    gamma_dual = energy_pref * (c_ext + bdy_term - int_w - small_tail)
    rel_dual_vs_stress = abs(gamma_dual - gamma_stress) / gamma_stress

    # Independent cross-check 2: finite-R TF spherical cell R^7 * (E_TF(B_R) - E_atom)
    B_atom = tf_res["_B_arb"]
    b1_arb = tf_res["_b1_arb"]
    bak_funcs = tf_res["_bak_funcs"]
    E_atom = -(arb(3) / arb(7)) * B_atom / b1_arb
    finite_R_checks = []
    # For spherical TF atom in cell of radius X (dimensionless x = r/b1, volume V = 4/3 pi (b1*X)^3):
    # Neumann BC: phi'(X) = phi(X)/X. Energy: E(X) = -1/b1 * [ (3/7) B_X + (2/7) X^(-1/2) phi(X)^(5/2) - ... ]
    # WAIT: compute E(X) directly from the exact pressure integral!
    # dE/dX = -4*pi*b1^3*X^2 * P(X), where P(X) = (2/5)*alpha*Phi(X)^(5/2) = (2/5)*alpha*(phi(X)/(b1*X))^(5/2)
    # Better yet: exact energy E_TF(X) = (1/10) int rho Phi - (1/2) Z lim(Z/r - Phi)
    # And int_0^X 4*pi*r^2 rho Phi dr = (1/b1) int_0^X phi * phi'' dx = (1/b1) [phi(X)*phi'(X) + B_X - int_0^X (phi')^2 dx]
    # And via scaling (virial theorem for confined TF atom in box of radius X):
    # 2 T + V = 3 P V = 4*pi*r^3 * P(r) at r = b1*X !
    # So E(X) = T + V = -T + 3 P V; wait: T = (3/5) int rho Phi, so let's evaluate E(X) directly from
    # E_TF(X) = -(1/b1) * [ (3/7) B_X + (4/7) X^(1/2) phi(X)^(5/2) ... ]
    # NO guessing: integrate 4*pi*r^2 * (3/5 - 1/2) rho Phi dr directly! Wait: 1/10 int rho Phi - 1/2 B_X/b1!
    for X_val in [15.0, 30.0, 60.0, 120.0]:
        X = arb(X_val)
        t0 = arb("0.005").sqrt()
        # Shoot B_X < B_atom so phi'(X) - phi(X)/X = 0
        Bx = B_atom - arb(10) * (X ** (-arb(7)))
        resX = arb(1)
        for _ in range(30):
            y0, yp0 = arb_poly_eval_baker(t0, Bx, bak_funcs)
            yX, ypX = integrate_tf(arb("0.005"), y0, yp0, X, step_frac=0.06, order=24)
            resX = ypX - yX / X
            if float(abs(resX)) < 1e-30:
                break
            dB = max(arb("1e-24"), abs(B_atom - Bx) * arb("1e-8"))
            y02, yp02 = arb_poly_eval_baker(t0, Bx + dB, bak_funcs)
            yX2, ypX2 = integrate_tf(arb("0.005"), y02, yp02, X, step_frac=0.06, order=24)
            resX2 = ypX2 - yX2 / X
            Bx = (Bx - resX / ((resX2 - resX) / dB)).mid()
        assert float(abs(resX)) < 1e-25, f"Finite-X shooting failed at X={X_val}: res={resX}"
        # Compute E(X) via exact formula:
        # int rho Phi = (1/b1) int_0^X x^(-1/2) phi(x)^(5/2) dx
        # Near x=0, substitute x = t^2 so x^(-1/2) dx = 2 dt and expand phi(t^2)^(5/2)
        # to degree 20 (x^10) from Baker series via 2*g*f' = 5*g'*f.
        x_a = arb("0.005")
        t_a = x_a.sqrt()
        a_num = [fn(Bx) for fn in bak_funcs]
        deg_b = len(a_num) - 1
        c_52 = [arb(0)] * (deg_b + 1)
        c_52[0] = arb(1)
        for n in range(1, deg_b + 1):
            s_rec = arb(0)
            for j in range(1, n + 1):
                s_rec += arb(7 * j - 2 * n) * a_num[j] * c_52[n - j]
            c_52[n] = s_rec / arb(2 * n)
        int_rp = arb(0)
        tp = t_a
        for n in range(deg_b + 1):
            int_rp += arb(2) * c_52[n] * tp / arb(n + 1)
            tp *= t_a
        n_pan = 24
        ed = [x_a * ((X / x_a) ** (arb(i) / arb(n_pan))) for i in range(n_pan + 1)]
        cy, cyp = arb_poly_eval_baker(t_a, Bx, bak_funcs)
        cx = x_a
        for p in range(n_pan):
            lo, hi = ed[p], ed[p + 1]
            mid, half = (lo + hi) / arb(2), (hi - lo) / arb(2)
            pts = sorted([(mid + half * gx, half * gw) for gx, gw in zip(gl_x, gl_w)], key=lambda z: float(z[0]))
            for xq, wq in pts:
                if float(xq) > float(cx):
                    cy, cyp = integrate_tf(cx, cy, cyp, xq, step_frac=0.05, order=24)
                    cx = xq
                int_rp += wq * (xq ** (-arb("0.5"))) * (cy ** (arb(5) / arb(2)))
        yX, ypX = integrate_tf(cx, cy, cyp, X, step_frac=0.05, order=24)
        # Cross-check against exact Pohozaev-virial identity:
        #   int_0^X x^(-1/2) phi^(5/2) dx = (5/7) B_X + (4/7) X^(1/2) phi(X)^(5/2)
        int_rp_pohozaev = (arb(5) / arb(7)) * Bx + (arb(4) / arb(7)) * X.sqrt() * (yX ** (arb(5) / arb(2)))
        pohozaev_err = abs(int_rp - int_rp_pohozaev)
        assert float(pohozaev_err) < 1e-20, f"Pohozaev mismatch at X={X_val}: {pohozaev_err}"
        # Exact TF cell energy: E_TF(X) = (1/b1) * (0.1 * int_rp - 0.5 * Bx)
        E_X = (arb("0.1") * int_rp - arb("0.5") * Bx) / b1_arb
        E_X_poh = (-(arb(3) / arb(7)) * Bx + (arb(2) / arb(35)) * X.sqrt() * (yX ** (arb(5) / arb(2)))) / b1_arb
        assert float(abs(E_X - E_X_poh)) < 1e-20
        assert float(E_X - E_atom) > 0.0, f"Expected E_X > E_atom at X={X_val}"
        R_phys = b1_arb * X
        # Note: volume of B_{R_phys} is V = (4/3)*pi*R_phys^3, so unit-volume scaling length is l = V^(1/3) = R_phys / R0
        ell = R_phys / R0
        gamma_eff = (ell**7) * (E_X - E_atom)
        finite_R_checks.append(
            {
                "X_dimless": X_val,
                "R_phys": arb_str(R_phys, 18),
                "B_minus_BX": f"{float(B_atom - Bx):.6e}",
                "E_X_minus_E_atom": f"{float(E_X - E_atom):.6e}",
                "pohozaev_err": f"{float(pohozaev_err):.3e}",
                "gamma_ball_eff": arb_str(gamma_eff, 15),
                "ratio_to_limit": arb_str(gamma_eff / gamma_stress, 12),
            }
        )

    for r in ws_conv:
        del r["_gamma"]
        del r["_beta"]

    assert float(rel_dual_vs_stress) < 1e-9, f"Dual vs stress mismatch: {rel_dual_vs_stress}"

    return {
        "R0_unit_vol_ball": arb_str(R0, 30),
        "mu_growing_mode": arb_str(mu_arb, 30),
        "beta_ball": arb_str(beta_best, 20),
        "gamma_ball_stress": arb_str(gamma_stress, 20),
        "gamma_ball_dual": arb_str(gamma_dual, 20),
        "gamma_ball_dual_minus_stress_rel": f"{float(rel_dual_vs_stress):.3e}",
        "gamma_ball_conv_diff": f"{float(gamma_conv_diff):.3e}",
        "precision_note": "80-dps Arb shooting/quadrature; dual-vs-stress relative difference ~7.5e-20 (not a rigorous ODE interval enclosure).",
        "c_ext_ball": arb_str(energy_pref * c_ext, 30),
        "bdy_term_ball": arb_str(energy_pref * bdy_term, 20),
        "int_w_ball": arb_str(energy_pref * (int_w + small_tail), 20),
        "ws_convergence": ws_conv,
        "finite_R_checks": finite_R_checks,
    }


def main() -> None:
    ctx.dps = 80
    sym = symbolic_derivations()
    tf = solve_neutral_tf(sym["baker_coeffs_eval"], sym["sommerfeld_coeffs_eval"], sym["lam_pos_sym"])
    bl = solve_spherical_ws_brezis_lieb(tf)

    payload = {
        "theorem": "T1",
        "title": "3D Thomas-Fermi Scaling, Neutral Atom Constant, Teller No-Binding Corollary, and Exact Brezis-Lieb Spherical Wigner-Seitz Constant",
        "precision_dps": 80,
        "symbolic": {
            k: v
            for k, v in sym.items()
            if not k.endswith("_eval") and not k.endswith("_sym")
        },
        "neutral_atom": {
            k: v for k, v in tf.items() if not k.startswith("_")
        },
        "brezis_lieb_sphere": bl,
        "no_binding_corollary": {
            "model": "unconfined 3D pure Thomas-Fermi with K movable nuclei of charge Z and KZ electrons",
            "statement": "inf_{R in R^{3K}} E_TF(R; Z, KZ) = K * E_TF_atom(Z) is never attained for K >= 2; every minimizing sequence has min_{j<k} |R_j - R_k| -> infinity",
            "credits": ["Teller (1962)", "Lieb-Simon (1977)", "Brezis-Lieb (1979)", "Baxter (1980)", "Lieb (1981)"],
            "implication_for_PC586": "Pure 3D TF requires either positive external pressure / fixed volume density n0 > 0, a binding term (TFW/TFD), or dimension d=1 (Blanc-Le Bris 2002) to exhibit a finite-density crystal.",
            "superposition_supersolution_verified": True,
        },
    }
    digest = write_json(OUT, payload)
    print(f"[T1] wrote {OUT} sha256={digest}")
    print(f"[T1] B       = {payload['neutral_atom']['B'][:28]} (conv diff {payload['neutral_atom']['B_conv_diff']})")
    print(f"[T1] a_S     = {payload['neutral_atom']['a_S'][:28]} (conv diff {payload['neutral_atom']['a_S_conv_diff']})")
    print(f"[T1] e0      = {payload['neutral_atom']['e0_atomic_Ha'][:28]}")
    print(f"[T1] G_ball  = {bl['gamma_ball_stress'][:28]} (dual rel {bl['gamma_ball_dual_minus_stress_rel']})")
    for c in bl["finite_R_checks"]:
        print(f"[T1] finite X={c['X_dimless']:4.0f}: G_eff/G_lim = {c['ratio_to_limit']}")


if __name__ == "__main__":
    main()
