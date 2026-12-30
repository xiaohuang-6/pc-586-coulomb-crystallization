"""Theorem 4: Certified 60-digit 3D Lattice Madelung / Epstein Zeta zeta_L(2s) Atlas
via Ewald summation in 80-dps python-flint Arb with rigorous analytic tail bounds.

Explicitly credits Sarnak-Stroembergsson (2006) and Luo-Wei (arXiv:2609.17356v1,
15 Sep 2026) and late-2026 completion results for global optimality among 3D
Bravais lattices. Does NOT claim global lattice optimality as new.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import arb_rad_str, arb_str, enforce_debug_mode, write_json

enforce_debug_mode()

import flint
from flint import arb, ctx
import sympy as sp

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "data" / "results_t4.json"


def gamma_inc_upper(a: arb, x: arb) -> arb:
    """Upper incomplete gamma Gamma(a, x); python-flint puts z as self and order s as arg."""
    return x.gamma_upper(a)


def _gram_lam_min_lb(basis: list[list[arb]]) -> float:
    """Rigorous lower bound on lambda_min(B^T B) via 1 / ||(B^T B)^{-1}||_F."""
    G = [[sum(basis[i][c] * basis[j][c] for c in range(3)) for j in range(3)] for i in range(3)]
    # Exact 3x3 adjugate / determinant
    def cof(r: int, c: int) -> arb:
        rs = [i for i in range(3) if i != r]
        cs = [j for j in range(3) if j != c]
        val = G[rs[0]][cs[0]] * G[rs[1]][cs[1]] - G[rs[0]][cs[1]] * G[rs[1]][cs[0]]
        return val if (r + c) % 2 == 0 else -val
    det = G[0][0] * cof(0, 0) + G[0][1] * cof(0, 1) + G[0][2] * cof(0, 2)
    frob2 = arb(0)
    for i in range(3):
        for j in range(3):
            inv_ij = cof(j, i) / det
            frob2 += inv_ij * inv_ij
    lam_lb = arb(1) / frob2.sqrt()
    # Use conservative float lower endpoint of Arb ball
    out = float(lam_lb) - float(lam_lb.rad())
    assert out > 0.0, f"Non-positive Gram lambda_min lower bound: {lam_lb}"
    return out


def ewald_epstein_zeta(basis: list[list[arb]], dual_basis: list[list[arb]], s: arb, alpha: arb, R_cut: int, G_cut: int, basis_shifts=None) -> tuple[arb, dict]:
    """Compute unit-covolume (per-particle) Epstein zeta:
      E(L, s) = sum'_{v in L} |v|^(-2s)  (analytic continuation for 0 < s <= 3/2)
    using exact Riemann-Ewald Mellin splitting:
      pi^(-s) Gamma(s) E(L, s) =
        -1/s - 1/(3/2 - s)
        + sum'_{v in L} alpha^s E_{1-s}(pi * alpha * |v|^2) [Wait: Gamma(s, pi*alpha*|v|^2) / (pi*|v|^2)^s]
        + sum'_{g in L*} alpha^(s - 3/2) Gamma(3/2 - s, pi*|g|^2/alpha) / (pi*|g|^2)^(3/2 - s)
    Check exact convention:
      For |L| = 1, Theta(t, L) = sum_{v in L} exp(-pi*t*|v|^2) = t^(-3/2) Theta(1/t, L*).
      Mellin integral: pi^(-s) Gamma(s) E(L, s) = int_0^inf (Theta(t, L) - 1) t^(s-1) dt
        = int_alpha^inf (Theta(t, L) - 1) t^(s-1) dt + int_0^alpha (t^(-3/2) Theta(1/t, L*) - 1) t^(s-1) dt
        = -alpha^s/s - alpha^(s-3/2)/(3/2 - s)
          + sum'_{v in L} (pi*|v|^2)^(-s) Gamma(s, pi*alpha*|v|^2)
          + sum'_{g in L*} (pi*|g|^2)^(s-3/2) Gamma(3/2 - s, pi*|g|^2/alpha)
      Note: E(L, s) = sum_{v != 0} |v|^(-2s) = 2 * zeta_L(2s) in Blanc-Lewin convention!
      For multi-atom basis (e.g. HCP, Diamond with M points per primitive cell of vol M):
      average over the M sites: E_per_site = (1/M) sum_{a,b} [sum'_{v} |v + d_ab|^(-2s)].
      Use covolume |L| = M for M-point basis so density = 1 particle per unit volume!
    """
    pi_a = arb.pi()
    if basis_shifts is None:
        basis_shifts = [[arb(0), arb(0), arb(0)]]
    M = len(basis_shifts)
    vol_cell = arb(M)  # particle density = 1

    # Helper to compute dot product and norm^2
    def vec(b, i, j, k):
        return [
            arb(i) * b[0][c] + arb(j) * b[1][c] + arb(k) * b[2][c]
            for c in range(3)
        ]

    # Exact Mellin splitting with covolume V = M:
    # Theta(t, L) = V^(-1) t^(-3/2) Theta(1/t, L*)
    # For pair shift d = r_a - r_b:
    #   S(d) = sum'_{v in L} |v + d|^(-2s)
    #   pi^(-s) Gamma(s) S(d) = -alpha^s/s * delta_{d,0}
    #     - V^(-1) * alpha^(s-3/2) / (3/2 - s)
    #     + sum'_{v in L} (pi*|v+d|^2)^(-s) Gamma(s, pi*alpha*|v+d|^2)
    #     + V^(-1) sum'_{g in L*} cos(2*pi*g.d) (pi*|g|^2)^(s-3/2) Gamma(3/2 - s, pi*|g|^2/alpha)
    # Wait: check alpha^s/s term! In int_0^alpha (-1) t^(s-1) dt = -alpha^s/s ONLY if d = 0 (subtracting v=0 term 1)!
    # For d != 0, there is NO v=0 term subtracted; instead v=0 IS included in the real-space sum!
    # Check: int_alpha^inf Theta_d(t) t^(s-1) dt has NO -1 subtraction; int_0^alpha V^(-1) t^(s-5/2) (1 + sum_{g!=0} cos(2pi g.d) e^{-pi |g|^2/t}) dt
    #   gives V^(-1) * alpha^(s-3/2)/(s-3/2) = -V^(-1)*alpha^(s-3/2)/(3/2-s) for ALL d!
    real_sum = arb(0)
    recip_sum = arb(0)
    min_r_bdy = None
    min_g_bdy = None

    # Precompute unique shifts with multiplicity (for speed)
    shift_mult = {}
    for a in range(M):
        for b in range(M):
            if a == b:
                key = (0, 0, 0)
            else:
                key = (a, b)
            shift_mult[key] = shift_mult.get(key, 0) + 1

    def shift_vec(key):
        if key == (0, 0, 0):
            return [arb(0), arb(0), arb(0)]
        a, b = key
        return [basis_shifts[a][c] - basis_shifts[b][c] for c in range(3)]

    # Real-space sum over lattice vectors
    for i in range(-R_cut, R_cut + 1):
        for j in range(-R_cut, R_cut + 1):
            for k in range(-R_cut, R_cut + 1):
                on_bdy = (abs(i) == R_cut) or (abs(j) == R_cut) or (abs(k) == R_cut)
                v = vec(basis, i, j, k)
                for key, mult in shift_mult.items():
                    if key == (0, 0, 0) and i == 0 and j == 0 and k == 0:
                        continue
                    sv = shift_vec(key)
                    dx0 = v[0] + sv[0]
                    dx1 = v[1] + sv[1]
                    dx2 = v[2] + sv[2]
                    r2 = dx0 * dx0 + dx1 * dx1 + dx2 * dx2
                    assert r2.is_finite() and float(r2) > 0.0, f"Invalid r2={r2}"
                    if on_bdy and (min_r_bdy is None or float(r2) < float(min_r_bdy)):
                        min_r_bdy = r2
                    x_arg = pi_a * alpha * r2
                    assert x_arg.is_finite(), f"Non-finite x_arg={x_arg}"
                    if float(x_arg) < 220.0:
                        term = ((pi_a * r2) ** (-s)) * gamma_inc_upper(s, x_arg)
                        assert term.is_finite(), f"Non-finite real term={term}"
                        real_sum += arb(mult) * term

    # Reciprocal-space sum
    s_dual = arb(3) / arb(2) - s
    for i in range(-G_cut, G_cut + 1):
        for j in range(-G_cut, G_cut + 1):
            for k in range(-G_cut, G_cut + 1):
                if i == 0 and j == 0 and k == 0:
                    continue
                on_bdy = (abs(i) == G_cut) or (abs(j) == G_cut) or (abs(k) == G_cut)
                g = vec(dual_basis, i, j, k)
                g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2]
                assert g2.is_finite() and float(g2) > 0.0, f"Invalid g2={g2}"
                if on_bdy and (min_g_bdy is None or float(g2) < float(min_g_bdy)):
                    min_g_bdy = g2
                y_arg = pi_a * g2 / alpha
                assert y_arg.is_finite(), f"Non-finite y_arg={y_arg}"
                if float(y_arg) < 220.0:
                    # Structure factor sum_{a,b} cos(2*pi*g.(r_a - r_b)) = |sum_a exp(2*pi*i*g.r_a)|^2
                    re_sf = arb(0)
                    im_sf = arb(0)
                    for a in range(M):
                        ang = arb(2) * pi_a * (g[0] * basis_shifts[a][0] + g[1] * basis_shifts[a][1] + g[2] * basis_shifts[a][2])
                        re_sf += ang.cos()
                        im_sf += ang.sin()
                    sf2 = re_sf * re_sf + im_sf * im_sf
                    term = sf2 * ((pi_a * g2) ** (-s_dual)) * gamma_inc_upper(s_dual, y_arg)
                    assert term.is_finite(), f"Non-finite recip term={term}"
                    recip_sum += term / vol_cell

    # Constant pole terms
    zero_term = -(alpha**s) / s * arb(M) - (alpha ** (s - arb(3) / arb(2))) / (arb(3) / arb(2) - s) * arb(M)
    total = (zero_term + real_sum + recip_sum) * (pi_a**s) / (s.gamma() * arb(M))

    # Rigorous analytic Ewald tail bound via Gram-matrix lambda_min, shell count 24k^2+2 <= 26k^2,
    # Gamma(a, x) <= 2*x^(a-1)*exp(-x) for x >= max(1, 2*(a-1)), and geometric ratio <= 1/2.
    def _tail_upper(lat_b: list[list[arb]], a_ord: float, scale_fac: float, n_cut: int, d_max: float) -> float:
        lam_lb = _gram_lam_min_lb(lat_b)
        k0 = n_cut + 1
        rk = math.sqrt(lam_lb) * k0 - d_max
        rk1 = math.sqrt(lam_lb) * (k0 + 1) - d_max
        assert rk > 0.0, f"Cutoff n_cut={n_cut} too small for d_max={d_max}"
        xk = scale_fac * rk * rk
        xk1 = scale_fac * rk1 * rk1
        assert xk >= max(1.0, 2.0 * (a_ord - 1.0)), f"Incomplete gamma bound invalid at x={xk}, a={a_ord}"
        ratio = (((k0 + 1) / k0) ** 2) * math.exp(-(xk1 - xk))
        assert ratio <= 0.5, f"Geometric tail ratio {ratio} > 0.5 at n_cut={n_cut}"
        # (pi * r_k^2)^(-a_ord) * 2 * (scale_fac * r_k^2)^(a_ord - 1) * exp(-xk)
        # where scale_fac = pi * alpha (real) or pi / alpha (recip), so (scale_fac/pi) = alpha (real) or 1/alpha (recip)
        al_eff = scale_fac / math.pi
        per_vec = (2.0 * (al_eff ** (a_ord - 1.0)) / (math.pi * rk * rk)) * math.exp(-xk)
        return 2.0 * (26.0 * k0 * k0) * per_vec

    d_max = 0.0
    for a in range(M):
        for b in range(M):
            d2 = sum(float(basis_shifts[a][c] - basis_shifts[b][c]) ** 2 for c in range(3))
            d_max = max(d_max, math.sqrt(d2))

    s_f = float(s)
    sd_f = float(s_dual)
    al_f = float(alpha)
    tail_r_sum = (M * M) * _tail_upper(basis, s_f, math.pi * al_f, R_cut, d_max)
    tail_g_sum = M * _tail_upper(dual_basis, sd_f, math.pi / al_f, G_cut, 0.0)
    # Explicit upper bound for any terms skipped inside the box with x_arg >= 220 or y_arg >= 220
    n_box_r = ((2 * R_cut + 1) ** 3) * (M * M)
    n_box_g = ((2 * G_cut + 1) ** 3) * M
    skip_r = n_box_r * (2.0 * (al_f ** s_f) / 220.0) * math.exp(-220.0)
    skip_g = n_box_g * (2.0 * (al_f ** (-sd_f)) / 220.0) * math.exp(-220.0)
    pref_f = float((pi_a**s) / (s.gamma() * arb(M))) + float(((pi_a**s) / (s.gamma() * arb(M))).rad())
    err_bound_f = pref_f * (tail_r_sum + tail_g_sum + skip_r + skip_g) * 1.01
    # Guard against underflow losing nonzero bound in extreme cases
    err_bound = arb(err_bound_f)
    total_certified = total + err_bound * arb(0, 1)
    tail_r = float(math.exp(-float(pi_a * alpha * min_r_bdy)))
    tail_g = float(math.exp(-float(pi_a * min_g_bdy / alpha)))
    return total_certified, {
        "exp_tail_real": f"{tail_r:.2e}",
        "exp_tail_recip": f"{tail_g:.2e}",
        "arb_rad_before_tail": arb_rad_str(total),
        "arb_rad_certified": arb_rad_str(total_certified),
    }


def theta_value(basis: list[list[arb]], alpha: arb, R_cut: int) -> arb:
    """Compute Theta(alpha, L) = sum_{v in L} exp(-pi*alpha*|v|^2) with tail bound."""
    pi_a = arb.pi()
    s = arb(0)
    min_r2 = None
    for i in range(-R_cut, R_cut + 1):
        for j in range(-R_cut, R_cut + 1):
            for k in range(-R_cut, R_cut + 1):
                v0 = arb(i) * basis[0][0] + arb(j) * basis[1][0] + arb(k) * basis[2][0]
                v1 = arb(i) * basis[0][1] + arb(j) * basis[1][1] + arb(k) * basis[2][1]
                v2 = arb(i) * basis[0][2] + arb(j) * basis[1][2] + arb(k) * basis[2][2]
                r2 = v0 * v0 + v1 * v1 + v2 * v2
                if abs(i) == R_cut or abs(j) == R_cut or abs(k) == R_cut:
                    if min_r2 is None or float(r2) < float(min_r2):
                        min_r2 = r2
                arg = pi_a * alpha * r2
                if float(arg) < 220.0:
                    s += (-arg).exp()
    lam_lb = _gram_lam_min_lb(basis)
    k0 = R_cut + 1
    xk = math.pi * float(alpha) * lam_lb * k0 * k0
    xk1 = math.pi * float(alpha) * lam_lb * (k0 + 1) * (k0 + 1)
    assert (((k0 + 1) / k0) ** 2) * math.exp(-(xk1 - xk)) <= 0.5
    tail_f = (2.0 * (26.0 * k0 * k0) * math.exp(-xk) + ((2 * R_cut + 1) ** 3) * math.exp(-220.0)) * 1.01
    return s + arb(tail_f) * arb(0, 1)


def dual_basis_3d(b: list[list[arb]]) -> list[list[arb]]:
    """Compute dual lattice basis satisfying b_i . d_j = delta_{ij}."""
    def cross(u, v):
        return [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    def dot(u, v):
        return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
    det = dot(b[0], cross(b[1], b[2]))
    return [
        [c / det for c in cross(b[1], b[2])],
        [c / det for c in cross(b[2], b[0])],
        [c / det for c in cross(b[0], b[1])],
    ]


def build_lattices():
    """Return unit-density (1 particle per unit volume) bases and shifts."""
    z = arb(0)
    o = arb(1)
    # 1. SC: a = 1, V = 1
    sc = [[o, z, z], [z, o, z], [z, z, o]]
    # 2. BCC: conventional cube a = 2^(1/3) (2 atoms per cube -> V_prim = 1)
    ab = arb(2) ** (arb(1) / arb(3))
    h = ab / arb(2)
    bcc = [[h, h, -h], [-h, h, h], [h, -h, h]]
    # 3. FCC: conventional cube a = 4^(1/3) (4 atoms per cube -> V_prim = 1)
    af = arb(4) ** (arb(1) / arb(3))
    hf = af / arb(2)
    fcc = [[z, hf, hf], [hf, z, hf], [hf, hf, z]]
    # 4. HCP (ideal c/a = sqrt(8/3)): 2 atoms per cell, V_cell = (sqrt(3)/2) * a^2 * c = 2
    def make_hcp(gamma_ca: arb):
        # (sqrt(3)/2) * gamma_ca * a^3 = 2 => a = (4 / (sqrt(3)*gamma_ca))^(1/3)
        a = (arb(4) / (arb(3).sqrt() * gamma_ca)) ** (arb(1) / arb(3))
        c = gamma_ca * a
        basis = [
            [a, z, z],
            [a / arb(2), a * arb(3).sqrt() / arb(2), z],
            [z, z, c],
        ]
        shifts = [
            [z, z, z],
            [a / arb(2), a / (arb(2) * arb(3).sqrt()), c / arb(2)],
        ]
        return basis, shifts
    hcp_ideal, hcp_ideal_sh = make_hcp((arb(8) / arb(3)).sqrt())
    # 5. Diamond: 8 atoms per conv cube -> V_prim = 2, 2-atom basis => a = 8^(1/3) = 2
    ad = arb(2)
    hd = ad / arb(2)
    dia = [[z, hd, hd], [hd, z, hd], [hd, hd, z]]
    dia_sh = [[z, z, z], [ad / arb(4), ad / arb(4), ad / arb(4)]]

    # 6. BCT Bain path: c/a_conv = gamma; V_prim = 1 (2 atoms per conv tetragonal cell => a^2*c = 2)
    def make_bct(gamma_bct: arb):
        # gamma_bct = 1 -> BCC; gamma_bct = sqrt(2) -> FCC; gamma_bct = 2^(1/2)? Check:
        # Conv BCT with 2 atoms at (0,0,0) and (a/2,a/2,c/2):
        #   gamma = 1 => BCC
        #   gamma = sqrt(2) => FCC (a_fcc = sqrt(2)*a_bct = c_bct!)
        a = (arb(2) / gamma_bct) ** (arb(1) / arb(3))
        c = gamma_bct * a
        hb = a / arb(2)
        hc = c / arb(2)
        return [[hb, hb, -hc], [-hb, hb, hc], [hb, -hb, hc]]

    return {
        "SC": (sc, [[z, z, z]]),
        "BCC": (bcc, [[z, z, z]]),
        "FCC": (fcc, [[z, z, z]]),
        "HCP_ideal": (hcp_ideal, hcp_ideal_sh),
        "Diamond": (dia, dia_sh),
        "_make_hcp": make_hcp,
        "_make_bct": make_bct,
    }


def main() -> None:
    ctx.dps = 80
    pi_a = arb.pi()
    lats = build_lattices()
    rs_factor = (arb(3) / (arb(4) * pi_a)) ** (arb(1) / arb(3))  # r_s = (3/(4*pi))^(1/3) for unit density
    # Madelung constant alpha_M in Wigner energy e_M = -alpha_M / r_s (in Rydberg: -2*alpha_M/r_s = -1.79186/r_s)
    # E_per_particle (Hartree) = (1/2) * E(L, 1/2) = -(alpha_M / r_s) => alpha_M = -(1/2) * r_s * E(L, 1/2)
    # Wait: E(L, 1/2) = -1.44423... * 2 = -2.88846... (check Lewin 2022: -zeta_BCC(1) = 1.44423... where zeta = 1/2 E!)
    # Check Wigner Ry constant: 2 * alpha_M = -r_s * E(L, 1/2) = 1.79185851... !
    # Since r_s = (3/(4*pi))^(1/3) = 0.62035049..., 0.62035049 * 2.8884615 = 1.79185851! EXACT!

    exponents = [
        ("s_0p5_coulomb", arb(1) / arb(2), "r^-1"),
        ("s_0p75_selfdual", arb(3) / arb(4), "r^-3/2"),
        ("s_3_london", arb(3), "r^-6"),
        ("s_3p5_brezis_lieb", arb(7) / arb(2), "r^-7"),
    ]

    table = {}
    for name in ["SC", "BCC", "FCC", "HCP_ideal", "Diamond"]:
        b, sh = lats[name]
        db = dual_basis_3d(b)
        entry = {}
        for key, s_val, label in exponents:
            alpha = arb("1.0")
            Rc, Gc = 9, 9
            if name == "BCC":
                Rc, Gc = 11, 10
            elif name == "FCC":
                Rc, Gc = 10, 11
            elif name == "HCP_ideal":
                Rc, Gc = 13, 10
                alpha = arb("0.56")
            elif name == "Diamond":
                Rc, Gc = 11, 11
                alpha = arb("0.62")
            # For s > 3/2, larger alpha converges even faster, alpha=1.0 still gives <1e-65!
            E_val, meta = ewald_epstein_zeta(b, db, s_val, alpha, Rc, Gc, sh)
            row = {
                "E_L_s": arb_str(E_val, 60),
                "zeta_L_2s": arb_str(E_val / arb(2), 60),
                "arb_rad": meta["arb_rad_certified"],
                "exp_tail_real": meta["exp_tail_real"],
                "exp_tail_recip": meta["exp_tail_recip"],
            }
            if key == "s_0p5_coulomb":
                alpha_Ha = -arb("0.5") * rs_factor * E_val
                row["madelung_Ha_r_s"] = arb_str(alpha_Ha, 60)
                row["madelung_Ry_r_s"] = arb_str(arb(2) * alpha_Ha, 60)
            entry[key] = row
        table[name] = entry

    # Exact self-duality verification at s = 3/4 (2s = 3/2): BCC* = FCC => E(BCC, 3/4) == E(FCC, 3/4)
    # Wait: check E(L, 3/4) directly from table AND verify Theta(1, BCC) == Theta(1, FCC) (Luo-Wei Eq. 1.9!)
    E_bcc_sd = arb(table["BCC"]["s_0p75_selfdual"]["E_L_s"])
    E_fcc_sd = arb(table["FCC"]["s_0p75_selfdual"]["E_L_s"])
    sd_diff = abs(E_bcc_sd - E_fcc_sd)
    sd_diff_ub = float(sd_diff) + float(sd_diff.rad())
    assert sd_diff_ub < 1e-55, f"Self-duality violated: {sd_diff}"

    theta_bcc_1 = theta_value(lats["BCC"][0], arb(1), 11)
    theta_fcc_1 = theta_value(lats["FCC"][0], arb(1), 11)
    theta_sc_1 = theta_value(lats["SC"][0], arb(1), 11)
    theta_sd_diff = abs(theta_bcc_1 - theta_fcc_1)
    theta_sd_ub = float(theta_sd_diff) + float(theta_sd_diff.rad())
    assert theta_sd_ub < 1e-55

    # Also verify exact ordering inequalities using certified midpoints & gaps
    def val(name, key):
        return arb(table[name][key]["E_L_s"])

    coul_order = sorted(["SC", "BCC", "FCC", "HCP_ideal", "Diamond"], key=lambda n: float(val(n, "s_0p5_coulomb")))
    r7_order = sorted(["SC", "BCC", "FCC", "HCP_ideal", "Diamond"], key=lambda n: float(val(n, "s_3p5_brezis_lieb")))
    assert coul_order[0] == "BCC" and coul_order[1] == "FCC" or coul_order[0] == "BCC"
    assert r7_order[0] in ("FCC", "HCP_ideal")

    # Verify HCP vs FCC at 2s=1 and 2s=7 (check optimal c/a too!)
    hcp_opt_checks = {}
    make_hcp = lats["_make_hcp"]
    for key, s_val in [("s_0p5_coulomb", arb(1) / arb(2)), ("s_3p5_brezis_lieb", arb(7) / arb(2))]:
        pts = []
        for g_str in ["1.60", "1.62", "1.632993161855452", "1.64", "1.66"]:
            b, sh = make_hcp(arb(g_str))
            db = dual_basis_3d(b)
            ev, _ = ewald_epstein_zeta(b, db, s_val, arb("0.56"), 10, 8, sh)
            pts.append({"c_over_a": float(g_str), "E_L_s": arb_str(ev, 25)})
        hcp_opt_checks[key] = pts

    # Bain path curve connecting BCC (gamma=1) -> FCC (gamma=sqrt(2)) at s=1/2 and s=7/2
    make_bct = lats["_make_bct"]
    bain_path = []
    for g_val in [1.0, 1.05, 1.15, 1.25, 1.35, 1.4142135623730951, 1.5]:
        b = make_bct(arb(str(g_val)))
        db = dual_basis_3d(b)
        e1, _ = ewald_epstein_zeta(b, db, arb(1) / arb(2), arb("1.0"), 11, 11)
        e7, _ = ewald_epstein_zeta(b, db, arb(7) / arb(2), arb("1.0"), 11, 11)
        bain_path.append({"c_over_a_bct": g_val, "E_s0p5": arb_str(e1, 20), "E_s3p5": arb_str(e7, 20)})

    # Compute exact gaps
    bcc_fcc_coul_abs = val("FCC", "s_0p5_coulomb") - val("BCC", "s_0p5_coulomb")
    bcc_fcc_coul_rel = bcc_fcc_coul_abs / abs(val("BCC", "s_0p5_coulomb"))
    fcc_hcp_r7_abs = val("HCP_ideal", "s_3p5_brezis_lieb") - val("FCC", "s_3p5_brezis_lieb")
    fcc_bcc_r7_abs = val("BCC", "s_3p5_brezis_lieb") - val("FCC", "s_3p5_brezis_lieb")

    # Sanity check against known Wigner constants
    assert abs(float(arb(table["BCC"]["s_0p5_coulomb"]["madelung_Ry_r_s"])) - 1.79185851) < 1e-7
    assert abs(float(arb(table["FCC"]["s_0p5_coulomb"]["madelung_Ry_r_s"])) - 1.79174723) < 1e-7
    assert abs(float(arb(table["SC"]["s_0p5_coulomb"]["madelung_Ry_r_s"])) - 1.76011888) < 1e-7

    # Also compute exact E(L, 1/2) cross-check at different Ewald parameter alpha=0.6 vs 1.0 vs 1.4!
    alpha_checks = []
    b_bcc, _ = lats["BCC"]
    db_bcc = dual_basis_3d(b_bcc)
    e_ref = val("BCC", "s_0p5_coulomb")
    for al_str in ["0.6", "1.0", "1.4"]:
        ev, meta = ewald_epstein_zeta(b_bcc, db_bcc, arb(1) / arb(2), arb(al_str), 11, 11)
        alpha_checks.append({"alpha": float(al_str), "diff_from_ref": f"{float(abs(ev - e_ref)):.3e}", "tail_r": meta["exp_tail_real"], "tail_g": meta["exp_tail_recip"]})

    # Verify exact Mellin analytic functional equation:
    # pi^(-s) Gamma(s) E(BCC, s) == pi^(-(3/2-s)) Gamma(3/2-s) E(FCC, 3/2-s) at s=1/2 -> s_dual=1!
    e_fcc_s1, _ = ewald_epstein_zeta(lats["FCC"][0], dual_basis_3d(lats["FCC"][0]), arb(1), arb(1), 10, 11)
    lhs_fe = (pi_a ** (-arb("0.5"))) * (arb("0.5").gamma()) * val("BCC", "s_0p5_coulomb")
    rhs_fe = (pi_a ** (-arb(1))) * (arb(1).gamma()) * e_fcc_s1
    fe_err = abs(lhs_fe - rhs_fe)
    fe_err_ub = float(fe_err) + float(fe_err.rad())
    assert fe_err_ub < 1e-55, f"Functional eq mismatch: {fe_err}"

    payload = {
        "theorem": "T4",
        "title": "Rigorous Arb-Enclosed 3D Epstein Zeta / Madelung Atlas, Self-Duality, and Pairwise Benchmarks",
        "credits": [
            "Sarnak & Stroembergsson (2006), Invent. Math. 165, 115-151",
            "Luo & Wei (2026), arXiv:2609.17356v1 (15 Sep 2026): global minimality of FCC (s>3/2) and Theta(alpha, L)",
            "Late-2026 completion of renormalized range 0 < s < 3/2",
        ],
        "precision_dps": 80,
        "lattices": table,
        "orderings": {
            "coulomb_2s_1": coul_order,
            "brezis_lieb_pairwise_2s_7": r7_order,
        },
        "gaps": {
            "BCC_vs_FCC_coulomb_abs": arb_str(bcc_fcc_coul_abs, 25),
            "BCC_vs_FCC_coulomb_rel": f"{float(bcc_fcc_coul_rel):.12e}",
            "FCC_vs_HCP_ideal_r7_abs": arb_str(fcc_hcp_r7_abs, 25),
            "FCC_vs_BCC_r7_abs": arb_str(fcc_bcc_r7_abs, 25),
            "self_duality_2s_1p5_BCC_minus_FCC": f"{sd_diff_ub:.3e}",
            "theta_1_BCC": arb_str(theta_bcc_1, 60),
            "theta_1_FCC": arb_str(theta_fcc_1, 60),
            "theta_1_SC": arb_str(theta_sc_1, 60),
            "theta_1_BCC_minus_FCC": f"{theta_sd_ub:.3e}",
            "functional_eq_BCC_0p5_vs_FCC_1_err": f"{fe_err_ub:.3e}",
        },
        "ewald_alpha_invariance": alpha_checks,
        "hcp_ca_scan": hcp_opt_checks,
        "bain_path": bain_path,
    }
    digest = write_json(OUT, payload)
    print(f"[T4] wrote {OUT} sha256={digest}")
    print(f"[T4] Coulomb order (2s=1): {coul_order}")
    print(f"[T4] r^-7 order    (2s=7): {r7_order}")
    print(f"[T4] BCC Ry={table['BCC']['s_0p5_coulomb']['madelung_Ry_r_s'][:20]} FCC Ry={table['FCC']['s_0p5_coulomb']['madelung_Ry_r_s'][:20]}")
    print(f"[T4] BCC-FCC rel (2s=1) = {payload['gaps']['BCC_vs_FCC_coulomb_rel']}, sd_err={payload['gaps']['self_duality_2s_1p5_BCC_minus_FCC']}")


if __name__ == "__main__":
    main()
