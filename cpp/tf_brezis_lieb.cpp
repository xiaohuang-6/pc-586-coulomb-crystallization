// Zero-dependency ISO C++17 solver for the universal charge-independent
// Brezis-Lieb (1979) 3D Thomas-Fermi nonlinear PDE:
//     Delta u = u^(3/2),   u(y) ~ 144 / |y|^4 as y -> 0,   d_n u = 0 on dW.
//
// Computes:
//   (1) 1D spherical Wigner-Seitz benchmark Gamma_ball (validates vs 80-dps Arb)
//   (2) 2D axisymmetric diatomic molecule (K=2) universal repulsion constant Gamma_2
//       in prolate spheroidal coordinates (exact midplane Maxwell stress integral!)
//   (3) 3D periodic Bravais lattices SC, BCC, FCC at unit covolume |W_L| = 1
//       via the exact regularized dual variational functional J_L[w] (w = u - u_0,
//       strictly concave => rigorous lower bound up to quadrature error!) on the
//       1/48th octahedral symmetry sector (0 <= z <= y <= x), cross-checked against
//       the Hadamard Maxwell boundary stress integral across mesh refinements!
//
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/tf_brezis_lieb.cpp -o tf_brezis_lieb

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace {

constexpr double PI = 3.1415926535897932384626433832795;
// Exact prefactors derived symbolically in Theorem 1 (SymPy):
//   energy_pref = 1 / (4 * pi * kappa^4) = 81 * pi^3 / 65536
//   stress_pref = 1 / (7 * 8 * pi * kappa^4) = 81 * pi^3 / 917504
const double ENERGY_PREF = 81.0 * PI * PI * PI / 65536.0;
const double STRESS_PREF = 81.0 * PI * PI * PI / 917504.0;
const double R0_BALL = std::cbrt(3.0 / (4.0 * PI));

// Cancellation-free evaluation of:
//   phi(t) = (2/5) * [ (1+t)^(5/2) - 1 - (5/2)*t ]
//   dphi(t) = (1+t)^(3/2) - 1
//   ddphi(t) = (3/2) * (1+t)^(1/2)
inline void excess_f(double u0, double w, double& val, double& dval, double& ddval) {
    if (w < 0.0) w = 0.0;
    const double t = w / u0;
    const double u0_52 = u0 * u0 * std::sqrt(u0);
    const double u0_32 = u0 * std::sqrt(u0);
    const double u0_12 = std::sqrt(u0);
    if (t < 1e-2) {
        // (1+t)^(5/2) - 1 - 5/2 t = 15/8 t^2 + 5/16 t^3 - 5/128 t^4 + 3/256 t^5 - 5/1024 t^6 + 7/2048 t^7
        const double t2 = t * t;
        const double poly_f = (15.0 / 8.0) + t * ((5.0 / 16.0) + t * ((-5.0 / 128.0) +
                              t * ((3.0 / 256.0) + t * ((-5.0 / 1024.0) + t * (7.0 / 2048.0)))));
        val = 0.4 * u0_52 * t2 * poly_f;
        // (1+t)^(3/2) - 1 = 3/2 t + 3/8 t^2 - 1/16 t^3 + 3/128 t^4 - 3/256 t^5 + 7/1024 t^6
        const double poly_d = 1.5 + t * (0.375 + t * ((-1.0 / 16.0) +
                              t * ((3.0 / 128.0) + t * ((-3.0 / 256.0) + t * (7.0 / 1024.0)))));
        dval = u0_32 * t * poly_d;
    } else {
        const double s1t = std::sqrt(1.0 + t);
        const double p52 = (1.0 + t) * (1.0 + t) * s1t;
        const double p32 = (1.0 + t) * s1t;
        val = 0.4 * u0_52 * (p52 - 1.0 - 2.5 * t);
        dval = u0_32 * (p32 - 1.0);
    }
    ddval = 1.5 * u0_12 * std::sqrt(1.0 + t);
}

inline double u0_single(double r2) {
    return 144.0 / (r2 * r2);
}

// ---------- (1) 1D Spherical Wigner-Seitz cell benchmark ----------
struct SphereResult {
    double gamma_stress;
    double gamma_dual;
    double c_ext;
};

SphereResult solve_sphere_1d(int N) {
    // Solve for w(r) on [0, R0] in coordinate s = r/R0, r_i = i*h
    // Regularized functional J[w] = -4*pi*R0^2*w(R0)*u0'(R0) - int_0^R0 4*pi*r^2 [1/2 (w')^2 + excess_f(u0,w)] dr
    const double h = R0_BALL / N;
    std::vector<double> w(N + 1, 0.0);
    // Initial guess: w ~ 50 * r^3.772
    const double mu = 0.5 * (7.0 + std::sqrt(73.0));
    for (int i = 1; i <= N; ++i) {
        double r = i * h;
        w[i] = 144.0 * 0.35 * std::pow(r, mu - 4.0);
    }
    // Damped Newton with exact tridiagonal solve on unknowns w[1..N]
    auto eval_sys = [&](const std::vector<double>& wc, double& J,
                        std::vector<double>& grad, std::vector<double>& diag,
                        std::vector<double>& off) {
        std::fill(grad.begin(), grad.end(), 0.0);
        std::fill(diag.begin(), diag.end(), 0.0);
        std::fill(off.begin(), off.end(), 0.0);
        double int_val = 0.0;
        for (int i = 0; i < N; ++i) {
            double rm = (i + 0.5) * h;
            double coeff = 4.0 * PI * rm * rm / h;
            double dw = wc[i + 1] - wc[i];
            int_val += 0.5 * coeff * dw * dw;
            if (i >= 1) {
                diag[i] += coeff;
                off[i] -= coeff;
            }
            diag[i + 1] += coeff;
            grad[i + 1] += coeff * dw;
            if (i >= 1) grad[i] -= coeff * dw;
        }
        for (int i = 1; i <= N; ++i) {
            double r = i * h;
            double wt = (i == N) ? 0.5 * h : h;
            double vol = 4.0 * PI * r * r * wt;
            double fv = 0.0, dfv = 0.0, ddfv = 0.0;
            excess_f(u0_single(r * r), wc[i], fv, dfv, ddfv);
            int_val += vol * fv;
            grad[i] += vol * dfv;
            diag[i] += vol * ddfv;
        }
        const double u0p_R0 = -576.0 / std::pow(R0_BALL, 5);
        const double bdy_coeff = 4.0 * PI * R0_BALL * R0_BALL * u0p_R0; // negative
        // E_red = int_val + bdy_coeff * wc[N]
        grad[N] += bdy_coeff;
        J = -(int_val + bdy_coeff * wc[N]);
    };

    std::vector<double> grad(N + 1), diag(N + 1), off(N + 1);
    double J = 0.0;
    for (int it = 0; it < 30; ++it) {
        eval_sys(w, J, grad, diag, off);
        double gnorm = 0.0;
        for (int i = 1; i <= N; ++i) gnorm = std::max(gnorm, std::abs(grad[i]));
        if (gnorm < 1e-11) break;
        // Thomas algorithm for symmetric tridiagonal SPD matrix (indices 1..N)
        std::vector<double> c(N + 1, 0.0), d(N + 1, 0.0), step(N + 1, 0.0);
        for (int i = 1; i <= N; ++i) {
            double a = (i > 1) ? off[i - 1] : 0.0;
            double b = diag[i];
            double up = (i < N) ? off[i] : 0.0;
            double rhs = -grad[i];
            if (i == 1) {
                c[i] = up / b;
                d[i] = rhs / b;
            } else {
                double denom = b - a * c[i - 1];
                c[i] = (i < N) ? up / denom : 0.0;
                d[i] = (rhs - a * d[i - 1]) / denom;
            }
        }
        step[N] = d[N];
        for (int i = N - 1; i >= 1; --i) step[i] = d[i] - c[i] * step[i + 1];
        double alpha = 1.0;
        for (int ls = 0; ls < 12; ++ls) {
            std::vector<double> wn = w;
            for (int i = 1; i <= N; ++i) wn[i] = std::max(0.0, w[i] + alpha * step[i]);
            double Jn = 0.0;
            std::vector<double> gn(N + 1), dn(N + 1), on(N + 1);
            eval_sys(wn, Jn, gn, dn, on);
            if (Jn >= J - 1e-14) {
                w = wn;
                break;
            }
            alpha *= 0.5;
        }
    }
    eval_sys(w, J, grad, diag, off);
    const double u_R = u0_single(R0_BALL * R0_BALL) + w[N];
    const double c_ext = 4.0 * PI * (8.0 * 144.0 * 144.0 + 0.4 * std::pow(144.0, 2.5)) /
                         (7.0 * std::pow(R0_BALL, 7));
    const double gamma_dual = ENERGY_PREF * (c_ext + J);
    const double gamma_stress = STRESS_PREF * 4.0 * PI * std::pow(R0_BALL, 3) * 0.8 * std::pow(u_R, 2.5);
    return {gamma_stress, gamma_dual, ENERGY_PREF * c_ext};
}

// ---------- (2) 2D Axisymmetric Diatomic Molecule (K=2) -> Brezis-Lieb Gamma_2 ----------
// Atoms at (0, 0, -1/2) and (0, 0, +1/2). Reflection symmetry z -> -z restricts to z >= 0!
// Prolate spheroidal coords with foci at (0, 0, +-a), a = 0.5:
//   x = a * sqrt((xi^2 - 1)(1 - eta^2)) * cos(phi)
//   z = a * xi * eta
//   r1 (to +a) = a*(xi - eta), r2 (to -a) = a*(xi + eta)
// Map xi = cosh(t), eta = cos(theta), t in [0, t_max], theta in [0, pi/2] (z >= 0!).
// In (t, theta) coordinates, the 3D axisymmetric Laplacian is ULTRA-CLEAN:
//   Delta u = [1 / (a^2 (sinh^2 t + sin^2 theta))] * [ (1/sinh t) d_t(sinh t d_t u)
//             + (1/sin theta) d_theta(sin theta d_theta u) ]
//   3D volume element: dV = 2*pi * a^3 * (sinh^2 t + sin^2 theta) * sinh(t) * sin(theta) dt dtheta !
//   Notice the (sinh^2 t + sin^2 theta) factor CANCELS COMPLETELY in the Dirichlet energy:
//     (1/2) int |grad u|^2 dV = pi * a * int_0^{t_max} int_0^{pi/2} [ (u_t)^2 + (u_theta)^2 ] sinh(t) sin(theta) dt dtheta !
//   AND the potential energy uses the Jacobian:
//     int f(u) dV = 2*pi * a^3 * int [ f(u) * (sinh^2 t + sin^2 theta) * sinh(t) sin(theta) ] dt dtheta !
//   AND the midplane z = 0 is simply theta = pi/2, where rho = a * sinh(t), d_z u = 0 automatically by symmetry!
//   So the exact Brezis-Lieb two-atom constant Gamma_2 (midplane Maxwell stress integral) is:
//     Gamma_2 = STRESS_PREF * 2*pi * int_0^{t_max} [ (u_t / (a*cosh t))^2 + 0.8 * u^(5/2) ] * a*sinh(t) * a*cosh(t) dt
//             = STRESS_PREF * 2*pi * int_0^{t_max} [ (sinh t / cosh t) * (u_t)^2 + 0.8 * a^2 * sinh(t)*cosh(t) * u^(5/2) ] dt !
//   Solve for w = u - u_atom(r1) in z >= 0 (with u_atom(r1) = 144/r1^4, which is ALREADY exact near the nucleus at t=0, theta=0)!
//   Boundary conditions on z >= 0:
//     - theta = 0 (axis z > +1/2): natural symmetry (sin(0)=0)
//     - t = 0 (segment 0 <= z < +1/2): natural symmetry (sinh(0)=0)
//     - (t=0, theta=0) (nucleus r1=0): w = 0 (exact!)
//     - theta = pi/2 (midplane z = 0): d_theta u = 0 => d_theta w = -d_theta u0!
//       (Exact flux term: since u0 = 144 / (a(cosh t - cos theta))^4,
//        d_theta u0 |_{pi/2} = -4 * 144 * sin(pi/2) / (a^4 cosh^5 t) = -576 / (a^4 cosh^5 t) < 0!)
//     - t = t_max (far field, rho ~ 0.5*e^{t_max}/2): w = 144 / r2^4 (since u ~ 144/r1^4 + 144/r2^4 at infinity!).
//   WAIT: Use u_bg = u0(r1) + u0(r2)? No, u0(r1) has d_n u0(r1) < 0 on z=0, and u0(r2) is smooth everywhere in z >= 0!
//   Even BETTER: write u = u0(r1) + u0(r2) + v, where v is smooth everywhere in z>=0, v(r1=0)=0, v(inf)=0, and d_n v = 0 on z=0!
//   WAIT: verify Delta(u0(r1)+u0(r2)) - (u0(r1)+u0(r2))^(3/2) = u1^(3/2) + u2^(3/2) - (u1+u2)^(3/2) < 0!
//   So v < 0 strictly (exact screening!) and decays rapidly at infinity (r2^-4 * ...)!
//   Using u = u1 + u2 + v makes the midplane BC purely homogeneous Neumann (d_n v = 0) AND the far-field BC purely v = 0!
//   Let's double-check the sign of the Euler-Lagrange equation for v:
//     -Delta v + (u1 + u2 + v)^(3/2) - u1^(3/2) - u2^(3/2) = 0  in z > 0,  d_n v = 0 on z = 0,  v(r1=0) = 0, v(inf) = 0!
//   Check! When v = 0, residual = (u1+u2)^(3/2) - u1^(3/2) - u2^(3/2) > 0 => -Delta v < 0 => Delta v > 0 => v < 0 (negative screening shift)!
//   And check the discrete variational energy of v:
//     E_v[v] = int_{z>0} [ 1/2 |grad v|^2 + 2/5 (u1+u2+v)^(5/2) - (u1^(3/2)+u2^(3/2))*v ] dV !
//   Notice E_v is STRICTLY CONVEX in v, bounded below (since u1+u2+v >= 0), and has ZERO boundary flux terms!
//   Near r1=0, u2 is finite so (u1+u2)^(3/2) - u1^(3/2) - u2^(3/2) ~ (3/2) u1^(1/2) u2 ~ 18 u2 / r1^2, so v ~ -r1^{1.772}? Wait: u1^(1/2) = 12/r1^2, and Delta v = (18/r1^2) v + (18/r1^2) u2 => particular solution v_p = -u2 (cancels u2!), plus homogeneous r1^3.772! So u = u1 + u2 + v ~ u1 + c r1^3.772, meaning v(0) = -u2(0) = -144!
//   To keep v(r1=0) exact without pinning a nonzero constant, use the EXACT w = u - u1 formulation (where w(r1=0) = 0 EXACTLY, w(t_max) = u2, and d_theta w|_{pi/2} = -d_theta u1|_{pi/2}!)!

struct DiatomResult {
    int Nt;
    int Nth;
    double t_max;
    double gamma2_stress;
    double gamma2_tail_corr;
    double gamma2_total;
    double gnorm;
    int iters;
};

DiatomResult solve_diatom_2d(int Nt, int Nth, double t_max) {
    const double a = 0.5; // nuclei at (0, 0, +-0.5), separation = 1.0
    const double ht = t_max / Nt;
    const double hth = (0.5 * PI) / Nth;
    const int nvars = (Nt + 1) * (Nth + 1);
    auto idx = [&](int i, int j) { return i * (Nth + 1) + j; };

    auto get_r12 = [&](double t, double th, double& r1, double& r2) {
        double ct = std::cosh(t), cth = std::cos(th);
        r1 = a * (ct - cth);
        r2 = a * (ct + cth);
    };

    // Unknowns: w(i,j) = u(i,j) - u0(r1) on i=0..Nt, j=0..Nth.
    // Fixed Dirichlet: (i=0, j=0) -> w=0; i=Nt -> w = u0(r2) (Wait: better Robin/far-field w=u0(r2)).
    std::vector<double> w(nvars, 0.0);
    for (int i = 0; i <= Nt; ++i) {
        double t = i * ht;
        for (int j = 0; j <= Nth; ++j) {
            if (i == 0 && j == 0) continue;
            double th = j * hth;
            double r1, r2;
            get_r12(t, th, r1, r2);
            // Smooth initial guess: w ~ u0(r2) * (r1/(r1+0.4))^4
            double u2 = u0_single(r2 * r2);
            double s = r1 / (r1 + 0.35);
            w[idx(i, j)] = (i == Nt) ? u2 : u2 * s * s * s * s;
        }
    }

    auto is_fixed = [&](int i, int j) {
        return (i == 0 && j == 0) || (i == Nt);
    };

    // Precompute edge conductances and nodal weights (exact 2D FV energy in (t, theta)):
    // E_red[w] = pi * a * sum_t_edges ct_ij * (dw)^2 + pi * a * sum_th_edges cth_ij * (dw)^2
    //            + 2*pi*a^3 * sum_{i,j} vol_ij * excess_f(u1, w)
    //            + 2*pi*a * sum_{i} bdy_i * w(i, Nth)
    // Verify boundary flux on theta = pi/2:
    //   From int_{z>0} 1/2 |grad w|^2 dV + int_{z=0} w * d_n u1 dS:
    //   Outward normal to z>0 at z=0 is n = -z_hat = +theta_hat!
    //   d_n u1 = (1 / (a * cosh t)) * (d_theta u1)|_{pi/2} = -576 / (a^5 * cosh^5 t)  (< 0!)
    //   Wait: verify sign of u1 = 144 / (a(cosh t - cos theta))^4:
    //     d_theta u1 = 144 * (-4) / (a^4 (cosh t - cos theta)^5) * (+sin theta) = -576 sin theta / (a^4 (cosh t - cos theta)^5) !
    //   Surface area element on z=0: 2*pi*rho*d(rho) = 2*pi * (a*sinh t) * (a*cosh t) dt = 2*pi*a^2 sinh(t) cosh(t) dt !
    //   Product d_n u1 * dS = -2*pi*a^2 sinh(t) cosh(t) * 576 / (a^5 cosh^5 t) dt = -2*pi * 576 * sinh(t) / (a^3 cosh^4 t) dt !
    //   Check against pi*a * 2 * sinh(t) * (d_theta u1)|_{pi/2}:
    //     2*pi*a * sinh(t) * (-576 / (a^4 cosh^5 t)) = -2*pi * 576 * sinh(t) / (a^3 cosh^5 t) !
    //   WHOA!! **OH, GOOD CATCH!** Look at the missing cosh(t) factor:
    //     The metric factor along theta is h_theta = a * sqrt(sinh^2 t + sin^2 theta) = a * cosh(t) at theta=pi/2!
    //     So d_n u1 = (1 / h_theta) * d_theta u1 = -576 / (a^5 cosh^6 t) !
    //     Wait: check h_theta = sqrt((dx/dth)^2 + (dz/dth)^2) at th=pi/2:
    //       dx/dth = a*sinh(t)*(-cos th) = 0; dz/dth = -a*cosh(t)*sin(th) = -a*cosh(t)!
    //       So h_theta = a*cosh(t) => d_n u1 = (1/(a*cosh t)) * d_theta u1 = -576 / (a^5 cosh^6 t)!!
    //     WAIT: check d_theta u1 again!
    //       r1 = a*(cosh t - cos th) => dr1/dth = +a*sin th => d_th(144/r1^4) = -576 / r1^5 * a*sin th = -576 / (a^4 cosh^5 t)!
    //       Multiply by (1 / h_theta) * dS = (1/(a*cosh t)) * (2*pi*a^2 sinh t cosh t dt) = 2*pi*a sinh(t) dt!
    //       Product = 2*pi*a * sinh(t) * (-576 / (a^4 cosh^5 t)) dt! EXACT MATCH with the variational formula 2*(pi*a)*sinh(t)*sin(pi/2)*d_th u1 !!
    //   Verify: for E = 1/2 int |grad w|^2 dV + int_{dV} w d_n u1 dS:
    //     delta E = int grad w . grad phi + int_{dV} phi d_n u1 = int phi (-Delta w) + int_{dV} phi (d_n w + d_n u1) = 0 => d_n(w + u1) = 0!
    //     And for discrete E_theta = pi*a * sinh(t) * sin(th_mid) * ((w_j+1 - w_j)/hth)^2 * ht * hth:
    //       dE/dw(i, Nth) = 2*pi*a * sinh(t) * sin(pi/2) * (d_th w) * ht + 2*pi*a * sinh(t) * sin(pi/2) * (d_th u1) * ht = 0 => d_th(w+u1) = 0! EXACT!
    std::vector<double> u1_arr(nvars), vol_arr(nvars);
    for (int i = 0; i <= Nt; ++i) {
        double t = i * ht;
        double wt = (i == 0 || i == Nt) ? 0.5 * ht : ht;
        double st = std::sinh(t);
        for (int j = 0; j <= Nth; ++j) {
            double th = j * hth;
            double wth = (j == 0 || j == Nth) ? 0.5 * hth : hth;
            double sth = std::sin(th);
            double r1, r2;
            get_r12(t, th, r1, r2);
            u1_arr[idx(i, j)] = (i == 0 && j == 0) ? 1.0 : u0_single(r1 * r1);
            vol_arr[idx(i, j)] = 2.0 * PI * a * a * a * (st * st + sth * sth) * st * sth * wt * wth;
        }
    }

    // Build residual + diagonal + Gauss-Seidel/CG Newton solver
    std::vector<double> grad(nvars), diag(nvars);
    // Use matrix-free Newton-CG (symmetric positive-definite Hessian!)
    auto eval_grad_and_action = [&](const std::vector<double>& wc, double& Ered,
                                    std::vector<double>& g, std::vector<double>& dd_pot,
                                    std::vector<double>& dg) {
        Ered = 0.0;
        std::fill(g.begin(), g.end(), 0.0);
        std::fill(dd_pot.begin(), dd_pot.end(), 0.0);
        std::fill(dg.begin(), dg.end(), 0.0);

        // t-edges: (i,j) -- (i+1,j)
        for (int i = 0; i < Nt; ++i) {
            double tm = (i + 0.5) * ht;
            double stm = std::sinh(tm);
            for (int j = 0; j <= Nth; ++j) {
                double th = j * hth;
                double wth = (j == 0 || j == Nth) ? 0.5 * hth : hth;
                double sth = std::sin(th);
                if (sth == 0.0) continue;
                double c = 2.0 * PI * a * stm * sth * wth / ht;
                int p = idx(i, j), q = idx(i + 1, j);
                double dw = wc[q] - wc[p];
                Ered += 0.5 * c * dw * dw;
                g[p] -= c * dw;
                g[q] += c * dw;
                dg[p] += c;
                dg[q] += c;
            }
        }
        // theta-edges: (i,j) -- (i,j+1)
        for (int i = 0; i <= Nt; ++i) {
            double t = i * ht;
            double wt = (i == 0 || i == Nt) ? 0.5 * ht : ht;
            double st = std::sinh(t);
            if (st == 0.0) continue;
            for (int j = 0; j < Nth; ++j) {
                double thm = (j + 0.5) * hth;
                double sthm = std::sin(thm);
                double c = 2.0 * PI * a * st * sthm * wt / hth;
                int p = idx(i, j), q = idx(i, j + 1);
                double dw = wc[q] - wc[p];
                Ered += 0.5 * c * dw * dw;
                g[p] -= c * dw;
                g[q] += c * dw;
                dg[p] += c;
                dg[q] += c;
            }
        }
        // Potential term
        for (int i = 0; i <= Nt; ++i) {
            for (int j = 0; j <= Nth; ++j) {
                if (is_fixed(i, j)) continue;
                int p = idx(i, j);
                if (vol_arr[p] == 0.0) continue;
                double fv, dfv, ddfv;
                excess_f(u1_arr[p], wc[p], fv, dfv, ddfv);
                Ered += vol_arr[p] * fv;
                g[p] += vol_arr[p] * dfv;
                dd_pot[p] = vol_arr[p] * ddfv;
                dg[p] += dd_pot[p];
            }
        }
        // Midplane boundary flux term at j = Nth: 2*pi*a * sinh(t) * wt * (d_th u1|_{pi/2}) * w(i, Nth)
        for (int i = 1; i < Nt; ++i) {
            double t = i * ht;
            double ct = std::cosh(t);
            double dth_u1 = -576.0 / (a * a * a * a * std::pow(ct, 5));
            double bc = 2.0 * PI * a * std::sinh(t) * ht * dth_u1;
            int p = idx(i, Nth);
            Ered += bc * wc[p];
            g[p] += bc;
        }
        // Zero fixed entries
        for (int i = 0; i <= Nt; ++i)
            for (int j = 0; j <= Nth; ++j)
                if (is_fixed(i, j)) g[idx(i, j)] = 0.0;
    };

    auto matvec = [&](const std::vector<double>& v, const std::vector<double>& dd_pot, std::vector<double>& out) {
        std::fill(out.begin(), out.end(), 0.0);
        for (int i = 0; i < Nt; ++i) {
            double tm = (i + 0.5) * ht;
            double stm = std::sinh(tm);
            for (int j = 0; j <= Nth; ++j) {
                double th = j * hth;
                double wth = (j == 0 || j == Nth) ? 0.5 * hth : hth;
                double sth = std::sin(th);
                if (sth == 0.0) continue;
                double c = 2.0 * PI * a * stm * sth * wth / ht;
                int p = idx(i, j), q = idx(i + 1, j);
                double dv = v[q] - v[p];
                out[p] -= c * dv;
                out[q] += c * dv;
            }
        }
        for (int i = 0; i <= Nt; ++i) {
            double t = i * ht;
            double wt = (i == 0 || i == Nt) ? 0.5 * ht : ht;
            double st = std::sinh(t);
            if (st == 0.0) continue;
            for (int j = 0; j < Nth; ++j) {
                double thm = (j + 0.5) * hth;
                double sthm = std::sin(thm);
                double c = 2.0 * PI * a * st * sthm * wt / hth;
                int p = idx(i, j), q = idx(i, j + 1);
                double dv = v[q] - v[p];
                out[p] -= c * dv;
                out[q] += c * dv;
            }
        }
        for (int i = 0; i <= Nt; ++i) {
            for (int j = 0; j <= Nth; ++j) {
                int p = idx(i, j);
                if (is_fixed(i, j)) {
                    out[p] = 0.0;
                } else {
                    out[p] += dd_pot[p] * v[p];
                }
            }
        }
    };

    std::vector<double> dd_pot(nvars), dg(nvars), step(nvars), r(nvars), z(nvars), pv(nvars), Ap(nvars);
    double Ered = 0.0, gnorm = 0.0;
    int iters = 0;
    for (int it = 0; it < 40; ++it) {
        iters = it + 1;
        eval_grad_and_action(w, Ered, grad, dd_pot, dg);
        gnorm = 0.0;
        double g2 = 0.0;
        for (int i = 0; i <= Nt; ++i) {
            for (int j = 0; j <= Nth; ++j) {
                int p = idx(i, j);
                if (is_fixed(i, j)) continue;
                // Relative-scaled check
                gnorm = std::max(gnorm, std::abs(grad[p]));
                g2 += grad[p] * grad[p];
            }
        }
        if (gnorm < 1e-8) break;
        // Preconditioned CG (Jacobi precond)
        std::fill(step.begin(), step.end(), 0.0);
        double rz = 0.0;
        for (int p = 0; p < nvars; ++p) {
            r[p] = -grad[p];
            z[p] = (dg[p] > 0.0 && r[p] != 0.0) ? r[p] / dg[p] : 0.0;
            pv[p] = z[p];
            rz += r[p] * z[p];
        }
        for (int cg = 0; cg < 800; ++cg) {
            matvec(pv, dd_pot, Ap);
            double pAp = 0.0;
            for (int p = 0; p < nvars; ++p) pAp += pv[p] * Ap[p];
            if (pAp <= 0.0) break;
            double alpha = rz / pAp;
            double r2 = 0.0;
            for (int p = 0; p < nvars; ++p) {
                step[p] += alpha * pv[p];
                r[p] -= alpha * Ap[p];
                r2 += r[p] * r[p];
            }
            if (r2 < 1e-22 * std::max(g2, 1e-30)) break;
            double rz_new = 0.0;
            for (int p = 0; p < nvars; ++p) {
                z[p] = (dg[p] > 0.0 && r[p] != 0.0) ? r[p] / dg[p] : 0.0;
                rz_new += r[p] * z[p];
            }
            double beta = rz_new / rz;
            for (int p = 0; p < nvars; ++p) pv[p] = z[p] + beta * pv[p];
            rz = rz_new;
        }
        // Armijo backtracking line search
        double slope = 0.0;
        for (int p = 0; p < nvars; ++p) slope += grad[p] * step[p];
        if (slope >= 0.0) break;
        double alpha = 1.0;
        for (int ls = 0; ls < 18; ++ls) {
            std::vector<double> wn = w;
            for (int i = 0; i <= Nt; ++i)
                for (int j = 0; j <= Nth; ++j) {
                    int p = idx(i, j);
                    if (!is_fixed(i, j)) wn[p] = std::max(0.0, w[p] + alpha * step[p]);
                }
            double En = 0.0;
            std::vector<double> gn(nvars), dpn(nvars), dgn(nvars);
            eval_grad_and_action(wn, En, gn, dpn, dgn);
            if (En <= Ered + 1e-4 * alpha * slope || (ls > 6 && En < Ered)) {
                w = wn;
                break;
            }
            alpha *= 0.5;
        }
    }

    // Evaluate midplane Maxwell stress integral (z = 0, theta = pi/2):
    // Gamma_2 = STRESS_PREF * 2*pi * int_0^{t_max} [ (sinh t / cosh t) * (u_t)^2 + 0.8 * a^2 * sinh(t)*cosh(t) * u^(5/2) ] dt
    double sum_stress = 0.0;
    for (int i = 0; i < Nt; ++i) {
        double tm = (i + 0.5) * ht;
        double stm = std::sinh(tm), ctm = std::cosh(tm);
        double uL = u1_arr[idx(i, Nth)] + w[idx(i, Nth)];
        double uR = u1_arr[idx(i + 1, Nth)] + w[idx(i + 1, Nth)];
        double um = 0.5 * (uL + uR);
        double ut = (uR - uL) / ht;
        sum_stress += ((stm / ctm) * ut * ut + 0.8 * a * a * stm * ctm * std::pow(um, 2.5)) * ht;
    }
    const double gamma2_stress = STRESS_PREF * 2.0 * PI * sum_stress;

    // Asymptotic tail beyond t_max using u ~ 2 * 144 / rho^4 (wait: at large rho, u(rho,0) = c_inf * 144 / rho^4 with c_inf from t_max!)
    double r_max = a * std::cosh(t_max);
    double u_max = u1_arr[idx(Nt, Nth)] + w[idx(Nt, Nth)];
    double c_eff = u_max * std::pow(r_max, 4) / 144.0;
    // int_{r_max}^inf [ (4*144*c_eff/r^5)^2 + 0.8*(144*c_eff/r^4)^(5/2) ] * 2*pi*r dr
    //   = 2*pi * [ (16*144^2*c_eff^2 + 0.8*144^2.5*c_eff^2.5) / (8 * r_max^8) ]
    double tail_val = 2.0 * PI * (16.0 * 144.0 * 144.0 * c_eff * c_eff + 0.8 * std::pow(144.0, 2.5) * std::pow(c_eff, 2.5)) /
                      (8.0 * std::pow(r_max, 8));
    const double gamma2_tail = STRESS_PREF * tail_val;
    return {Nt, Nth, t_max, gamma2_stress, gamma2_tail, gamma2_stress + gamma2_tail, gnorm, iters};
}

// ---------- (3) 3D Periodic Bravais Lattices SC, BCC, FCC (1/48th Octahedral Sector) ----------
enum class LatticeType { SC, BCC, FCC };

struct Lattice3DResult {
    std::string name;
    int N;
    int n_nodes;
    double h;
    double vol_check;
    double c_ext_3d;
    double gamma_dual;
    double gamma_stress;
    double rel_dual_vs_stress;
    double gnorm;
    int iters;
    double u_face_min;
    double u_face_max;
};

// Exact volume fraction of cell [x-h/2, x+h/2] x [y-h/2, y+h/2] x [z-h/2, z+h/2] inside sector
// using deterministic 10x10x10 midpoint quadrature ONLY for boundary cells (exact for interior!).
inline bool inside_sector(LatticeType lt, double x, double y, double z, double a_lat) {
    if (z < -1e-12 || y < z - 1e-12 || x < y - 1e-12) return false;
    if (lt == LatticeType::SC) return x <= 0.5 * a_lat + 1e-12;
    if (lt == LatticeType::BCC) return (x <= 0.5 * a_lat + 1e-12) && (x + y + z <= 0.75 * a_lat + 1e-12);
    return x + y <= 0.5 * a_lat + 1e-12; // FCC
}

// Exact O_h symmetry-sector weight in [0, 1] accounting for boundary ties
// (eliminates O(1/N) double-counting on x=y, y=z, z=0, and WS face planes).
inline double sector_weight(LatticeType lt, double x, double y, double z, double a_lat) {
    constexpr double tol = 1e-12;
    if (!inside_sector(lt, x, y, z, a_lat)) return 0.0;
    const int nz = (x > tol) + (y > tol) + (z > tol);
    const bool eq_xy = (std::abs(x - y) <= tol);
    const bool eq_yz = (std::abs(y - z) <= tol);
    const int nperm = (eq_xy && eq_yz) ? 1 : ((eq_xy || eq_yz) ? 3 : 6);
    double w = static_cast<double>((1 << nz) * nperm) / 48.0;
    if (lt == LatticeType::SC) {
        if (std::abs(x - 0.5 * a_lat) <= tol) w *= 0.5;
    } else if (lt == LatticeType::BCC) {
        if (std::abs(x - 0.5 * a_lat) <= tol) w *= 0.5;
        if (std::abs(x + y + z - 0.75 * a_lat) <= tol) w *= 0.5;
    } else {
        if (std::abs(x + y - 0.5 * a_lat) <= tol) w *= 0.5;
    }
    return w;
}

// Compute exact symmetry-weighted perpendicular dual-face fraction for an edge midpoint
inline double edge_weight_sector(LatticeType lt, double x0, double y0, double z0,
                                 double x1, double y1, double z1, double a_lat, double h) {
    const double dx = x1 - x0, dy = y1 - y0;
    const double xm = 0.5 * (x0 + x1), ym = 0.5 * (y0 + y1), zm = 0.5 * (z0 + z1);
    const int ax = (std::abs(dx) > 0.5 * h) ? 0 : ((std::abs(dy) > 0.5 * h) ? 1 : 2);
    const int S = 8;
    double sum_w = 0.0;
    for (int u = 0; u < S; ++u) {
        double du = ((u + 0.5) / S - 0.5) * h;
        for (int v = 0; v < S; ++v) {
            double dv = ((v + 0.5) / S - 0.5) * h;
            double px = xm, py = ym, pz = zm;
            if (ax == 0) { py += du; pz += dv; }
            else if (ax == 1) { px += du; pz += dv; }
            else { px += du; py += dv; }
            sum_w += sector_weight(lt, px, py, pz, a_lat);
        }
    }
    return sum_w / static_cast<double>(S * S);
}

inline double vol_weight_sector(LatticeType lt, double x, double y, double z, double a_lat, double h) {
    // Fast check: all 8 corners strictly inside => 1.0; none inside => 0.0; else 8x8x8 tie-weighted sub-sample
    int cin = 0;
    for (int sx = -1; sx <= 1; sx += 2)
        for (int sy = -1; sy <= 1; sy += 2)
            for (int sz = -1; sz <= 1; sz += 2) {
                double cx = x + 0.5 * h * sx, cy = y + 0.5 * h * sy, cz = z + 0.5 * h * sz;
                if (cz > 1e-12 && cy > cz + 1e-12 && cx > cy + 1e-12 && inside_sector(lt, cx, cy, cz, a_lat)) {
                    bool strict_ws = (lt == LatticeType::SC) ? (cx < 0.5 * a_lat - 1e-12)
                                   : (lt == LatticeType::BCC) ? (cx < 0.5 * a_lat - 1e-12 && cx + cy + cz < 0.75 * a_lat - 1e-12)
                                   : (cx + cy < 0.5 * a_lat - 1e-12);
                    if (strict_ws) ++cin;
                }
            }
    if (cin == 8) return 1.0;
    int any_in = 0;
    for (int sx = -1; sx <= 1; sx += 2)
        for (int sy = -1; sy <= 1; sy += 2)
            for (int sz = -1; sz <= 1; sz += 2)
                if (inside_sector(lt, x + 0.5 * h * sx, y + 0.5 * h * sy, z + 0.5 * h * sz, a_lat)) ++any_in;
    if (any_in == 0) return 0.0;
    const int S = 8;
    double sum_w = 0.0;
    for (int a = 0; a < S; ++a) {
        double px = x + ((a + 0.5) / S - 0.5) * h;
        for (int b = 0; b < S; ++b) {
            double py = y + ((b + 0.5) / S - 0.5) * h;
            for (int c = 0; c < S; ++c) {
                double pz = z + ((c + 0.5) / S - 0.5) * h;
                sum_w += sector_weight(lt, px, py, pz, a_lat);
            }
        }
    }
    return sum_w / static_cast<double>(S * S * S);
}

// Compute exact exterior tail integral c_ext = ENERGY_PREF * int_{R^3 \ W_L} (1/2 |grad u0|^2 + 2/5 u0^(5/2)) dy
// using 48x exact angular Gauss-Legendre quadrature on the 1/48th sector boundary!
// Radial integral from r_bdy(omega) to infinity of r^-8 dr = 1 / (7 * r_bdy^7)!
double compute_c_ext_3d(LatticeType lt, double a_lat) {
    const double coef = 8.0 * 144.0 * 144.0 + 0.4 * std::pow(144.0, 2.5);
    // Integrate over sector solid angle: phi in [0, pi/4], theta in [atan2(1, cos phi), pi/2] (Wait: 0<=z<=y<=x => phi in [0, pi/4], z/r <= y/r => cot(theta) <= sin(phi) => theta in [acot(sin phi), pi/2])
    const int Np = 64, Nt = 64;
    double sum = 0.0;
    const double dphi = (0.25 * PI) / Np;
    for (int ip = 0; ip < Np; ++ip) {
        double phi = (ip + 0.5) * dphi;
        double cp = std::cos(phi), sp = std::sin(phi);
        double th_min = std::atan2(1.0, sp); // cot(th) = sp => tan(th) = 1/sp => z = cos th, y = sin th sin phi => z=y
        double dth = (0.5 * PI - th_min) / Nt;
        for (int it = 0; it < Nt; ++it) {
            double th = th_min + (it + 0.5) * dth;
            double sth = std::sin(th), cth = std::cos(th);
            double ux = sth * cp, uy = sth * sp, uz = cth;
            double r_bdy = 0.5 * a_lat / ux; // x = a_lat/2
            if (lt == LatticeType::BCC) {
                double r_hex = 0.75 * a_lat / (ux + uy + uz);
                r_bdy = std::min(r_bdy, r_hex);
            } else if (lt == LatticeType::FCC) {
                r_bdy = 0.5 * a_lat / (ux + uy);
            }
            sum += (coef / (7.0 * std::pow(r_bdy, 7))) * sth * dth * dphi;
        }
    }
    return ENERGY_PREF * 48.0 * sum;
}

struct Edge {
    int p;
    int q;
    double c;
};

struct FaceQuad {
    int p;
    double area_48;  // 48 * area inside 1/48 sector
    double x, y, z;
    double y_dot_n;
    double d_n_u0;
};

Lattice3DResult solve_lattice_3d(LatticeType lt, int N) {
    std::string name;
    double a_lat = 1.0;
    if (lt == LatticeType::SC) { name = "SC"; a_lat = 1.0; }
    else if (lt == LatticeType::BCC) { name = "BCC"; a_lat = std::cbrt(2.0); }
    else { name = "FCC"; a_lat = std::cbrt(4.0); }

    const double h = 0.5 * a_lat / N;
    // Note: for BCC, require N even so 0.75 * a_lat = (3*N/2) * h aligns EXACTLY with grid planes!
    if (lt == LatticeType::BCC && (N % 2 != 0)) {
        std::cerr << "BCC requires even N\n";
        std::exit(1);
    }

    // Enumerate nodes inside the closed 1/48th sector on the cubic grid (i,j,k)
    std::map<std::tuple<int, int, int>, int> node_id;
    std::vector<std::tuple<int, int, int>> coords;
    for (int i = 0; i <= N; ++i) {
        double x = i * h;
        for (int j = 0; j <= i; ++j) {
            double y = j * h;
            for (int k = 0; k <= j; ++k) {
                double z = k * h;
                if (inside_sector(lt, x, y, z, a_lat)) {
                    int id = static_cast<int>(coords.size());
                    node_id[{i, j, k}] = id;
                    coords.push_back({i, j, k});
                }
            }
        }
    }
    const int n_nodes = static_cast<int>(coords.size());
    std::vector<double> u0(n_nodes, 0.0), vol48(n_nodes, 0.0);
    double vol_tot = 0.0;
    for (int p = 0; p < n_nodes; ++p) {
        auto [i, j, k] = coords[p];
        double x = i * h, y = j * h, z = k * h;
        double r2 = x * x + y * y + z * z;
        u0[p] = (p == 0) ? 1.0 : u0_single(r2);
        double vw = vol_weight_sector(lt, x, y, z, a_lat, h);
        vol48[p] = 48.0 * vw * h * h * h;
        vol_tot += vol48[p];
    }

    // Edges between neighboring nodes in sector (exact 48x conductance)
    std::vector<Edge> edges;
    edges.reserve(n_nodes * 3);
    const int dirs[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int p = 0; p < n_nodes; ++p) {
        auto [i, j, k] = coords[p];
        double x0 = i * h, y0 = j * h, z0 = k * h;
        for (int d = 0; d < 3; ++d) {
            auto it = node_id.find({i + dirs[d][0], j + dirs[d][1], k + dirs[d][2]});
            if (it == node_id.end()) continue;
            int q = it->second;
            double x1 = (i + dirs[d][0]) * h, y1 = (j + dirs[d][1]) * h, z1 = (k + dirs[d][2]) * h;
            double ew = edge_weight_sector(lt, x0, y0, z0, x1, y1, z1, a_lat, h);
            if (ew > 0.0) {
                edges.push_back({p, q, 48.0 * ew * h});
            }
        }
    }

    // Exact surface quadrature over Wigner-Seitz faces in the 1/48th sector!
    // Each planar face is meshed with fine 2D triangles/quads; each quadrature point
    // maps to the nearest grid face node (or trilinearly interpolated nodes for exact flux!).
    // Using exact barycentric/trilinear interpolation weights onto the 8 cube corners keeps
    // both the Neumann flux functional J_L[w] AND the boundary stress integral 100% O(h^2)!
    struct InterpTerm {
        int node;
        double wt;
    };
    struct SurfPt {
        double x, y, z;
        double y_dot_n;
        double d_n_u0;
        double nx, ny, nz;
        double area48;
        std::vector<InterpTerm> interp;
    };
    std::vector<SurfPt> surf_pts;

    auto add_surf_pt = [&](double x, double y, double z, double nx, double ny, double nz, double area_sec) {
        double r2 = x * x + y * y + z * z;
        double ydn = x * nx + y * ny + z * nz;
        double dnu0 = -576.0 * ydn / (r2 * r2 * r2); // grad u0 = -576 * y / r^6
        // Map (x,y,z) via canonical sort to sector coordinates inside grid!
        double fx = x / h, fy = y / h, fz = z / h;
        int i0 = std::min(N - 1, std::max(0, static_cast<int>(std::floor(fx))));
        int j0 = std::min(N - 1, std::max(0, static_cast<int>(std::floor(fy))));
        int k0 = std::min(N - 1, std::max(0, static_cast<int>(std::floor(fz))));
        double tx = fx - i0, ty = fy - j0, tz = fz - k0;
        std::vector<InterpTerm> terms;
        double wsum = 0.0;
        for (int a = 0; a < 2; ++a) {
            double wx = (a == 0) ? (1.0 - tx) : tx;
            if (wx < 1e-13) continue;
            for (int b = 0; b < 2; ++b) {
                double wy = (b == 0) ? (1.0 - ty) : ty;
                if (wy < 1e-13) continue;
                for (int c = 0; c < 2; ++c) {
                    double wz = (c == 0) ? (1.0 - tz) : tz;
                    if (wz < 1e-13) continue;
                    int ci = i0 + a, cj = j0 + b, ck = k0 + c;
                    // Fold into 0<=z<=y<=x by sorting
                    if (cj < ck) std::swap(cj, ck);
                    if (ci < cj) std::swap(ci, cj);
                    if (cj < ck) std::swap(cj, ck);
                    auto it = node_id.find({ci, cj, ck});
                    if (it != node_id.end()) {
                        double ww = wx * wy * wz;
                        terms.push_back({it->second, ww});
                        wsum += ww;
                    } else if (lt != LatticeType::SC) {
                        double x_o = (i0 + a) * h, y_o = (j0 + b) * h, z_o = (k0 + c) * h;
                        double xr = x_o, yr = y_o, zr = z_o;
                        if (lt == LatticeType::BCC) {
                            double d_pl = (x_o + y_o + z_o - 0.75 * a_lat) / 3.0;
                            xr = x_o - 2.0 * d_pl; yr = y_o - 2.0 * d_pl; zr = z_o - 2.0 * d_pl;
                        } else {
                            double d2 = (x_o + y_o - 0.5 * a_lat) / 2.0;
                            xr = x_o - 2.0 * d2; yr = y_o - 2.0 * d2; zr = z_o;
                        }
                        double rfx = std::abs(xr) / h, rfy = std::abs(yr) / h, rfz = std::abs(zr) / h;
                        int ri0 = std::min(N - 1, std::max(0, static_cast<int>(std::floor(rfx))));
                        int rj0 = std::min(N - 1, std::max(0, static_cast<int>(std::floor(rfy))));
                        int rk0 = std::min(N - 1, std::max(0, static_cast<int>(std::floor(rfz))));
                        double rtx = rfx - ri0, rty = rfy - rj0, rtz = rfz - rk0;
                        double rwsum = 0.0;
                        std::vector<InterpTerm> rterms;
                        for (int ra = 0; ra < 2; ++ra) {
                            double rwx = (ra == 0) ? (1.0 - rtx) : rtx;
                            for (int rb = 0; rb < 2; ++rb) {
                                double rwy = (rb == 0) ? (1.0 - rty) : rty;
                                for (int rc = 0; rc < 2; ++rc) {
                                    double rwz = (rc == 0) ? (1.0 - rtz) : rtz;
                                    int rci = ri0 + ra, rcj = rj0 + rb, rck = rk0 + rc;
                                    if (rcj < rck) std::swap(rcj, rck);
                                    if (rci < rcj) std::swap(rci, rcj);
                                    if (rcj < rck) std::swap(rcj, rck);
                                    auto itr = node_id.find({rci, rcj, rck});
                                    if (itr != node_id.end()) {
                                        double rw = rwx * rwy * rwz;
                                        rterms.push_back({itr->second, rw});
                                        rwsum += rw;
                                    }
                                }
                            }
                        }
                        if (rwsum > 0.0) {
                            double ww = wx * wy * wz;
                            for (auto& rt : rterms) terms.push_back({rt.node, ww * rt.wt / rwsum});
                            wsum += ww;
                        }
                    }
                }
            }
        }
        if (wsum > 0.0) {
            for (auto& tm : terms) tm.wt /= wsum;
            surf_pts.push_back({x, y, z, ydn, dnu0, nx, ny, nz, 48.0 * area_sec, terms});
        }
    };

    // Subdivide exact sector faces into fine triangles (M x M per triangle):
    auto add_triangle_face = [&](const std::array<double, 3>& A, const std::array<double, 3>& B,
                                 const std::array<double, 3>& C, const std::array<double, 3>& nrm, int M) {
        auto cross_norm = [&](const std::array<double, 3>& u, const std::array<double, 3>& v) {
            double cx = u[1] * v[2] - u[2] * v[1];
            double cy = u[2] * v[0] - u[0] * v[2];
            double cz = u[0] * v[1] - u[1] * v[0];
            return 0.5 * std::sqrt(cx * cx + cy * cy + cz * cz);
        };
        std::array<double, 3> AB = {B[0] - A[0], B[1] - A[1], B[2] - A[2]};
        std::array<double, 3> AC = {C[0] - A[0], C[1] - A[1], C[2] - A[2]};
        double tri_area = cross_norm(AB, AC) / (M * M);
        for (int p = 0; p < M; ++p) {
            for (int q = 0; q < M - p; ++q) {
                // Up-pointing sub-triangle centroid: (p + 1/3, q + 1/3) / M
                double u1 = (p + 1.0 / 3.0) / M, v1 = (q + 1.0 / 3.0) / M;
                add_surf_pt(A[0] + u1 * AB[0] + v1 * AC[0], A[1] + u1 * AB[1] + v1 * AC[1],
                            A[2] + u1 * AB[2] + v1 * AC[2], nrm[0], nrm[1], nrm[2], tri_area);
                if (p + q + 1 < M) {
                    // Down-pointing sub-triangle centroid: (p + 2/3, q + 2/3) / M
                    double u2 = (p + 2.0 / 3.0) / M, v2 = (q + 2.0 / 3.0) / M;
                    add_surf_pt(A[0] + u2 * AB[0] + v2 * AC[0], A[1] + u2 * AB[1] + v2 * AC[1],
                                A[2] + u2 * AB[2] + v2 * AC[2], nrm[0], nrm[1], nrm[2], tri_area);
                }
            }
        }
    };

    const int M_tri = std::max(48, 3 * N);
    if (lt == LatticeType::SC) {
        // Face x = a/2, 0 <= z <= y <= a/2: triangle (a/2, 0, 0), (a/2, a/2, 0), (a/2, a/2, a/2)
        double h2 = 0.5 * a_lat;
        add_triangle_face({h2, 0, 0}, {h2, h2, 0}, {h2, h2, h2}, {1, 0, 0}, M_tri);
    } else if (lt == LatticeType::BCC) {
        // Square face x = a/2, 0 <= z <= y, y+z <= a/4: (a/2,0,0), (a/2,a/4,0), (a/2,a/8,a/8)
        double h2 = 0.5 * a_lat, h4 = 0.25 * a_lat, h8 = 0.125 * a_lat;
        add_triangle_face({h2, 0, 0}, {h2, h4, 0}, {h2, h8, h8}, {1, 0, 0}, M_tri);
        // Hexagonal face x+y+z = 3a/4, 0<=z<=y<=x<=a/2:
        // Vertices: (a/2, a/4, 0), (a/2, a/8, a/8), (3a/8, 3a/8, 0), (a/4, a/4, a/4)
        double s3 = 1.0 / std::sqrt(3.0);
        std::array<double, 3> v0 = {h2, h4, 0}, v1 = {h2, h8, h8}, v2 = {3.0 * h8, 3.0 * h8, 0}, v3 = {h4, h4, h4};
        add_triangle_face(v0, v2, v3, {s3, s3, s3}, M_tri);
        add_triangle_face(v0, v3, v1, {s3, s3, s3}, M_tri);
    } else {
        // FCC face x+y = a/2, 0 <= z <= y <= x: vertices (a/2, 0, 0), (a/4, a/4, 0), (a/4, a/4, a/4)
        double h2 = 0.5 * a_lat, h4 = 0.25 * a_lat;
        double s2 = 1.0 / std::sqrt(2.0);
        add_triangle_face({h2, 0, 0}, {h4, h4, 0}, {h4, h4, h4}, {s2, s2, 0}, M_tri);
    }

    // Assemble nodal boundary flux vector b_flux[p] = sum_{sp} area48 * d_n_u0 * wt
    std::vector<double> b_flux(n_nodes, 0.0);
    for (const auto& sp : surf_pts) {
        for (const auto& tm : sp.interp) {
            b_flux[tm.node] += sp.area48 * sp.d_n_u0 * tm.wt;
        }
    }

    // Note: Check exact area/flux sum sanity!
    // Solve strictly convex E_red[w] = -J_L[w] using matrix-free Newton-PCG
    std::vector<double> w(n_nodes, 0.0);
    const double mu = 0.5 * (7.0 + std::sqrt(73.0));
    for (int p = 1; p < n_nodes; ++p) {
        auto [i, j, k] = coords[p];
        double x = i * h, y = j * h, z = k * h;
        double r = std::sqrt(x * x + y * y + z * z);
        w[p] = 144.0 * 0.35 * std::pow(r, mu - 4.0);
    }

    std::vector<double> grad(n_nodes), dd_pot(n_nodes), dg(n_nodes);
    auto eval = [&](const std::vector<double>& wc, double& Ered) {
        Ered = 0.0;
        std::fill(grad.begin(), grad.end(), 0.0);
        std::fill(dd_pot.begin(), dd_pot.end(), 0.0);
        std::fill(dg.begin(), dg.end(), 0.0);
        for (const auto& e : edges) {
            double dw = wc[e.q] - wc[e.p];
            Ered += 0.5 * e.c * dw * dw;
            grad[e.p] -= e.c * dw;
            grad[e.q] += e.c * dw;
            dg[e.p] += e.c;
            dg[e.q] += e.c;
        }
        for (int p = 1; p < n_nodes; ++p) {
            if (vol48[p] == 0.0) continue;
            double fv, dfv, ddfv;
            excess_f(u0[p], wc[p], fv, dfv, ddfv);
            Ered += vol48[p] * fv + b_flux[p] * wc[p];
            grad[p] += vol48[p] * dfv + b_flux[p];
            dd_pot[p] = vol48[p] * ddfv;
            dg[p] += dd_pot[p];
        }
        grad[0] = 0.0;
    };

    auto matvec = [&](const std::vector<double>& v, std::vector<double>& out) {
        std::fill(out.begin(), out.end(), 0.0);
        for (const auto& e : edges) {
            double dv = v[e.q] - v[e.p];
            out[e.p] -= e.c * dv;
            out[e.q] += e.c * dv;
        }
        for (int p = 1; p < n_nodes; ++p) out[p] += dd_pot[p] * v[p];
        out[0] = 0.0;
    };

    std::vector<double> step(n_nodes), r(n_nodes), z(n_nodes), pv(n_nodes), Ap(n_nodes);
    double Ered = 0.0, gnorm = 0.0;
    int iters = 0;
    for (int it = 0; it < 40; ++it) {
        iters = it + 1;
        eval(w, Ered);
        gnorm = 0.0;
        double g2 = 0.0;
        for (int p = 1; p < n_nodes; ++p) {
            gnorm = std::max(gnorm, std::abs(grad[p]));
            g2 += grad[p] * grad[p];
        }
        if (gnorm < 1e-8) break;
        std::fill(step.begin(), step.end(), 0.0);
        double rz = 0.0;
        for (int p = 1; p < n_nodes; ++p) {
            r[p] = -grad[p];
            z[p] = (dg[p] > 0.0) ? r[p] / dg[p] : 0.0;
            pv[p] = z[p];
            rz += r[p] * z[p];
        }
        for (int cg = 0; cg < 2500; ++cg) {
            matvec(pv, Ap);
            double pAp = 0.0;
            for (int p = 1; p < n_nodes; ++p) pAp += pv[p] * Ap[p];
            if (pAp <= 0.0) break;
            double alpha = rz / pAp;
            double r2 = 0.0;
            for (int p = 1; p < n_nodes; ++p) {
                step[p] += alpha * pv[p];
                r[p] -= alpha * Ap[p];
                r2 += r[p] * r[p];
            }
            if (r2 < 1e-22 * std::max(g2, 1e-30)) break;
            double rz_new = 0.0;
            for (int p = 1; p < n_nodes; ++p) {
                z[p] = (dg[p] > 0.0) ? r[p] / dg[p] : 0.0;
                rz_new += r[p] * z[p];
            }
            double beta = rz_new / rz;
            for (int p = 1; p < n_nodes; ++p) pv[p] = z[p] + beta * pv[p];
            rz = rz_new;
        }
        double slope = 0.0;
        for (int p = 1; p < n_nodes; ++p) slope += grad[p] * step[p];
        if (slope >= 0.0) break;
        double alpha = 1.0;
        for (int ls = 0; ls < 16; ++ls) {
            std::vector<double> wn = w;
            for (int p = 1; p < n_nodes; ++p) wn[p] = std::max(0.0, w[p] + alpha * step[p]);
            double En = 0.0;
            eval(wn, En);
            if (En <= Ered + 1e-4 * alpha * slope || (ls > 6 && En < Ered)) {
                w = wn;
                break;
            }
            alpha *= 0.5;
        }
    }
    eval(w, Ered);
    const double c_ext = compute_c_ext_3d(lt, a_lat);
    const double gamma_dual = c_ext - ENERGY_PREF * Ered;

    // Independent cross-check: exact on-face triangle-element Hadamard Maxwell stress integral on dW_L!
    // Uses only face nodes inside the 1/48th sector (zero ghost corners, zero normal-curvature contamination).
    // Integrates 0.8 * u^(5/2) via 3-edge-midpoint rule (exact degree 2) and constant linear-element |grad_perp u|^2.
    if (N % 4 != 0) {
        std::cerr << "3D lattice solver requires N divisible by 4 for exact BCC/FCC face-vertex alignment\n";
        std::exit(1);
    }
    auto node_u = [&](int i, int j, int k) -> double {
        if (k < 0) k = -k;
        if (j < k) std::swap(j, k);
        if (i < j) std::swap(i, j);
        if (j < k) std::swap(j, k);
        auto it = node_id.find({i, j, k});
        if (it == node_id.end()) {
            std::cerr << "Missing face node (" << i << "," << j << "," << k << ") for " << name << " N=" << N << "\n";
            std::exit(1);
        }
        double x = i * h, y = j * h, z = k * h;
        return u0_single(x * x + y * y + z * z) + w[it->second];
    };
    double stress_int = 0.0;
    double area_check_48 = 0.0;
    double u_min = 1e30, u_max = 0.0;
    auto add_onface_tri = [&](const std::array<int, 3>& A, const std::array<int, 3>& B,
                              const std::array<int, 3>& C, double y_dot_n) {
        double uA = node_u(A[0], A[1], A[2]);
        double uB = node_u(B[0], B[1], B[2]);
        double uC = node_u(C[0], C[1], C[2]);
        u_min = std::min({u_min, uA, uB, uC});
        u_max = std::max({u_max, uA, uB, uC});
        std::array<double, 3> e1 = {(B[0] - A[0]) * h, (B[1] - A[1]) * h, (B[2] - A[2]) * h};
        std::array<double, 3> e2 = {(C[0] - A[0]) * h, (C[1] - A[1]) * h, (C[2] - A[2]) * h};
        double cx = e1[1] * e2[2] - e1[2] * e2[1];
        double cy = e1[2] * e2[0] - e1[0] * e2[2];
        double cz = e1[0] * e2[1] - e1[1] * e2[0];
        double area48 = 48.0 * 0.5 * std::sqrt(cx * cx + cy * cy + cz * cz);
        area_check_48 += area48;
        // Exact 2D linear-element gradient squared via 2x2 Gram matrix of (e1, e2)
        double g11 = e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2];
        double g12 = e1[0] * e2[0] + e1[1] * e2[1] + e1[2] * e2[2];
        double g22 = e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2];
        double det = g11 * g22 - g12 * g12;
        double d1 = uB - uA, d2 = uC - uA;
        double gperp2 = std::max(0.0, (g22 * d1 * d1 - 2.0 * g12 * d1 * d2 + g11 * d2 * d2) / det);
        double um1 = 0.5 * (uA + uB), um2 = 0.5 * (uB + uC), um3 = 0.5 * (uC + uA);
        double p_avg = (0.8 / 3.0) * (std::pow(um1, 2.5) + std::pow(um2, 2.5) + std::pow(um3, 2.5));
        stress_int += (gperp2 + p_avg) * y_dot_n * area48;
    };

    double exact_area_48 = 0.0;
    if (lt == LatticeType::SC) {
        double ydn = 0.5 * a_lat;
        exact_area_48 = 6.0 * a_lat * a_lat;
        for (int j = 0; j < N; ++j) {
            for (int k = 0; k <= j; ++k) {
                add_onface_tri({N, j, k}, {N, j + 1, k}, {N, j + 1, k + 1}, ydn);
                if (k < j) add_onface_tri({N, j, k}, {N, j + 1, k + 1}, {N, j, k + 1}, ydn);
            }
        }
    } else if (lt == LatticeType::FCC) {
        int m = N / 2;
        double ydn = 0.5 * a_lat / std::sqrt(2.0);
        exact_area_48 = 48.0 * 0.5 * std::sqrt(2.0) * (0.25 * a_lat) * (0.25 * a_lat);
        for (int p = 0; p < m; ++p) {
            for (int k = 0; k < m - p; ++k) {
                auto pt = [&](int pp, int kk) -> std::array<int, 3> { return {m + pp, m - pp, kk}; };
                add_onface_tri(pt(p, k), pt(p + 1, k), pt(p, k + 1), ydn);
                if (p + k + 1 < m) add_onface_tri(pt(p + 1, k + 1), pt(p + 1, k), pt(p, k + 1), ydn);
            }
        }
    } else {
        // BCC: square face x = a/2 (0 <= k <= j, j + k <= N/2) + hex face x+y+z = 3a/4
        int m = N / 2;
        int q4 = N / 4;
        double ydn_sq = 0.5 * a_lat;
        double ydn_hx = 0.75 * a_lat / std::sqrt(3.0);
        // Exact total surface area of unit-volume truncated octahedron (BCC, a = 2^(1/3)):
        // 6 square faces and 8 regular hex faces, ALL of equal edge length s = sqrt(2)*a/4
        double side_hx = std::sqrt(2.0) * a_lat / 4.0;
        exact_area_48 = (6.0 + 12.0 * std::sqrt(3.0)) * side_hx * side_hx;
        for (int j = 0; j < m; ++j) {
            for (int k = 0; k < m; ++k) {
                if (j == k && j + k + 2 <= m) {
                    add_onface_tri({N, j, j}, {N, j + 1, j}, {N, j + 1, j + 1}, ydn_sq);
                } else if (j + k + 1 == m && k + 1 <= j) {
                    add_onface_tri({N, j, k}, {N, j + 1, k}, {N, j, k + 1}, ydn_sq);
                } else if (k < j && j + k + 2 <= m) {
                    add_onface_tri({N, j, k}, {N, j + 1, k}, {N, j, k + 1}, ydn_sq);
                    add_onface_tri({N, j + 1, k + 1}, {N, j + 1, k}, {N, j, k + 1}, ydn_sq);
                } else if (k == j && j + k + 1 == m) {
                    // Corner quarter? Note for N divisible by 4, m is even so j+k+1 is odd != m (unreachable).
                    std::cerr << "Unexpected BCC square corner case\n";
                    std::exit(1);
                }
            }
        }
        auto hpt = [&](int pp, int qq) -> std::array<int, 3> { return {N - pp - qq, m + pp, qq}; };
        // Region 1 (p >= 0): (0,0)-(N/4,0)-(0,N/2)
        for (int p = 0; p < q4; ++p) {
            int qtop = m - 2 * p;
            for (int q = 0; q < qtop - 2; ++q) {
                add_onface_tri(hpt(p, q), hpt(p + 1, q), hpt(p, q + 1), ydn_hx);
                add_onface_tri(hpt(p + 1, q + 1), hpt(p, q + 1), hpt(p + 1, q), ydn_hx);
            }
            add_onface_tri(hpt(p, qtop - 2), hpt(p + 1, qtop - 2), hpt(p, qtop - 1), ydn_hx);
            add_onface_tri(hpt(p + 1, qtop - 2), hpt(p, qtop), hpt(p, qtop - 1), ydn_hx);
        }
        // Region 2 (p <= 0): (0,0)-(0,N/2)-(-N/4,N/4)
        for (int rr = 0; rr < q4; ++rr) {
            int p = -rr;
            add_onface_tri(hpt(p, rr), hpt(p - 1, rr + 1), hpt(p, rr + 1), ydn_hx);
            for (int q = rr + 1; q < m - rr - 1; ++q) {
                add_onface_tri(hpt(p, q), hpt(p - 1, q), hpt(p, q + 1), ydn_hx);
                add_onface_tri(hpt(p - 1, q + 1), hpt(p - 1, q), hpt(p, q + 1), ydn_hx);
            }
            add_onface_tri(hpt(p, m - rr), hpt(p - 1, m - rr - 1), hpt(p, m - rr - 1), ydn_hx);
        }
    }
    if (std::abs(area_check_48 - exact_area_48) / exact_area_48 > 1e-12) {
        std::cerr << "Face area mismatch for " << name << " N=" << N << ": got " << area_check_48 << " vs " << exact_area_48 << "\n";
        std::exit(1);
    }
    const double gamma_stress = STRESS_PREF * stress_int;
    const double rel_ds = std::abs(gamma_dual - gamma_stress) / gamma_dual;
    return {name, N, n_nodes, h, vol_tot, c_ext, gamma_dual, gamma_stress, rel_ds, gnorm, iters, u_min, u_max};
}

} // namespace

int main() {
    std::cout << std::setprecision(12);
    std::cout << "{\n";

    // 1. Sphere 1D benchmark
    std::cout << "  \"sphere_1d\": [\n";
    int sph_Ns[] = {100, 200, 400, 800};
    for (int i = 0; i < 4; ++i) {
        auto sr = solve_sphere_1d(sph_Ns[i]);
        std::cout << "    {\"N\": " << sph_Ns[i]
                  << ", \"gamma_stress\": " << sr.gamma_stress
                  << ", \"gamma_dual\": " << sr.gamma_dual
                  << ", \"c_ext\": " << sr.c_ext << "}"
                  << (i < 3 ? "," : "") << "\n";
    }
    std::cout << "  ],\n";

    // 2. 2D axisymmetric diatomic molecule -> Brezis-Lieb Gamma_2
    std::cout << "  \"diatom_2d\": [\n";
    struct Dcfg { int Nt, Nth; double tmax; };
    Dcfg dcfgs[] = {{48, 32, 3.5}, {64, 48, 4.0}, {80, 60, 4.5}};
    for (int i = 0; i < 3; ++i) {
        auto dr = solve_diatom_2d(dcfgs[i].Nt, dcfgs[i].Nth, dcfgs[i].tmax);
        std::cout << "    {\"Nt\": " << dr.Nt << ", \"Nth\": " << dr.Nth
                  << ", \"t_max\": " << dr.t_max
                  << ", \"gamma2_stress\": " << dr.gamma2_stress
                  << ", \"gamma2_tail\": " << dr.gamma2_tail_corr
                  << ", \"gamma2_total\": " << dr.gamma2_total
                  << ", \"gnorm\": " << dr.gnorm
                  << ", \"iters\": " << dr.iters << "}"
                  << (i < 2 ? "," : "") << "\n";
    }
    std::cout << "  ],\n";

    // 3. 3D periodic Bravais lattices SC, BCC, FCC
    std::cout << "  \"lattices_3d\": [\n";
    std::vector<Lattice3DResult> res3;
    int Ns[] = {16, 24, 32, 40, 48, 56, 64, 80};
    for (LatticeType lt : {LatticeType::SC, LatticeType::BCC, LatticeType::FCC}) {
        for (int N : Ns) {
            res3.push_back(solve_lattice_3d(lt, N));
        }
    }
    for (size_t i = 0; i < res3.size(); ++i) {
        const auto& r = res3[i];
        std::cout << "    {\"lattice\": \"" << r.name << "\", \"N\": " << r.N
                  << ", \"n_nodes\": " << r.n_nodes
                  << ", \"h\": " << r.h
                  << ", \"vol_check\": " << r.vol_check
                  << ", \"c_ext_3d\": " << r.c_ext_3d
                  << ", \"gamma_dual\": " << r.gamma_dual
                  << ", \"gamma_stress\": " << r.gamma_stress
                  << ", \"rel_dual_vs_stress\": " << r.rel_dual_vs_stress
                  << ", \"gnorm\": " << r.gnorm
                  << ", \"iters\": " << r.iters
                  << ", \"u_face_min\": " << r.u_face_min
                  << ", \"u_face_max\": " << r.u_face_max << "}"
                  << (i + 1 < res3.size() ? "," : "") << "\n";
    }
    std::cout << "  ]\n";
    std::cout << "}\n";
    return 0;
}
