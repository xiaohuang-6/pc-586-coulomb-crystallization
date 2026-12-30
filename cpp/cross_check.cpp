// Independent zero-dependency ISO C++17 cross-check for PC-586 Theorems T1, T3, T4.
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/cross_check.cpp -o cross_check

#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

constexpr double PI = 3.1415926535897932384626433832795;

// T1: RK4 shooting for neutral Thomas-Fermi ODE phi'' = x^(-1/2) phi^(3/2)
double eval_tf_end(double B, double x_max, int steps) {
    // Start from Baker series at x0 = 1e-4
    double x0 = 1e-4;
    double t = std::sqrt(x0);
    double y = 1.0 - B * x0 + (4.0 / 3.0) * x0 * t - 0.4 * B * x0 * x0 * t + (1.0 / 3.0) * x0 * x0 * x0;
    double yp = -B + 2.0 * t - B * x0 * t + x0 * x0;
    auto f = [](double x, double yy) { return (yy > 0.0) ? std::pow(x, -0.5) * yy * std::sqrt(yy) : 0.0; };
    // Exponential grid u = ln(x)
    double u = std::log(x0), u_max = std::log(x_max);
    double du = (u_max - u) / steps;
    for (int i = 0; i < steps; ++i) {
        double x = std::exp(u);
        double h = x * (std::exp(du) - 1.0);
        // Standard RK4 in x over step h
        double k1y = yp, k1p = f(x, y);
        double k2y = yp + 0.5 * h * k1p, k2p = f(x + 0.5 * h, y + 0.5 * h * k1y);
        double k3y = yp + 0.5 * h * k2p, k3p = f(x + 0.5 * h, y + 0.5 * h * k2y);
        double k4y = yp + h * k3p, k4p = f(x + h, y + h * k3y);
        y += (h / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y);
        yp += (h / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p);
        u += du;
        if (y <= 0.0) return -1.0;
        if (y > 144.0 / (x * x * x)) return 1.0;
    }
    return y - 144.0 / (x_max * x_max * x_max);
}

double solve_B_cpp() {
    double lo = 1.58, hi = 1.59;
    for (int it = 0; it < 60; ++it) {
        double mid = 0.5 * (lo + hi);
        if (eval_tf_end(mid, 100.0, 50000) > 0.0) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

// T3: Exponential integral E1(x) = int_x^inf e^(-t)/t dt via Gauss-Laguerre / series
double ei_neg(double x) {
    // Ei(-x) = -E1(x); for x > 1 use continued fraction for E1(x)
    if (x <= 1.0) {
        double gamma_E = 0.5772156649015328606;
        double sum = 0.0, term = -x;
        for (int n = 1; n < 40; ++n) {
            sum += term / n;
            term *= -x / (n + 1);
        }
        return gamma_E + std::log(x) + sum;
    }
    // Lentz continued fraction for E1(x) = e^(-x) / (x + 1/(1 + 1/(x + 2/(1 + 2/(x + ...)))))
    double b = x + 1.0;
    double c = 1e30;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= 100; ++i) {
        double a = -static_cast<double>(i * i);
        b += 2.0;
        d = a * d + b;
        if (std::abs(d) < 1e-30) d = 1e-30;
        c = b + a / c;
        if (std::abs(c) < 1e-30) c = 1e-30;
        d = 1.0 / d;
        double del = d * c;
        h *= del;
        if (std::abs(del - 1.0) < 1e-15) break;
    }
    return -std::exp(-x) * h;
}

double h2_weinbaum_cpp(double zeta, double R) {
    double w = zeta * R;
    double ew = std::exp(-w), e2w = std::exp(-2.0 * w), e3w = std::exp(-3.0 * w);
    double S = (1.0 + w + w * w / 3.0) * ew;
    double Sp = (1.0 - w + w * w / 3.0) * std::exp(w);
    double v_ab = -(1.0 / R) * (1.0 - (1.0 + w) * e2w);
    double v_cr = -zeta * (1.0 + w) * ew;
    double t_aa = 0.5 * zeta * zeta;
    double t_ab = 0.5 * zeta * zeta * (1.0 + w - w * w / 3.0) * ew;
    double v_en_aa = -zeta + v_ab;
    double v_en_ab = 2.0 * v_cr;
    double J0 = 0.625 * zeta;
    double J = (1.0 / R) * (1.0 - (1.0 + 1.375 * w + 0.75 * w * w + w * w * w / 6.0) * e2w);
    double L = zeta * (ew * (w + 0.125 + 5.0 / (16.0 * w)) - e3w * (0.125 + 5.0 / (16.0 * w)));
    double gamma_E = 0.5772156649015328606;
    double K = (zeta / 5.0) * (
        -e2w * (-3.125 + 5.75 * w + 3.0 * w * w + w * w * w / 3.0)
        + (6.0 / w) * (S * S * (gamma_E + std::log(w)) + Sp * Sp * ei_neg(4.0 * w) - 2.0 * S * Sp * ei_neg(2.0 * w))
    );
    double Scc = 2.0 * (1.0 + S * S), Sii = Scc, Sci = 4.0 * S;
    double invR = 1.0 / R;
    double Hcc = 4.0 * (t_aa + S * t_ab + v_en_aa + S * v_en_ab) + 2.0 * (J + K) + invR * Scc;
    double Hii = 4.0 * (t_aa + S * t_ab + v_en_aa + S * v_en_ab) + 2.0 * (J0 + K) + invR * Sii;
    double Hci = 4.0 * (S * t_aa + t_ab + S * v_en_aa + v_en_ab) + 4.0 * L + invR * Sci;
    double aq = Scc * Sii - Sci * Sci;
    double bq = -(Hcc * Sii + Hii * Scc - 2.0 * Hci * Sci);
    double cq = Hcc * Hii - Hci * Hci;
    return (-bq - std::sqrt(bq * bq - 4.0 * aq * cq)) / (2.0 * aq);
}

// T4: Independent Ewald summation for s = 1/2 (Coulomb, 2s=1) and s = 7/2 (r^-7, 2s=7)
// using erfc(t) = Gamma(1/2, t^2)/sqrt(pi) and exact Gamma(s, x) for s=1/2, 1, 7/2!
double gamma_upper_half_int(int k, double x) {
    // Gamma(k + 1/2, x) by upward recurrence from Gamma(1/2, x) = sqrt(pi)*erfc(sqrt(x))
    // Gamma(a+1, x) = a * Gamma(a, x) + x^a * e^(-x)
    double g = std::sqrt(PI) * std::erfc(std::sqrt(x));
    double ex = std::exp(-x);
    double sx = std::sqrt(x);
    for (int j = 0; j < k; ++j) {
        g = (j + 0.5) * g + std::pow(x, j) * sx * ex;
    }
    return g;
}

double gamma_upper_int(int n, double x) {
    // Gamma(n, x) for integer n >= 1
    double sum = 0.0, term = 1.0;
    for (int j = 0; j < n; ++j) {
        sum += term;
        term *= x / (j + 1);
    }
    return std::tgamma(static_cast<double>(n)) * std::exp(-x) * sum;
}

double ewald_coulomb_bravais(const double b[3][3], const double d[3][3], double alpha) {
    double real_s = 0.0, rec_s = 0.0;
    const int Rc = 6;
    for (int i = -Rc; i <= Rc; ++i)
        for (int j = -Rc; j <= Rc; ++j)
            for (int k = -Rc; k <= Rc; ++k) {
                if (i == 0 && j == 0 && k == 0) continue;
                double vx = i * b[0][0] + j * b[1][0] + k * b[2][0];
                double vy = i * b[0][1] + j * b[1][1] + k * b[2][1];
                double vz = i * b[0][2] + j * b[1][2] + k * b[2][2];
                double r = std::sqrt(vx * vx + vy * vy + vz * vz);
                real_s += std::erfc(std::sqrt(PI * alpha) * r) / r;
                double gx = i * d[0][0] + j * d[1][0] + k * d[2][0];
                double gy = i * d[0][1] + j * d[1][1] + k * d[2][1];
                double gz = i * d[0][2] + j * d[1][2] + k * d[2][2];
                double g2 = gx * gx + gy * gy + gz * gz;
                rec_s += std::exp(-PI * g2 / alpha) / (PI * g2);
            }
    return -2.0 * std::sqrt(alpha) - 1.0 / alpha + real_s + rec_s;
}

double ewald_r7_bravais(const double b[3][3], const double d[3][3], double alpha) {
    // Direct s = 7/2 sum + Ewald check: sum'_{v} |v|^-7 converges fast directly!
    double real_s = 0.0, rec_s = 0.0;
    const int Rc = 6;
    for (int i = -Rc; i <= Rc; ++i)
        for (int j = -Rc; j <= Rc; ++j)
            for (int k = -Rc; k <= Rc; ++k) {
                if (i == 0 && j == 0 && k == 0) continue;
                double vx = i * b[0][0] + j * b[1][0] + k * b[2][0];
                double vy = i * b[0][1] + j * b[1][1] + k * b[2][1];
                double vz = i * b[0][2] + j * b[1][2] + k * b[2][2];
                double r2 = vx * vx + vy * vy + vz * vz;
                double x = PI * alpha * r2;
                real_s += std::pow(PI * r2, -3.5) * gamma_upper_half_int(3, x);
                double gx = i * d[0][0] + j * d[1][0] + k * d[2][0];
                double gy = i * d[0][1] + j * d[1][1] + k * d[2][1];
                double gz = i * d[0][2] + j * d[1][2] + k * d[2][2];
                double g2 = gx * gx + gy * gy + gz * gz;
                double y = PI * g2 / alpha;
                // s_dual = -2 => Gamma(-2, y) = [e^-y * (1/y - 1/y^2) - E1(y)] / 2?
                // Wait: Gamma(-2, y) = (e^-y * (1 - y) / y^2 - E1(y)) / 2? Check d/dy:
                // d/dy[ (e^-y/y^2 - e^-y/y - E1(y))/2 ] = (-e^-y/y^2 - 2 e^-y/y^3 + e^-y/y + e^-y/y^2 + e^-y/y)/2? No:
                // d/dy[ e^-y/y^2 ] = -e^-y/y^2 - 2 e^-y/y^3. d/dy[ -e^-y/y ] = e^-y/y + e^-y/y^2. d/dy[E1] = -e^-y/y!
                // Sum = -2 e^-y/y^3 => divide by -2 => -e^-y * y^(-3)! EXACT!
                // So Gamma(-2, y) = (e^-y * (1/y^2 - 1/y) + E1(y)) / 2! Check E1(y) = -ei_neg(y):
                // d/dy[ -e^-y/(2y^2) + e^-y/(2y) - E1(y)/2 ] = (e^-y/2y^2 + e^-y/y^3 - e^-y/2y - e^-y/2y^2 + e^-y/2y) = e^-y/y^3!
                // Thus Gamma(-2, y) = 0.5 * (std::exp(-y) * (1.0 / (y * y) - 1.0 / y) - ei_neg(y))!
                double g_m2 = 0.5 * (std::exp(-y) * (1.0 / (y * y) - 1.0 / y) - ei_neg(y));
                rec_s += std::pow(PI * g2, 2.0) * g_m2;
            }
    double zero = -std::pow(alpha, 3.5) / 3.5 + std::pow(alpha, 2.0) / 2.0;
    return (zero + real_s + rec_s) * std::pow(PI, 3.5) / std::tgamma(3.5);
}

void dual_3d(const double b[3][3], double d[3][3]) {
    auto cross = [](const double u[3], const double v[3], double o[3]) {
        o[0] = u[1] * v[2] - u[2] * v[1];
        o[1] = u[2] * v[0] - u[0] * v[2];
        o[2] = u[0] * v[1] - u[1] * v[0];
    };
    double c0[3], c1[3], c2[3];
    cross(b[1], b[2], c0);
    cross(b[2], b[0], c1);
    cross(b[0], b[1], c2);
    double det = b[0][0] * c0[0] + b[0][1] * c0[1] + b[0][2] * c0[2];
    for (int j = 0; j < 3; ++j) {
        d[0][j] = c0[j] / det;
        d[1][j] = c1[j] / det;
        d[2][j] = c2[j] / det;
    }
}

} // namespace

int main() {
    double B = solve_B_cpp();
    double b1 = 0.5 * std::pow(0.75 * PI, 2.0 / 3.0);
    double e0 = (3.0 / 7.0) * B / b1;

    // H2 Weinbaum at optimal (zeta=1.1937, R=1.401... evaluated at standard benchmark (1.193, 1.430))
    double E_h2 = h2_weinbaum_cpp(1.193, 1.430);
    double E_h2_bench = h2_weinbaum_cpp(1.19, 1.42);
    double K_check = 0.0;
    {
        double w = 2.0, ew = std::exp(-w), e2w = std::exp(-2.0 * w);
        double S = (1.0 + w + w * w / 3.0) * ew;
        double Sp = (1.0 - w + w * w / 3.0) * std::exp(w);
        double gamma_E = 0.5772156649015328606;
        K_check = 0.2 * (-e2w * (-3.125 + 5.75 * w + 3.0 * w * w + w * w * w / 3.0) +
                  (6.0 / w) * (S * S * (gamma_E + std::log(w)) + Sp * Sp * ei_neg(4.0 * w) - 2.0 * S * Sp * ei_neg(2.0 * w)));
    }

    double sc[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    double hb = 0.5 * std::cbrt(2.0);
    double bcc[3][3] = {{hb, hb, -hb}, {-hb, hb, hb}, {hb, -hb, hb}};
    double hf = 0.5 * std::cbrt(4.0);
    double fcc[3][3] = {{0, hf, hf}, {hf, 0, hf}, {hf, hf, 0}};
    double d_sc[3][3], d_bcc[3][3], d_fcc[3][3];
    dual_3d(sc, d_sc);
    dual_3d(bcc, d_bcc);
    dual_3d(fcc, d_fcc);

    double e1_sc = ewald_coulomb_bravais(sc, d_sc, 1.0);
    double e1_bcc = ewald_coulomb_bravais(bcc, d_bcc, 1.0);
    double e1_fcc = ewald_coulomb_bravais(fcc, d_fcc, 1.0);
    double e7_sc = ewald_r7_bravais(sc, d_sc, 1.0);
    double e7_bcc = ewald_r7_bravais(bcc, d_bcc, 1.0);
    double e7_fcc = ewald_r7_bravais(fcc, d_fcc, 1.0);

    // Unused helper suppression not needed: verify gamma_upper_int(1, 2.0) == e^-2
    double g1_err = std::abs(gamma_upper_int(1, 2.0) - std::exp(-2.0));

    std::cout << std::setprecision(16);
    std::cout << "{\n"
              << "  \"T1_B_rk4\": " << B << ",\n"
              << "  \"T1_e0_rk4\": " << e0 << ",\n"
              << "  \"T3_H2_weinbaum_1p193_1p430\": " << E_h2 << ",\n"
              << "  \"T3_H2_weinbaum_1p19_1p42\": " << E_h2_bench << ",\n"
              << "  \"T3_sugiura_K_zeta1_R2\": " << K_check << ",\n"
              << "  \"T4_E_SC_0p5\": " << e1_sc << ",\n"
              << "  \"T4_E_BCC_0p5\": " << e1_bcc << ",\n"
              << "  \"T4_E_FCC_0p5\": " << e1_fcc << ",\n"
              << "  \"T4_E_SC_3p5\": " << e7_sc << ",\n"
              << "  \"T4_E_BCC_3p5\": " << e7_bcc << ",\n"
              << "  \"T4_E_FCC_3p5\": " << e7_fcc << ",\n"
              << "  \"gamma1_sanity_err\": " << g1_err << "\n"
              << "}\n";
    return 0;
}
