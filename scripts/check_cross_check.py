"""Cross-check validator integrating Python/SymPy/80-dps Arb outputs with
independent zero-warning ISO C++17 (cross_check.cpp and tf_brezis_lieb.cpp).
Computes exact non-additivity ratios eta_L = Gamma_WS(L) / (0.5 * Gamma_2 * E(L, 7/2))
for SC, BCC, and FCC, and checks mesh convergence.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import enforce_debug_mode, write_json

enforce_debug_mode()

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
OUT = DATA / "results_cross_check.json"


def main() -> None:
    t1 = json.loads((DATA / "results_t1.json").read_text(encoding="utf-8"))
    t3 = json.loads((DATA / "results_t3.json").read_text(encoding="utf-8"))
    t4 = json.loads((DATA / "results_t4.json").read_text(encoding="utf-8"))
    bl = json.loads((DATA / "brezis_lieb_3d.json").read_text(encoding="utf-8"))
    cc = json.loads((DATA / "cpp_cross_check.json").read_text(encoding="utf-8"))

    # 1. Cross-check T1, T3, T4 Arb vs independent C++17
    B_arb = float(t1["neutral_atom"]["B"])
    e0_arb = float(t1["neutral_atom"]["e0_atomic_Ha"])
    K_arb = float(t3["H2_certificate"]["sugiura_K_zeta1_R2"])
    E_sc_1 = float(t4["lattices"]["SC"]["s_0p5_coulomb"]["E_L_s"])
    E_bcc_1 = float(t4["lattices"]["BCC"]["s_0p5_coulomb"]["E_L_s"])
    E_fcc_1 = float(t4["lattices"]["FCC"]["s_0p5_coulomb"]["E_L_s"])
    E_sc_7 = float(t4["lattices"]["SC"]["s_3p5_brezis_lieb"]["E_L_s"])
    E_bcc_7 = float(t4["lattices"]["BCC"]["s_3p5_brezis_lieb"]["E_L_s"])
    E_fcc_7 = float(t4["lattices"]["FCC"]["s_3p5_brezis_lieb"]["E_L_s"])

    checks = {
        "T1_B_rel_err": abs(cc["T1_B_rk4"] - B_arb) / B_arb,
        "T1_e0_rel_err": abs(cc["T1_e0_rk4"] - e0_arb) / e0_arb,
        "T3_sugiura_K_rel_err": abs(cc["T3_sugiura_K_zeta1_R2"] - K_arb) / K_arb,
        "T4_E_SC_0p5_rel_err": abs(cc["T4_E_SC_0p5"] - E_sc_1) / abs(E_sc_1),
        "T4_E_BCC_0p5_rel_err": abs(cc["T4_E_BCC_0p5"] - E_bcc_1) / abs(E_bcc_1),
        "T4_E_FCC_0p5_rel_err": abs(cc["T4_E_FCC_0p5"] - E_fcc_1) / abs(E_fcc_1),
        "T4_E_SC_3p5_rel_err": abs(cc["T4_E_SC_3p5"] - E_sc_7) / E_sc_7,
        "T4_E_BCC_3p5_rel_err": abs(cc["T4_E_BCC_3p5"] - E_bcc_7) / E_bcc_7,
        "T4_E_FCC_3p5_rel_err": abs(cc["T4_E_FCC_3p5"] - E_fcc_7) / E_fcc_7,
        "gamma1_sanity_err": cc["gamma1_sanity_err"],
    }
    assert checks["T1_B_rel_err"] < 1e-8, f"T1 B C++ mismatch: {checks['T1_B_rel_err']}"
    assert checks["T3_sugiura_K_rel_err"] < 1e-12, f"T3 K mismatch: {checks['T3_sugiura_K_rel_err']}"
    for k in ["T4_E_SC_0p5_rel_err", "T4_E_BCC_0p5_rel_err", "T4_E_FCC_0p5_rel_err",
              "T4_E_SC_3p5_rel_err", "T4_E_BCC_3p5_rel_err", "T4_E_FCC_3p5_rel_err"]:
        assert checks[k] < 1e-13, f"{k} too large: {checks[k]}"

    # 2. Sphere 1D benchmark: C++17 vs 80-dps Arb
    G_ball_arb = float(t1["brezis_lieb_sphere"]["gamma_ball_stress"])
    sph_best = bl["sphere_1d"][-1]
    sph_stress_rel = abs(sph_best["gamma_stress"] - G_ball_arb) / G_ball_arb
    sph_dual_rel = abs(sph_best["gamma_dual"] - G_ball_arb) / G_ball_arb
    assert sph_stress_rel < 1e-4, f"Sphere C++ stress mismatch: {sph_stress_rel}"
    assert sph_dual_rel < 1e-4, f"Sphere C++ dual mismatch: {sph_dual_rel}"

    # 3. Diatomic 2D Brezis-Lieb Gamma_2 summary
    d_rows = bl["diatom_2d"]
    g2_best = d_rows[-1]["gamma2_total"]
    g2_prev = d_rows[-2]["gamma2_total"]
    g2_conv_rel = abs(g2_best - g2_prev) / g2_best

    # 4. 3D lattice Brezis-Lieb comparison: SC, BCC, FCC at finest mesh
    finest = {}
    for row in bl["lattices_3d"]:
        name = row["lattice"]
        if name not in finest or row["N"] > finest[name]["N"]:
            finest[name] = row

    pairwise_ref = {
        "SC": 0.5 * g2_best * E_sc_7,
        "BCC": 0.5 * g2_best * E_bcc_7,
        "FCC": 0.5 * g2_best * E_fcc_7,
    }
    lattice_summary = {}
    for name in ["SC", "BCC", "FCC"]:
        r = finest[name]
        # Note: strictly concave dual energy gives lower bound (up to discretization)
        # Check mesh drift from N=32 to N=40
        rows_n = sorted([x for x in bl["lattices_3d"] if x["lattice"] == name], key=lambda x: x["N"])
        drift_dual = abs(rows_n[-1]["gamma_dual"] - rows_n[-2]["gamma_dual"]) / rows_n[-1]["gamma_dual"]
        drift_stress = abs(rows_n[-1]["gamma_stress"] - rows_n[-2]["gamma_stress"]) / rows_n[-1]["gamma_stress"]
        lattice_summary[name] = {
            "N_finest": r["N"],
            "gamma_dual": r["gamma_dual"],
            "gamma_stress": r["gamma_stress"],
            "rel_dual_vs_stress": r["rel_dual_vs_stress"],
            "drift_dual_last_refinement": drift_dual,
            "drift_stress_last_refinement": drift_stress,
            "pairwise_0p5_G2_E7": pairwise_ref[name],
            "non_additivity_ratio_dual": r["gamma_dual"] / pairwise_ref[name],
            "non_additivity_ratio_stress": r["gamma_stress"] / pairwise_ref[name],
            "ratio_to_ball": r["gamma_dual"] / G_ball_arb,
            "vol_check": r["vol_check"],
        }

    order_dual = sorted(["SC", "BCC", "FCC"], key=lambda n: lattice_summary[n]["gamma_dual"])
    order_stress = sorted(["SC", "BCC", "FCC"], key=lambda n: lattice_summary[n]["gamma_stress"])

    payload = {
        "arb_vs_cpp_checks": checks,
        "sphere_1d_check": {
            "G_ball_arb": G_ball_arb,
            "G_ball_cpp_stress": sph_best["gamma_stress"],
            "G_ball_cpp_dual": sph_best["gamma_dual"],
            "stress_rel_err": sph_stress_rel,
            "dual_rel_err": sph_dual_rel,
        },
        "diatom_2d_summary": {
            "Gamma_2_best": g2_best,
            "Gamma_2_conv_rel": g2_conv_rel,
            "t_max": d_rows[-1]["t_max"],
            "tail_fraction": d_rows[-1]["gamma2_tail"] / g2_best,
        },
        "lattice_3d_summary": lattice_summary,
        "ordering_dual": order_dual,
        "ordering_stress": order_stress,
        "pairwise_r7_ordering": sorted(["SC", "BCC", "FCC"], key=lambda n: pairwise_ref[n]),
        "ball_lower_than_all_polyhedra_dual": all(lattice_summary[n]["gamma_dual"] > G_ball_arb for n in ["SC", "BCC", "FCC"]),
    }
    digest = write_json(OUT, payload)
    print(f"[CC] wrote {OUT} sha256={digest}")
    print(f"[CC] T1 B err={checks['T1_B_rel_err']:.2e}, T3 K err={checks['T3_sugiura_K_rel_err']:.2e}, T4 BCC 0.5 err={checks['T4_E_BCC_0p5_rel_err']:.2e}")
    print(f"[CC] Sphere 1D: arb={G_ball_arb:.10f}, cpp_stress={sph_best['gamma_stress']:.10f} (rel {sph_stress_rel:.2e}), cpp_dual={sph_best['gamma_dual']:.10f} (rel {sph_dual_rel:.2e})")
    print(f"[CC] Diatom Gamma_2 = {g2_best:.10f} (conv rel {g2_conv_rel:.2e}, tail frac {payload['diatom_2d_summary']['tail_fraction']:.2e})")
    print(f"[CC] 3D TF ordering (dual)={order_dual}, (stress)={order_stress}, pairwise={payload['pairwise_r7_ordering']}")
    for n in ["SC", "BCC", "FCC"]:
        ls = lattice_summary[n]
        print(f"[CC]   {n:3s}: dual={ls['gamma_dual']:.8f}, stress={ls['gamma_stress']:.8f} (ds_rel={ls['rel_dual_vs_stress']:.2e}), pair={ls['pairwise_0p5_G2_E7']:.8f}, eta={ls['non_additivity_ratio_dual']:.5f}, vol={ls['vol_check']:.6f}")


if __name__ == "__main__":
    main()
