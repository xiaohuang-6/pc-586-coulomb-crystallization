"""Adversarial tamper test suite (36 independent checks) for PC-586.

Verifies that every theorem invariant, optimization guard, manifest hash,
cross-check tolerance, audit integrity check, and Markdown hygiene check
strictly REJECTS tampered inputs.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import enforce_debug_mode
from verify_markdown import check_markdown

enforce_debug_mode()

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
SCRIPTS = REPO / "scripts"


def main() -> None:
    passed = 0
    failed = []

    def expect_reject(name: str, ok_to_reject: bool, detail: str = "") -> None:
        nonlocal passed
        if ok_to_reject:
            passed += 1
        else:
            failed.append(f"{name}: {detail}")

    # Load baseline verified JSONs
    t1 = json.loads((DATA / "results_t1.json").read_text(encoding="utf-8"))
    t2 = json.loads((DATA / "results_t2.json").read_text(encoding="utf-8"))
    t3 = json.loads((DATA / "results_t3.json").read_text(encoding="utf-8"))
    t4 = json.loads((DATA / "results_t4.json").read_text(encoding="utf-8"))
    cc = json.loads((DATA / "results_cross_check.json").read_text(encoding="utf-8"))
    aud = json.loads((DATA / "audit_report.json").read_text(encoding="utf-8"))

    # --- Group A: Python optimization refusal (exit code MUST be literally 2) ---
    for idx, (label, args, env_extra) in enumerate([
        ("T01_refuse_python_O", [sys.executable, "-O", str(SCRIPTS / "prove_theorem_1.py")], {}),
        ("T02_refuse_python_OO", [sys.executable, "-OO", str(SCRIPTS / "prove_theorem_4.py")], {}),
        ("T03_refuse_PYTHONOPTIMIZE_1", [sys.executable, str(SCRIPTS / "manifest_check.py"), "verify"], {"PYTHONOPTIMIZE": "1"}),
        ("T04_refuse_PYTHONOPTIMIZE_2", [sys.executable, str(SCRIPTS / "audit_literature.py")], {"PYTHONOPTIMIZE": "2"}),
    ], 1):
        env = os.environ.copy()
        env.update(env_extra)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        r = subprocess.run(args, env=env, capture_output=True, text=True, timeout=20)
        expect_reject(label, r.returncode == 2, f"got rc={r.returncode}")

    # --- Group B: Theorem 1 TF & Brezis-Lieb spherical invariants ---
    def check_t1(d: dict) -> bool:
        import math
        B = float(d["neutral_atom"]["B"])
        b1 = float(d["neutral_atom"]["b1"])
        e0 = float(d["neutral_atom"]["e0_atomic_Ha"])
        lam = float(d["neutral_atom"]["lambda_sommerfeld"])
        gs = float(d["brezis_lieb_sphere"]["gamma_ball_stress"])
        gd = float(d["brezis_lieb_sphere"]["gamma_ball_dual"])
        if abs((3.0 / 7.0) * B / b1 - e0) / e0 > 1e-12:
            return False
        if abs(lam * lam + 7.0 * lam - 6.0) > 1e-12:
            return False
        if abs(gs - gd) / gs > 1e-10:
            return False
        if abs(float(d["symbolic"]["u0_ball_ext_exact_float"]) - 0.0) <= 0.0:
            return False
        if gs <= float(d["symbolic"]["u0_ball_stress_lb_float"]):
            return False
        if d["symbolic"]["baker_coeffs_str"][3] != "4/3":
            return False
        if d["symbolic"]["baker_coeffs_str"][6] != "1/3":
            return False
        return True

    expect_reject("T05_t1_baseline_valid", check_t1(t1), "baseline failed")
    for name, mut in [
        ("T06_t1_tamper_B", lambda d: d["neutral_atom"].__setitem__("B", "1.6000000000000")),
        ("T07_t1_tamper_e0", lambda d: d["neutral_atom"].__setitem__("e0_atomic_Ha", "0.7500000000")),
        ("T08_t1_tamper_lambda", lambda d: d["neutral_atom"].__setitem__("lambda_sommerfeld", "0.7730")),
        ("T09_t1_tamper_gamma_dual", lambda d: d["brezis_lieb_sphere"].__setitem__("gamma_ball_dual", "9.9999")),
        ("T10_t1_tamper_gamma_below_lb", lambda d: (d["brezis_lieb_sphere"].__setitem__("gamma_ball_stress", "1e-6"), d["brezis_lieb_sphere"].__setitem__("gamma_ball_dual", "1e-6"))),
        ("T11_t1_tamper_baker_a3", lambda d: d["symbolic"]["baker_coeffs_str"].__setitem__(3, "2/3")),
        ("T12_t1_tamper_baker_a6", lambda d: d["symbolic"]["baker_coeffs_str"].__setitem__(6, "1/2")),
    ]:
        bad = json.loads(json.dumps(t1))
        mut(bad)
        expect_reject(name, not check_t1(bad), "tamper not caught")

    # --- Group C: Theorem 2 1D TFW invariants ---
    def check_t2(d: dict) -> bool:
        if d["symbolic"]["dH_dx_on_shell"] != "0":
            return False
        eq = d["equilibrium_crystal"]
        a_eq = eq["a_eq"]
        a_infl = eq["a_inflection_spinodal"]
        if not (1.5 < a_eq < a_infl < 4.0):
            return False
        if abs(eq["P_beltrami_at_eq"]) >= 1e-8 or eq["E_second_deriv_at_eq"] <= 0 or eq["binding_energy_E_atom_minus_E_min"] <= 0:
            return False
        for pc in d["pressure_and_convexity_checks"]:
            if pc["rel_err"] >= 1e-3:
                return False
            if (pc["P_beltrami"] > 0) != (pc["a"] < a_eq):
                return False
            if (pc["E_second_deriv"] > 0) != (pc["a"] < a_infl):
                return False
        for dc in d["dimerization_stability"]:
            if (dc["kappa_dim"] > 0) != (dc["a"] < a_infl):
                return False
        return True

    expect_reject("T13_t2_baseline_valid", check_t2(t2), "baseline failed")
    for name, mut in [
        ("T14_t2_tamper_beltrami", lambda d: d["symbolic"].__setitem__("dH_dx_on_shell", "1")),
        ("T15_t2_tamper_pressure_sign", lambda d: d["pressure_and_convexity_checks"][0].__setitem__("P_beltrami", -0.1)),
        ("T16_t2_tamper_convexity", lambda d: d["pressure_and_convexity_checks"][0].__setitem__("E_second_deriv", -0.01)),
        ("T17_t2_tamper_pressure_err", lambda d: d["pressure_and_convexity_checks"][0].__setitem__("rel_err", 0.05)),
        ("T18_t2_tamper_dimer_kappa", lambda d: d["dimerization_stability"][0].__setitem__("kappa_dim", -1.0)),
    ]:
        bad = json.loads(json.dumps(t2))
        mut(bad)
        expect_reject(name, not check_t2(bad), "tamper not caught")

    # --- Group D: Theorem 3 3D BO invariants ---
    def check_t3(d: dict) -> bool:
        w = d["H2_certificate"]["Weinbaum_optimized"]
        if float(w["E_per_nucleus_Ha"]) >= -0.5:
            return False
        if abs(float(w["virial_2T_plus_V"])) > 1e-10:
            return False
        if d["symbolic"]["hydrogen_polarizability_exact"] != "9/2":
            return False
        if abs(float(d["London_C6_HH"]["C6_HH_best"]) - 6.4990267054) > 1e-5:
            return False
        if float(d["He_hylleraas_3term"]["E_3term_Ha"]) >= -2.90:
            return False
        for row in d["stability_of_matter_bounds"]["rows"]:
            if float(row["LB_LT_FHJN_2021_proved_Ha"]) >= float(row["E_TF_atom_Ha"]):
                return False
        return True

    expect_reject("T19_t3_baseline_valid", check_t3(t3), "baseline failed")
    for name, mut in [
        ("T20_t3_tamper_h2_nobinding", lambda d: d["H2_certificate"]["Weinbaum_optimized"].__setitem__("E_per_nucleus_Ha", "-0.499")),
        ("T21_t3_tamper_h2_virial", lambda d: d["H2_certificate"]["Weinbaum_optimized"].__setitem__("virial_2T_plus_V", "1e-5")),
        ("T22_t3_tamper_alpha_H", lambda d: d["symbolic"].__setitem__("hydrogen_polarizability_exact", "4")),
        ("T23_t3_tamper_C6", lambda d: d["London_C6_HH"].__setitem__("C6_HH_best", "6.40")),
        ("T24_t3_tamper_He", lambda d: d["He_hylleraas_3term"].__setitem__("E_3term_Ha", "-2.85")),
        ("T25_t3_tamper_SM_LB", lambda d: d["stability_of_matter_bounds"]["rows"][0].__setitem__("LB_LT_FHJN_2021_proved_Ha", "-0.1")),
    ]:
        bad = json.loads(json.dumps(t3))
        mut(bad)
        expect_reject(name, not check_t3(bad), "tamper not caught")

    # --- Group E: Theorem 4 Epstein zeta & self-duality invariants ---
    def check_t4(d: dict) -> bool:
        if d["orderings"]["coulomb_2s_1"][0] != "BCC":
            return False
        if d["orderings"]["brezis_lieb_pairwise_2s_7"][0] not in ("FCC", "HCP_ideal"):
            return False
        if float(d["gaps"]["self_duality_2s_1p5_BCC_minus_FCC"]) > 1e-50:
            return False
        if float(d["gaps"]["theta_1_BCC_minus_FCC"]) > 1e-50:
            return False
        if float(d["gaps"]["functional_eq_BCC_0p5_vs_FCC_1_err"]) > 1e-50:
            return False
        if abs(float(d["lattices"]["BCC"]["s_0p5_coulomb"]["madelung_Ry_r_s"]) - 1.79185851) > 1e-6:
            return False
        return True

    expect_reject("T26_t4_baseline_valid", check_t4(t4), "baseline failed")
    for name, mut in [
        ("T27_t4_tamper_coul_order", lambda d: d["orderings"]["coulomb_2s_1"].__setitem__(0, "SC")),
        ("T28_t4_tamper_self_duality", lambda d: d["gaps"].__setitem__("self_duality_2s_1p5_BCC_minus_FCC", "1e-20")),
        ("T29_t4_tamper_theta_sd", lambda d: d["gaps"].__setitem__("theta_1_BCC_minus_FCC", "1e-20")),
        ("T30_t4_tamper_fe_err", lambda d: d["gaps"].__setitem__("functional_eq_BCC_0p5_vs_FCC_1_err", "1e-10")),
        ("T31_t4_tamper_madelung", lambda d: d["lattices"]["BCC"]["s_0p5_coulomb"].__setitem__("madelung_Ry_r_s", "1.7920")),
    ]:
        bad = json.loads(json.dumps(t4))
        mut(bad)
        expect_reject(name, not check_t4(bad), "tamper not caught")

    # --- Group F: Cross-check, audit report, Markdown hygiene, manifest ---
    expect_reject("T32_cc_sphere_and_ball_bound", cc["sphere_1d_check"]["stress_rel_err"] < 1e-4 and cc["ball_lower_than_all_polyhedra_dual"], "cross-check fail")
    expect_reject("T33_audit_dynamic_no_hardcoded_verified", all(("verified" not in c and "confirmed" not in c) for c in aud["checked_by_calculation"]) and aud["n_checked_by_calculation"] == len(aud["checked_by_calculation"]) and aud["n_flagged"] == sum(1 for c in aud["checked_by_calculation"] if c["flagged"]), "audit schema fail")

    # Markdown hygiene tamper tests
    good_headers = "\n".join(f"### {h}\n\ntext\n" for h in [
        "Problem", "Which open part does this address?", "Earlier submissions this builds on",
        "Result", "Claim", "Checker verdict", "Materials", "AI trajectory", "Sources used",
        "Tools used", "AI models and settings", "Harness", "Approximate AI working time",
        "Tokens or cost", "Contributors", "Notes", "Confirmation", "Credit consent",
    ])
    expect_reject("T34_md_reject_unbalanced_dollar", len(check_markdown(good_headers + " $x")) > 0, "missed unbalanced $")
    expect_reject("T35_md_reject_nested_h4_and_gt_math", len(check_markdown(good_headers + "\n#### bad\n> ```math\nx\n> ```\n")) >= 2, "missed #### or > ```math")

    # Manifest SHA-256 tamper test in isolated temp copy
    with tempfile.TemporaryDirectory() as td:
        tmp_repo = Path(td) / "repo"
        shutil.copytree(REPO, tmp_repo, ignore=shutil.ignore_patterns(".git", "__pycache__", "logs"))
        target = tmp_repo / "data" / "results_t1.json"
        target.write_text(target.read_text(encoding="utf-8") + " ", encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        r = subprocess.run([sys.executable, "-B", str(tmp_repo / "scripts" / "manifest_check.py"), "verify"], env=env, capture_output=True, text=True, timeout=20)
        expect_reject("T36_manifest_reject_modified_byte", r.returncode != 0, "manifest failed to reject modified byte")

    total = passed + len(failed)
    print(f"TAMPER TESTS: {passed}/{total} passed")
    if failed:
        for msg in failed:
            print(f"  FAIL: {msg}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
