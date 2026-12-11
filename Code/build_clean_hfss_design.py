"""
Clean, Fully Parametric & Connected HFSS CAD Builder (HFSSDesign_Clean)
======================================================================
Rebuilds the Saha et al. (IEEE NCC 2026) UWB MIMO antenna inside Project2.aedt
as a new design 'HFSSDesign_Clean' fixing all 4 CAD defects of HFSSDesign2:

  1. Left & right triangular flag arms are anchored parametrically to the stem
     edges (zero floating gaps for any valid W2, W3, L6, q, d).
  2. Diagonal flag struts use parametric 4-point polygons instead of rotated
     boxes with hardcoded Move vectors (never detach when L4/W3/r1 change).
  3. Both radiators and both ground stubs remain 100% mirror-symmetric around
     X_mid = Wg / 2 (W1 = d - 2*q - 2*W2 couples automatically with d).
  4. Vertical stems + top flags stay strictly inside [0, Wg] x [0, Ls].

Usage:
    python Code/build_clean_hfss_design.py [--verify-baseline]
"""

import os
import sys
import math
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ansys.aedt.core import Hfss

AEDT_PATH = r"C:\Users\yaswa\Documents\Ansoft\Project2.aedt"
CLEAN_DESIGN_NAME = "HFSSDesign_Clean"

BASELINE = {
    "W2": 1.5, "W3": 12.4, "L4": 32.6, "L6": 1.0,
    "d": 20.0, "q": 2.5, "Wf": 3.0, "L1": 2.5, "r1": 8.4,
}


def build_clean_design(verify_baseline=True):
    print("=" * 68)
    print(f"  BUILDING PARAMETRIC CONNECTED DESIGN: '{CLEAN_DESIGN_NAME}'")
    print("=" * 68)

    hfss = Hfss(project=AEDT_PATH, design=CLEAN_DESIGN_NAME, non_graphical=False)

    # Clear any existing objects/setup if re-running cleanly
    existing = list(hfss.modeler.object_names)
    if existing:
        hfss.modeler.delete(existing)
    for b in list(hfss.boundaries):
        b.delete()
    for s in list(hfss.setups):
        s.delete()

    # 1. Fixed Board & Baseline Variables
    vars_init = {
        "Ls": "33.6mm",
        "Lg": "11mm",
        "Wg": "56.6mm",
        "t": "1.6mm",
        "Lf": "19.4mm",
        "L2": "10mm",
        "L3": "1mm",
        "W2": f"{BASELINE['W2']}mm",
        "W3": f"{BASELINE['W3']}mm",
        "L4": f"{BASELINE['L4']}mm",
        "L6": f"{BASELINE['L6']}mm",
        "d": f"{BASELINE['d']}mm",
        "q": f"{BASELINE['q']}mm",
        "Wf": f"{BASELINE['Wf']}mm",
        "L1": f"{BASELINE['L1']}mm",
        "r1": f"{BASELINE['r1']}mm",
    }
    for k, v in vars_init.items():
        hfss[k] = v

    # Derived symmetric expressions (evaluated dynamically by HFSS!)
    hfss["Xc1"] = "Wg/2 - d/2 - r1"
    hfss["Xc2"] = "Wg/2 + d/2 + r1"
    hfss["X_stemL_out"] = "Wg/2 - d/2 + q"
    hfss["X_stemL_in"] = "X_stemL_out + W2"
    hfss["X_stemR_in"] = "Wg/2 + d/2 - q - W2"
    hfss["X_stemR_out"] = "Wg/2 + d/2 - q"
    hfss["W1_dyn"] = "X_stemR_in - X_stemL_in"
    hfss["Y_flag_top"] = "L4 + L6"
    hfss["ArmLen"] = "W3 - W2"
    # Diagonal drop matching 23 deg angle of Saha et al. Fig. 2
    tan23 = math.tan(math.radians(23.0))
    hfss["DiagDrop"] = f"ArmLen * {tan23:.6f}"
    # Vertical thickness projection of diagonal strut of width L6 at 23 deg
    sec23 = 1.0 / math.cos(math.radians(23.0))
    hfss["DiagVertH"] = f"L6 * {sec23:.6f}"

    # 2. Airbox (Radiation Boundary) & FR4 Substrate
    airbox = hfss.modeler.create_box(
        origin=["-25mm", "-20mm", "-45mm"],
        sizes=["110mm", "75mm", "90mm"],
        name="AirBox",
        material="vacuum",
    )
    hfss.assign_radiation_boundary_to_objects(airbox, name="Rad1")

    hfss.modeler.create_box(
        origin=["0mm", "0mm", "0mm"],
        sizes=["Wg", "Ls", "t"],
        name="substrate",
        material="FR4_epoxy",
    )

    # 3. Top Radiators & Feedlines (z = t = 1.6 mm)
    c1 = hfss.modeler.create_circle("XY", ["Xc1", "Lf", "t"], "r1", name="Rad1")
    f1 = hfss.modeler.create_rectangle("XY", ["Xc1 - Wf/2", "0mm", "t"], ["Wf", "Lf"], name="Feed1")
    hfss.modeler.unite([c1.name, f1.name])

    c2 = hfss.modeler.create_circle("XY", ["Xc2", "Lf", "t"], "r1", name="Rad2")
    f2 = hfss.modeler.create_rectangle("XY", ["Xc2 - Wf/2", "0mm", "t"], ["Wf", "Lf"], name="Feed2")
    hfss.modeler.unite([c2.name, f2.name])

    # 4. Bottom Ground Plane + Symmetric Connected Flag Stubs (z = 0 mm)
    gnd_base = hfss.modeler.create_rectangle("XY", ["0mm", "0mm", "0mm"], ["Wg", "Lg"], name="Gnd_1")

    # Center partial-ground cutout (symmetric around Wg/2)
    cut_center = hfss.modeler.create_rectangle("XY", ["X_stemL_in", "L3", "0mm"], ["W1_dyn", "L2"], name="Cut_Center")
    # Symmetric feedline notches (Wf + 1mm wide, L1 tall)
    cut_f1 = hfss.modeler.create_rectangle("XY", ["Xc1 - (Wf + 1mm)/2", "Lg - L1", "0mm"], ["Wf + 1mm", "L1"], name="Cut_F1")
    cut_f2 = hfss.modeler.create_rectangle("XY", ["Xc2 - (Wf + 1mm)/2", "Lg - L1", "0mm"], ["Wf + 1mm", "L1"], name="Cut_F2")
    hfss.modeler.subtract(gnd_base, [cut_center.name, cut_f1.name, cut_f2.name], keep_originals=False)

    # Left & Right Vertical Stems (anchored to base ground from Y=L3 up to Y=L4+L6)
    stem_l = hfss.modeler.create_rectangle("XY", ["X_stemL_out", "L3", "0mm"], ["W2", "L4 + L6 - L3"], name="Stem_L")
    stem_r = hfss.modeler.create_rectangle("XY", ["X_stemR_in", "L3", "0mm"], ["W2", "L4 + L6 - L3"], name="Stem_R")

    # Left & Right Top Horizontal Flag Arms (flush with outer edge of stem, overlap 0.05mm for clean boolean)
    arm_l = hfss.modeler.create_rectangle(
        "XY", ["X_stemL_out - ArmLen", "L4", "0mm"], ["ArmLen + 0.05mm", "L6"], name="Arm_L"
    )
    arm_r = hfss.modeler.create_rectangle(
        "XY", ["X_stemR_out - 0.05mm", "L4", "0mm"], ["ArmLen + 0.05mm", "L6"], name="Arm_R"
    )

    # Left & Right Parametric Diagonal Flag Struts (closed 4-vertex polygons connecting tip to stem!)
    diag_l = hfss.modeler.create_polyline(
        points=[
            ["X_stemL_out - ArmLen", "L4 + 0.05mm", "0mm"],
            ["X_stemL_out - ArmLen + DiagVertH", "L4 + 0.05mm", "0mm"],
            ["X_stemL_out + 0.05mm", "L4 - DiagDrop", "0mm"],
            ["X_stemL_out + 0.05mm", "L4 - DiagDrop - DiagVertH", "0mm"],
        ],
        close_surface=True,
        cover_surface=True,
        name="Diag_L",
    )
    diag_r = hfss.modeler.create_polyline(
        points=[
            ["X_stemR_out + ArmLen", "L4 + 0.05mm", "0mm"],
            ["X_stemR_out + ArmLen - DiagVertH", "L4 + 0.05mm", "0mm"],
            ["X_stemR_out - 0.05mm", "L4 - DiagDrop", "0mm"],
            ["X_stemR_out - 0.05mm", "L4 - DiagDrop - DiagVertH", "0mm"],
        ],
        close_surface=True,
        cover_surface=True,
        name="Diag_R",
    )

    hfss.modeler.unite([gnd_base.name, stem_l.name, stem_r.name, arm_l.name, arm_r.name, diag_l.name, diag_r.name])

    # Assign Perfect E to copper sheets
    hfss.assign_perfecte_to_sheets(["Rad1", "Rad2", "Gnd_1"], name="PerfE_Copper")

    # 5. Lumped Ports (spanning y=0 edge from z=0 to z=t)
    # In AEDT XZ plane (WhichAxis='Y'), Width is ZSize and Height is XSize
    p1 = hfss.modeler.create_rectangle("XZ", ["Xc1 - Wf/2", "0mm", "0mm"], ["t", "Wf"], name="port1")
    p2 = hfss.modeler.create_rectangle("XZ", ["Xc2 - Wf/2", "0mm", "0mm"], ["t", "Wf"], name="port2")
    print(f"    port1 bbox = {[round(x, 4) for x in p1.bounding_box]}")
    print(f"    port2 bbox = {[round(x, 4) for x in p2.bounding_box]}")

    hfss.lumped_port(
        assignment=p1.name,
        integration_line=hfss.axis_directions.ZPos,
        impedance=50,
        name="1",
    )
    hfss.lumped_port(
        assignment=p2.name,
        integration_line=hfss.axis_directions.ZPos,
        impedance=50,
        name="2",
    )

    # 6. Solution Setup & Sweep matching HFSSDesign2
    setup = hfss.create_setup("Setup1")
    setup.props["Frequency"] = "6.5GHz"
    setup.props["MaxDeltaS"] = 0.02
    setup.props["MaximumPasses"] = 18
    setup.props["SaveAnyFields"] = True

    setup.add_sweep(
        name="Sweep",
        sweep_type="Interpolating",
        RangeType="LinearCount",
        RangeStart="1GHz",
        RangeEnd="14GHz",
        RangeCount=550,
        InterpTolerance=0.5,
    )

    hfss.insert_infinite_sphere(
        phi_start=0, phi_stop=360, phi_step=10,
        theta_start=0, theta_stop=180, theta_step=10,
        name="Sphere_3D",
    )

    # Validate geometry bounding boxes
    print("\n[+] Geometry Validation (Baseline Dimensions):")
    for obj_name in ["substrate", "Rad1", "Rad2", "Gnd_1"]:
        obj = hfss.modeler.objects_by_name[obj_name]
        print(f"    {obj_name:10s} bbox = {[round(x, 4) for x in obj.bounding_box]}")

    hfss.save_project()

    if verify_baseline:
        print("\n[*] Solving Saha et al. Baseline on HFSSDesign_Clean...")
        t0 = time.time()
        hfss.analyze_setup("Setup1")
        print(f"[+] Baseline solved in {time.time() - t0:.1f} s")

        data = hfss.post.get_solution_data(
            expressions=["S(1,1)", "S(1,2)", "S(2,1)", "S(2,2)"],
            setup_sweep_name="Setup1 : Sweep",
        )
        mag, phase = data.full_matrix_mag_phase
        freqs = mag["S(1,1)"][:, -2]
        s11_db = 20.0 * np.log10(np.maximum(mag["S(1,1)"][:, -1], 1e-15))
        s21_db = 20.0 * np.log10(np.maximum(mag["S(2,1)"][:, -1], 1e-15))
        s22_db = 20.0 * np.log10(np.maximum(mag["S(2,2)"][:, -1], 1e-15))

        band = (freqs >= 3.1) & (freqs <= 10.6)
        print(f"    Baseline Clean CAD (3.1-10.6 GHz):")
        print(f"      Worst S11 = {np.max(s11_db[band]):.2f} dB (min {np.min(s11_db[band]):.2f} dB)")
        print(f"      Worst S21 = {np.max(s21_db[band]):.2f} dB (min {np.min(s21_db[band]):.2f} dB)")
        print(f"      Symmetry |S11 - S22| max = {np.max(np.abs(s11_db[band] - s22_db[band])):.4f} dB")

        pd.DataFrame({"freq_GHz": freqs, "S11_dB": s11_db, "S21_dB": s21_db, "S22_dB": s22_db}).to_csv(
            "hfss_clean_baseline_curves.csv", index=False
        )
        plt.figure(figsize=(9, 5))
        plt.plot(freqs, s11_db, "r-", lw=2, label="Clean CAD Baseline S11")
        plt.plot(freqs, s22_db, "m:", lw=2, label="Clean CAD Baseline S22 (Symmetry check)")
        plt.plot(freqs, s21_db, "b-", lw=2, label="Clean CAD Baseline S21")
        plt.axhline(-10.0, color="gray", ls="--", label="-10 dB")
        plt.axhline(-20.0, color="green", ls=":", label="-20 dB")
        plt.xlim(1.0, 14.0); plt.ylim(-50, 0); plt.grid(True, alpha=0.3); plt.legend()
        plt.title("HFSSDesign_Clean Verification: Saha et al. Baseline (1-14 GHz)", fontweight="bold")
        plt.xlabel("Frequency (GHz)"); plt.ylabel("Magnitude (dB)")
        plt.tight_layout()
        plt.savefig("hfss_clean_baseline_plot.png", dpi=220)
        plt.close()
        print("[+] Saved -> hfss_clean_baseline_curves.csv & hfss_clean_baseline_plot.png")

    hfss.release_desktop(close_desktop=False, close_projects=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-solve", action="store_true")
    args = parser.parse_args()
    build_clean_design(verify_baseline=not args.no_solve)
