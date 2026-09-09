from ansys.aedt.core import Hfss
import itertools
import numpy as np
import pandas as pd

hfss = Hfss(
    project=r"C:\Users\yaswa\Documents\Ansoft\Project2.aedt",
    design="HFSSDesign2"
)

# ---------------------------------------------------------------
# Helper: pull S11/S21 (in dB) vs frequency from the current solve
# ---------------------------------------------------------------
def get_s_params():
    data = hfss.post.get_solution_data(
        expressions=["S(1,1)", "S(2,1)"],
        setup_sweep_name="Setup1 : Sweep",
    )
    mag, phase = data.full_matrix_mag_phase

    s11_arr = mag["S(1,1)"]
    s21_arr = mag["S(2,1)"]

    freqs   = s11_arr[:, -2]   # frequency column
    s11_mag = s11_arr[:, -1]
    s21_mag = s21_arr[:, -1]

    s11_db = 20 * np.log10(s11_mag)
    s21_db = 20 * np.log10(s21_mag)

    return freqs, s11_db, s21_db


# ---------------------------------------------------------------
# STEP 1: Sanity-check solve before the full sweep
# ---------------------------------------------------------------
hfss.analyze()
freqs, s11_db, s21_db = get_s_params()

print("Sanity check — first few points:")
for f, a, b in list(zip(freqs, s11_db, s21_db))[:5]:
    print(f"{f:.3f} GHz -> S11={a:.2f} dB, S21={b:.2f} dB")

input("Check the values above look reasonable, then press Enter to start the full sweep...")

# ---------------------------------------------------------------
# STEP 2: Parametric sweep — edit variable names/ranges as needed
# Names match your Properties panel: Wf, L1, r1 (=R), W2, W3, L4, L5, ...
# ---------------------------------------------------------------
param_ranges = {
    "Wf": [2.5, 3.0],
    "L1": [2.0, 2.5],
    "r1": [8.0, 8.4],   # patch radius R
}

results = []
keys = list(param_ranges.keys())
combos = list(itertools.product(*param_ranges.values()))
print(f"Total combinations to run: {len(combos)}")

for i, combo in enumerate(combos, start=1):
    params = dict(zip(keys, combo))
    print(f"[{i}/{len(combos)}] Running {params}")

    for name, val in params.items():
        hfss[name] = f"{val}mm"

    hfss.analyze()
    freqs, s11_db, s21_db = get_s_params()

    for f, a, b in zip(freqs, s11_db, s21_db):
        row = {**params, "freq_GHz": f, "S11_dB": a, "S21_dB": b}
        results.append(row)

    # Save after every combo so a crash mid-sweep doesn't lose everything
    pd.DataFrame(results).to_csv("uwb_mimo_sweep_data.csv", index=False)

df = pd.DataFrame(results)
print("Done. Shape:", df.shape)
print(df.head())
