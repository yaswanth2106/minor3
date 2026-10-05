import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt

# ---------------------------------------------------------------
# Load data
# ---------------------------------------------------------------
df = pd.read_csv("uwb_mimo_sweep_data.csv")
print("Loaded:", df.shape)
print(df.head())

FEATURES = ["Wf", "L1", "r1", "freq_GHz"]
TARGETS = ["S11_dB", "S21_dB"]

X = df[FEATURES]
y = df[TARGETS]

# ---------------------------------------------------------------
# Train/test split
# IMPORTANT: with only 8 geometry combos, a random row-split will leak
# information (same combo's curve appears in both train and test at
# different frequencies). For a real held-out test, split by COMBO
# instead - hold one full geometry combo out entirely.
# ---------------------------------------------------------------
df["combo_id"] = df.groupby(FEATURES[:-1]).ngroup()  # group by Wf,L1,r1 (not freq)
combo_ids = df["combo_id"].unique()

test_combo = combo_ids[-1]  # hold out the last combo entirely
train_mask = df["combo_id"] != test_combo
test_mask = df["combo_id"] == test_combo

X_train, X_test = X[train_mask], X[test_mask]
y_train, y_test = y[train_mask], y[test_mask]

print(f"\nTrain rows: {len(X_train)}, Test rows: {len(X_test)} (held-out combo: {df[test_mask][FEATURES[:-1]].iloc[0].to_dict()})")

# ---------------------------------------------------------------
# Train surrogate model (one RandomForest per target, or MultiOutput)
# ---------------------------------------------------------------
model = RandomForestRegressor(n_estimators=300, max_depth=None, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# ---------------------------------------------------------------
# Evaluate
# ---------------------------------------------------------------
y_pred = model.predict(X_test)
y_pred = pd.DataFrame(y_pred, columns=TARGETS, index=y_test.index)

for target in TARGETS:
    mae = mean_absolute_error(y_test[target], y_pred[target])
    r2 = r2_score(y_test[target], y_pred[target])
    print(f"{target}: MAE={mae:.2f} dB, R2={r2:.3f}")

# ---------------------------------------------------------------
# Plot predicted vs actual for the held-out combo (sanity check)
# ---------------------------------------------------------------
freqs_test = X_test["freq_GHz"].values

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, target in zip(axes, TARGETS):
    ax.plot(freqs_test, y_test[target].values, label="HFSS (actual)", color="black")
    ax.plot(freqs_test, y_pred[target].values, label="Surrogate (predicted)", color="red", linestyle="--")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel(f"{target} (dB)")
    ax.set_title(f"{target}: held-out combo")
    ax.legend()
    ax.grid(True)

plt.tight_layout()
plt.savefig("surrogate_validation.png", dpi=150)
plt.show()

print("\nSaved plot to surrogate_validation.png")

# ---------------------------------------------------------------
# Feature importance (which geometry params matter most)
# ---------------------------------------------------------------
importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\nFeature importances:")
print(importances)