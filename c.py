import pandas as pd
df = pd.read_csv("uwb_mimo_sweep_data.csv")
last_combo = df[(df.Wf==3.0) & (df.L1==2.5) & (df.r1==8.4)]
print(last_combo.head())
print(last_combo["S11_dB"].describe())