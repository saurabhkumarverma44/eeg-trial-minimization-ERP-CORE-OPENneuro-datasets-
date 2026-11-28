"""Slope of mean balanced accuracy on ln N averaged over all six ERP CORE components,
with a subject cluster bootstrap interval (2,000 resamples, seed 42).
Reads results/per_fold/*.csv and prints one line per model."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/per_fold")
cols = ["paradigm", "model", "step", "subject", "ba"]
frames = [
    pd.read_csv(root / "fold_accuracy_classical.csv").rename(columns={"bal_acc": "ba"})[cols],
]
gat = pd.read_csv(root / "fold_accuracy_gat.csv").rename(columns={"bal_acc": "ba"})
gat["model"] = "GAT"
frames.append(gat[cols])
for name, label in [("cnn1d", "CNN-1D"), ("eegnet", "EEGNet"), ("eegnet_mmn", "EEGNet")]:
    x = pd.read_csv(root / f"fold_accuracy_{name}.csv").rename(columns={"balanced_accuracy": "ba"})
    x["model"] = label
    frames.append(x[cols])
df = pd.concat(frames, ignore_index=True)
df = df[df["step"].astype(str) != "full"].copy()
df["step"] = df["step"].astype(int)
# same rule as analysis_v3.py: keep the last row per paradigm, model, step and subject
df = df.drop_duplicates(["paradigm", "model", "step", "subject"], keep="last")
df = df.dropna(subset=["ba"])

def mean_slope(by_paradigm):
    out = []
    for h in by_paradigm.values():
        m = h.groupby("step")["ba"].mean()
        out.append(np.polyfit(np.log(m.index.values.astype(float)), m.values, 1)[0])
    return float(np.mean(out))

rng = np.random.default_rng(42)
for model, g in df.groupby("model"):
    pars = {p: h for p, h in g.groupby("paradigm")}
    point = mean_slope(pars)
    reps = []
    for _ in range(2000):
        boot = {}
        for p, h in pars.items():
            subs = h["subject"].unique()
            pick = rng.choice(subs, len(subs))
            boot[p] = h.set_index("subject").loc[pick].reset_index()
        reps.append(mean_slope(boot))
    lo, hi = np.percentile(reps, [2.5, 97.5])
    print(f"{model}: slope {point:.4f}  95% interval {lo:.4f} to {hi:.4f}")
