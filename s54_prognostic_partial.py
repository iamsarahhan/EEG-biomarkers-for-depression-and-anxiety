# -*- coding: utf-8 -*-
"""s54: is the prognostic signal independent of baseline severity?
Partial Spearman of baseline marker with symptom change, controlling for
baseline score, plus the marker-severity and severity-change couplings."""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"
RNG = np.random.default_rng(20261125); PERM = 2000

V = pd.read_csv(OUT/"program_visit_dataset.csv", low_memory=False).drop_duplicates("session")
V = V[V.ID != "I020"]
sp = pd.read_csv(OUT/"specparam_features.csv"); sp = sp[sp.block=="baseline"]
ec = pd.read_csv(OUT/"extconn_features.csv")
sig = pd.read_csv(OUT/"sigma_features.csv")

def frame(feat_df, col, stage):
    fd = feat_df
    if "stage" in fd.columns:                 # features carry their own stage
        fd = fd[fd.stage == stage]
    fd = fd[["session", col]].drop_duplicates("session")
    d = V[V.stage == stage].merge(fd, on="session", how="left")
    d = d.dropna(subset=[col]).sort_values(["cohgrp","ID","visit"])
    g = d.groupby(["cohgrp","ID"])
    out = pd.DataFrame({"m":g[col].first(),"nv":g.visit.nunique(),
                        "bai0":g.BAI.first(),"bai1":g.BAI.last(),
                        "bdi0":g.BDI2.first(),"bdi1":g.BDI2.last()})
    out["dBAI"]=out.bai1-out.bai0; out["dBDI"]=out.bdi1-out.bdi0
    return out[out.nv>=2].reset_index()

def partial_spear(x, y, z):
    """Spearman of x,y controlling z, via ranks + residualisation."""
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    def resid(a, b):
        b1 = np.c_[np.ones(len(b)), b]
        return a - b1 @ np.linalg.lstsq(b1, a, rcond=None)[0]
    ex, ey = resid(rx, rz), resid(ry, rz)
    r = np.corrcoef(ex, ey)[0,1]
    hits = 0
    for _ in range(PERM):
        if abs(np.corrcoef(RNG.permutation(ex), ey)[0,1]) >= abs(r): hits += 1
    return r, hits/PERM

MK = [("theta-gamma PAC (F->P)", ec, "pac_thetagamma_FP", "W", "dBAI", "bai0"),
      ("aperiodic offset (global)", sp, "ap_offset_global", "W", "dBAI", "bai0"),
      ("aperiodic exponent (global)", sp, "ap_exponent_global", "W", "dBAI", "bai0"),
      ("sigma F-P iCoh", sig, "sigma_icoh_FP", "N2", "dBDI", "bdi0"),
      ("alpha F-P wPLI", ec, "wpli_alpha_FP", "W", "dBAI", "bai0")]
rows=[]
for name, df, col, stage, dcol, bcol in MK:
    f = frame(df, col, stage).dropna(subset=["m", dcol, bcol])
    if len(f) < 12: continue
    r_raw,_ = spearmanr(f.m, f[dcol])
    r_sev,_ = spearmanr(f.m, f[bcol])            # marker vs baseline severity
    r_rtm,_ = spearmanr(f[bcol], f[dcol])        # severity vs change (RTM)
    r_par, p_par = partial_spear(f.m.values, f[dcol].values, f[bcol].values)
    rows.append(dict(marker=name, outcome=dcol, n=len(f),
                     rho_raw=round(r_raw,3), rho_marker_vs_baseline=round(r_sev,3),
                     rho_baseline_vs_change=round(r_rtm,3),
                     rho_partial=round(r_par,3), p_perm_partial=p_par))
T=pd.DataFrame(rows); T.to_csv(OUT/"s54_prognostic_partial.csv", index=False)
print(T.to_string(index=False))
