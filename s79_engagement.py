# -*- coding: utf-8 -*-
"""
s79_engagement.py — the numbers behind the engagement figure.

Three things are computed, all of them within-session changes from the
pre-stimulation to the stimulation block, and all of them reported for
the stimulated and the unstimulated arm side by side.

  1  channel maps. The change in waking relative beta and theta at
     every electrode, in each arm, with a sign-flip permutation per
     channel and Benjamini-Hochberg correction across the montage.
     This is the scalp picture of physiological engagement and carries
     no claim about whether the direction is good or bad.

  2  the biomarker panel in healthy-direction units. Each marker is
     multiplied by the sign that makes a positive number mean "moved
     the way lower symptoms would predict", using the directions the
     manuscript already fixed for its own markers, so no marker's
     valence is decided after seeing the result.

  3  the clinical contrast that goes with it, carried over from s76.

Outputs: s79_channel_maps.csv, s79_marker_panel.csv
"""
from __future__ import annotations

import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s78_fig7_blocks as B

OUT = HERE / "outputs"
RNG = np.random.default_rng(20261126)
PERM = 5000

CHANS = ["Fp1", "Fp2", "F7", "F3", "F4", "F8", "T3", "C3", "Cz",
         "C4", "T4", "P3", "P4"]

# label, stage, column, +1 if HIGHER is the healthy direction.
# Directions are those already fixed in the manuscript's own analyses.
PANEL = [
    ("REM frontal θ", "REM", "pow_theta_rel_Frontal", +1, "depression"),
    ("wake α F–P coherence", "W", "icoh_alpha_Frontal_Parietal", +1,
     "anxiety"),
    ("N2 α F–P coherence", "N2", "icoh_alpha_Frontal_Parietal", +1,
     "anxiety"),
    ("N1 α F–F coherence", "N1", "icoh_alpha_Frontal_Frontal", -1,
     "depression"),
    ("N2 α F–F coherence", "N2", "icoh_alpha_Frontal_Frontal", -1,
     "depression"),
    ("N1 α F–T coherence", "N1", "icoh_alpha_Frontal_Temporal", -1,
     "depression"),
    ("N2 α F–T coherence", "N2", "icoh_alpha_Frontal_Temporal", -1,
     "depression"),
    ("N2 α PFC–F coherence", "N2", "icoh_alpha_PFC_Frontal", -1,
     "depression"),
    ("wake aperiodic offset", "W", "ap_offset_global", -1, "anxiety"),
    ("wake aperiodic exponent", "W", "ap_exponent_global", -1,
     "anxiety"),
]


def perm_sign(x):
    x = np.asarray(x, float)
    obs = x.mean()
    sd = x.std(ddof=1)
    hits = sum(abs(np.mean(x * RNG.choice([-1.0, 1.0], len(x)))) >= abs(obs)
               for _ in range(PERM))
    return obs, obs / sd if sd else np.nan, hits / PERM


def boot_ci(x, n=4000):
    x = np.asarray(x, float)
    sd = x.std(ddof=1)
    if not sd:
        return np.nan, np.nan
    bs = [np.mean(v := x[RNG.integers(0, len(x), len(x))]) / v.std(ddof=1)
          for _ in range(n)]
    return tuple(np.percentile(bs, [2.5, 97.5]))


def paired(d, col, stage):
    w = d[(d.stage == stage)
          & d.block.isin(["baseline", "stimulation 1"])]
    if col not in w.columns:
        return None
    w = w.pivot_table(index=["session", "ID", "cond"], columns="block",
                      values=col).reset_index()
    if not {"baseline", "stimulation 1"} <= set(w.columns):
        return None
    w = w.dropna(subset=["baseline", "stimulation 1"])
    w["delta"] = w["stimulation 1"] - w["baseline"]
    return w.groupby(["ID", "cond"], as_index=False).delta.mean()


def main():
    d = B.load()
    S = pd.read_csv(OUT / "specparam_features.csv")
    S["block"] = S.block.astype(str).str.replace(r" 2$", " 1", regex=True)
    meta = d.drop_duplicates("session")[["session", "ID", "cond"]]
    S = S.merge(meta, on="session", how="inner")

    # ---- 1. channel maps -------------------------------------------
    rows = []
    for band in ("beta", "theta"):
        for arm in ("active", "sham"):
            vals, ps = [], []
            for ch in CHANS:
                col = f"pow_{band}_rel_{ch}"
                p = paired(d, col, "W")
                if p is None:
                    vals.append(np.nan); ps.append(np.nan); continue
                v = p[p.cond == arm].delta.values
                if len(v) < 8:
                    vals.append(np.nan); ps.append(np.nan); continue
                obs, dz, pv = perm_sign(v)
                vals.append(obs); ps.append(pv)
            ok = np.isfinite(ps)
            q = np.full(len(ps), np.nan)
            if ok.sum():
                q[ok] = multipletests(np.asarray(ps)[ok],
                                      method="fdr_bh")[1]
            for ch, v_, p_, q_ in zip(CHANS, vals, ps, q):
                rows.append(dict(band=band, arm=arm, channel=ch,
                                 delta=v_, p_perm=p_, q=q_))
            print("  %-5s %-6s  mean Δ %+.5f   channels q<0.05: %d"
                  % (band, arm, np.nanmean(vals),
                     int(np.nansum(np.asarray(q) < 0.05))))
    C = pd.DataFrame(rows)
    C.to_csv(OUT / "s79_channel_maps.csv", index=False)

    # ---- 2. the biomarker panel ------------------------------------
    print()
    rows = []
    for lab, stage, col, good, dim in PANEL:
        src = S if col.startswith("ap_") else d
        p = paired(src, col, stage)
        if p is None:
            continue
        for arm in ("active", "sham"):
            v = p[p.cond == arm].delta.values * good
            if len(v) < 8:
                continue
            obs, dz, pv = perm_sign(v)
            lo, hi = boot_ci(v)
            rows.append(dict(marker=lab, dimension=dim, stage=stage,
                             arm=arm, change_h=obs, d=dz, lo=lo, hi=hi,
                             p_perm=pv, healthier=bool(dz > 0)))
    P = pd.DataFrame(rows)
    for arm, idx in P.groupby("arm").groups.items():
        P.loc[idx, "q"] = multipletests(P.loc[idx, "p_perm"],
                                        method="fdr_bh")[1]
    P.to_csv(OUT / "s79_marker_panel.csv", index=False)
    print(P.round(4).to_string(index=False))

    act = P[P.arm == "active"]
    print("\n  active arm: %d of %d markers moved the healthy way; "
          "%d reach q < 0.05"
          % (int(act.healthier.sum()), len(act),
             int((act.q < 0.05).sum())))
    sh = P[P.arm == "sham"]
    print("  sham arm:   %d of %d moved the healthy way; %d reach "
          "q < 0.05" % (int(sh.healthier.sum()), len(sh),
                        int((sh.q < 0.05).sum())))


# ------------------------------------------------ extra, per-finding

COH_PAIRS = [("F–F", "icoh_alpha_Frontal_Frontal", -1),
             ("F–T", "icoh_alpha_Frontal_Temporal", -1),
             ("PFC–F", "icoh_alpha_PFC_Frontal", -1),
             ("F–P", "icoh_alpha_Frontal_Parietal", +1)]


def extras():
    """Panel-specific tables: the 1/f lines, the coherence grid, and
    the raw REM theta changes."""
    d = B.load()
    S = pd.read_csv(OUT / "specparam_features.csv")
    S["block"] = S.block.astype(str).str.replace(r" 2$", " 1", regex=True)
    meta = d.drop_duplicates("session")[["session", "ID", "cond"]]
    S = S.merge(meta, on="session", how="inner")

    # 1. the fitted aperiodic component, per arm and block, in wake
    rows = []
    w = S[(S.stage == "W") & S.block.isin(["baseline", "stimulation 1"])]
    w = w.dropna(subset=["ap_offset_global", "ap_exponent_global"])
    g = (w.groupby(["ID", "cond", "block"], as_index=False)
         [["ap_offset_global", "ap_exponent_global"]].mean())
    for (arm, blk), sub in g.groupby(["cond", "block"]):
        rows.append(dict(arm=arm, block=blk,
                         offset=sub.ap_offset_global.mean(),
                         exponent=sub.ap_exponent_global.mean(),
                         offset_se=sub.ap_offset_global.sem(),
                         exponent_se=sub.ap_exponent_global.sem()))
    pd.DataFrame(rows).to_csv(OUT / "s79_aperiodic_lines.csv",
                              index=False)

    # 2. the alpha coherence grid, every pair in every sleep stage
    rows = []
    for stage in ("N1", "N2", "W"):
        for lab, col, good in COH_PAIRS:
            p = paired(d, col, stage)
            if p is None:
                continue
            for arm in ("active", "sham"):
                v = p[p.cond == arm].delta.values * good
                if len(v) < 8:
                    continue
                obs, dz, pv = perm_sign(v)
                lo, hi = boot_ci(v)
                rows.append(dict(pair=lab, stage=stage, arm=arm,
                                 d=dz, lo=lo, hi=hi, p_perm=pv))
    G = pd.DataFrame(rows)
    for (st, arm), idx in G.groupby(["stage", "arm"]).groups.items():
        G.loc[idx, "q"] = multipletests(G.loc[idx, "p_perm"],
                                        method="fdr_bh")[1]
    G.to_csv(OUT / "s79_coh_grid.csv", index=False)

    # 3. the raw within-session changes behind two single-marker panels
    for lab, col, stage in (("REM_theta", "pow_theta_rel_Frontal",
                             "REM"),
                            ("wake_exponent", "ap_exponent_global",
                             "W")):
        src = S if col.startswith("ap_") else d
        p = paired(src, col, stage)
        if p is not None:
            p.to_csv(OUT / ("s79_delta_%s.csv" % lab), index=False)
    print("wrote the per-finding tables")


if __name__ == "__main__":
    main()
    extras()
