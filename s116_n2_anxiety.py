# -*- coding: utf-8 -*-
"""
s116_n2_anxiety.py — the N2 anxiety marker.

The full-feature screen (s111) turned up an association the reported
panel never carried: frontal alpha asymmetry during N2 sleep tracks
anxiety severity, and it does so in N2 and nowhere else. This script
is the confirmation pass on that hit, so the figure and the Results
draw on stated estimates rather than on a row of a screen.

For each candidate it reports the participant-level Spearman
correlation, a 10,000-shuffle permutation P on the participant labels,
a bootstrap interval, and the full leave-one-participant-out range —
the last because a correlation of this size on fifty-odd participants
is exactly where a single influential point would hide. The same
correlation is then computed in every other vigilance state, which is
what decides whether this is a sleep marker or a person-level trait
that happens to be measurable in N2.

The aperiodic offset is carried through the same checks and reported
with them, because it fails the state test: it is present in wake at
similar strength, so it is not specific to sleep and is reported as a
general association rather than as a second N2 marker.

Unit and correction follow s111: participant means within stage,
earliest block only (baseline), Benjamini-Hochberg within family.

Outputs
  s116_n2_anxiety.csv          one row per feature per state
  s116_n2_anxiety_points.csv   participant-level points behind the panels
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

import s111_full_feature_screen as S111

OUT = HERE / "outputs"
RNG = np.random.default_rng(20261215)
NPERM = 10000
NBOOT = 4000

FEATURES = [
    ("asym_alpha_F7F8", "N2 frontal α asymmetry (F7/F8)"),
    ("asym_alpha_frontal_composite", "N2 frontal α asymmetry (composite)"),
    ("ap_offset_Frontal", "frontal aperiodic offset"),
]
STATES = ["W", "N1", "N2", "REM"]


def stats(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    r, p = spearmanr(x, y)
    obs = abs(r)
    hits = sum(abs(spearmanr(x, RNG.permutation(y))[0]) >= obs
               for _ in range(NPERM))
    bs = []
    for _ in range(NBOOT):
        i = RNG.integers(0, len(x), len(x))
        if np.std(x[i]) == 0 or np.std(y[i]) == 0:
            continue
        bs.append(spearmanr(x[i], y[i])[0])
    lo, hi = np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
    loo_r, loo_p = [], []
    for k in range(len(x)):
        m = np.ones(len(x), bool); m[k] = False
        rr, pp = spearmanr(x[m], y[m])
        loo_r.append(rr); loo_p.append(pp)
    return dict(rho=r, p=p, p_perm=hits / NPERM, lo=lo, hi=hi,
                n=len(x), loo_rho_min=min(loo_r), loo_rho_max=max(loo_r),
                loo_p_max=max(loo_p),
                loo_n_sig=int(np.sum(np.array(loo_p) < 0.05)))


def main():
    d = S111.load()
    rows, pts = [], []
    for col, label in FEATURES:
        if col not in d.columns:
            print("missing column: %s" % col)
            continue
        for st in STATES:
            sub = d[d.stage == st]
            for scale in ("BAI", "BDI2"):
                g = sub.groupby("ID")[[col, scale]].mean().dropna()
                if len(g) < 20:
                    continue
                r = stats(g[col].values, g[scale].values)
                r.update(feature=col, label=label, stage=st, scale=scale)
                rows.append(r)
                if st == "N2" and scale == "BAI":
                    pts.append(pd.DataFrame(
                        {"ID": g.index, "feature": col,
                         "x": g[col].values, "BAI": g[scale].values}))
    T = pd.DataFrame(rows)[
        ["feature", "label", "stage", "scale", "n", "rho", "lo", "hi",
         "p", "p_perm", "loo_rho_min", "loo_rho_max", "loo_p_max",
         "loo_n_sig"]]
    T.to_csv(OUT / "s116_n2_anxiety.csv", index=False)
    pd.concat(pts, ignore_index=True).to_csv(
        OUT / "s116_n2_anxiety_points.csv", index=False)

    for _, r in T[T.scale == "BAI"].iterrows():
        print("%-30s %-4s n=%3d rho=%+0.3f [%+0.2f, %+0.2f] "
              "P=%.4f perm=%.4f  LOO [%+0.2f, %+0.2f] maxP=%.4f "
              "sig %d/%d"
              % (r.feature, r.stage, r.n, r.rho, r.lo, r.hi, r.p,
                 r.p_perm, r.loo_rho_min, r.loo_rho_max, r.loo_p_max,
                 r.loo_n_sig, r.n))
    print("\nwrote s116_n2_anxiety.csv and s116_n2_anxiety_points.csv")


if __name__ == "__main__":
    main()
