# -*- coding: utf-8 -*-
"""
s117_arm_contrast_screen.py — what, if anything, separates the active
arm from the sham arm.

The manuscript reports a handful of within-arm changes during
stimulation and one between-arm test, which was null. The question
this answers is the wider one: across every feature the extraction
produced, in every vigilance state, is there any quantity whose
stimulation-induced change differs between participants who received
current and participants who did not?

Three contrasts are screened, because "distinguishes the arms" can
mean three different things and they are not interchangeable:

  change    the within-session change from the pre-stimulation block
            to the stimulation block, compared between arms. This is
            the acute-response question and the one the paper's own
            engagement section asks.
  recovery  the change from pre-stimulation to the recovery block,
            which asks whether anything the current did outlasts it.
  level     the pre-stimulation value itself, compared between arms.
            Nothing should separate the arms here: randomisation and
            the pooled no-current definition are supposed to make the
            baseline exchangeable. Hits in this contrast are a check
            on the grouping, not a finding, and they are screened so
            that a difference in the change contrast can be read
            against whatever was already different before the current
            was switched on.

Unit of inference is the participant: each participant contributes one
mean value per contrast per stage, so a person with many sessions
cannot outvote a person with one. A within-participant version of the
change contrast was considered and is not possible: requiring the same
person to supply a paired baseline-to-stimulation block both with and
without current leaves 6 participants in wake, 7 in N1, 11 in N2 and 1
in REM. The comparison has to be between people.

Screening uses the Mann-Whitney U, which needs no distributional
assumption and costs nothing, with Hedges-corrected Cohen's d as the
effect size. Benjamini-Hochberg runs within feature family, stage and
contrast. Everything reaching q < 0.10 is then re-tested with a
10,000-label permutation of the arm assignment and given a bootstrap
interval, so the screen is cheap and only the candidates pay for the
expensive inference. The summary prints hits against the number
expected by chance, which is the number that decides whether any of
this means anything.

Output  s117_arm_contrast.csv
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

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
NBOOT = 2000
MIN_PER_ARM = 8
STAGES = ["W", "N1", "N2", "REM"]
CONTRASTS = [("change", "baseline", "stimulation 1"),
             ("recovery", "baseline", "recovery 1"),
             ("level", None, "baseline")]


def cond(r):
    """The arm of a session, on the definition used throughout."""
    if r.cohgrp == "IIT":
        if r.Group == "SHAM" or (r.Group == "Treatment" and r.visit == 1):
            return "sham"
        return "active"
    if r.cohgrp == "TB":
        return "active" if r.visit_cond == "stim" else "sham"
    return "active"


def hedges_d(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * np.var(a, ddof=1)
                  + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    if sp == 0:
        return np.nan
    d = (np.mean(a) - np.mean(b)) / sp
    return d * (1 - 3 / (4 * (na + nb) - 9))


def contrast(a, b):
    """Screening pass: rank test plus effect size, no resampling."""
    d = hedges_d(a, b)
    if not np.isfinite(d):
        return None
    try:
        p = mannwhitneyu(a, b, alternative="two-sided").pvalue
    except ValueError:
        return None
    return dict(d=d, p=p, n_active=len(a), n_sham=len(b))


def confirm(a, b):
    """Confirmation pass, run only on what the screen flags."""
    d = hedges_d(a, b)
    pooled = np.concatenate([a, b])
    na = len(a)
    hits = 0
    for _ in range(NPERM):
        q = RNG.permutation(pooled)
        dd = hedges_d(q[:na], q[na:])
        if np.isfinite(dd) and abs(dd) >= abs(d):
            hits += 1
    bs = []
    for _ in range(NBOOT):
        dd = hedges_d(a[RNG.integers(0, na, na)],
                      b[RNG.integers(0, len(b), len(b))])
        if np.isfinite(dd):
            bs.append(dd)
    lo, hi = np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
    return (hits + 1) / (NPERM + 1), lo, hi


def load():
    parts = []
    for fn in ("features_long.csv", "vip_features_long.csv",
               "vip3_features_long.csv"):
        fp = OUT / fn
        if fp.exists():
            parts.append(pd.read_csv(fp, low_memory=False))
    F = pd.concat(parts, ignore_index=True)
    F = F.drop(columns=[c for c in ("ID", "cohgrp", "Group", "visit",
                                    "visit_cond", "BDI2", "BAI")
                        if c in F.columns])
    F["block"] = F.block.astype(str).str.replace(r" 2$", " 1", regex=True)
    V = pd.read_csv(OUT / "program_visit_dataset.csv", low_memory=False)
    meta = (V.drop_duplicates("session")
            [["session", "ID", "cohgrp", "Group", "visit",
              "visit_cond"]])
    d = F.merge(meta, on="session", how="inner")
    d = d[d.cohgrp.notna() & (d.ID != "I020")]
    d = d[~(d.ID.isin(["P081", "P103"]) & (d.visit_cond == "nostim"))]
    d["arm"] = d.apply(cond, axis=1)
    return d


def main():
    d = load()
    drop = {"session", "block", "stage", "ID", "cohgrp", "Group",
            "visit", "visit_cond", "arm", "n_epochs", "BDI2", "BAI",
            "ISI", "PSQI"}
    feats = [c for c in d.columns
             if c not in drop and S111.family_of(c) is not None
             and pd.api.types.is_numeric_dtype(d[c])]
    print("features to screen : %d" % len(feats))
    print("sessions           : %d (%d active, %d sham)"
          % (d.session.nunique(),
             d[d.arm == "active"].session.nunique(),
             d[d.arm == "sham"].session.nunique()))

    rows = []
    for name, b0, b1 in CONTRASTS:
        for stage in STAGES:
            sub = d[d.stage == stage]
            if b0 is None:
                W = sub[sub.block == b1].groupby(
                    ["ID", "arm"], as_index=False)[feats].mean()
            else:
                a0 = sub[sub.block == b0].set_index(["session"])
                a1 = sub[sub.block == b1].set_index(["session"])
                common = a0.index.intersection(a1.index)
                if len(common) < 2 * MIN_PER_ARM:
                    continue
                delta = (a1.loc[common, feats] - a0.loc[common, feats])
                delta = delta.join(a0.loc[common, ["ID", "arm"]])
                W = delta.groupby(["ID", "arm"],
                                  as_index=False)[feats].mean()
            act = W[W.arm == "active"]
            sh = W[W.arm == "sham"]
            if len(act) < MIN_PER_ARM or len(sh) < MIN_PER_ARM:
                continue
            for c in feats:
                a = act[c].dropna().values
                b = sh[c].dropna().values
                if len(a) < MIN_PER_ARM or len(b) < MIN_PER_ARM:
                    continue
                r = contrast(a, b)
                if r is None:
                    continue
                r.update(feature=c, family=S111.family_of(c),
                         stage=stage, contrast=name, _a=a, _b=b)
                rows.append(r)
            print("  %-9s %-4s done (%d participants: %d active, "
                  "%d sham)" % (name, stage, len(W), len(act), len(sh)))

    T = pd.DataFrame(rows)
    T["q"] = np.nan
    for _, idx in T.groupby(["family", "stage", "contrast"]).groups.items():
        if len(idx) > 1:
            T.loc[idx, "q"] = multipletests(
                T.loc[idx, "p"], method="fdr_bh")[1]
        else:
            T.loc[idx, "q"] = T.loc[idx, "p"]

    print("\nhits against chance, by contrast and stage")
    for (ct, st), g in T.groupby(["contrast", "stage"]):
        print("  %-9s %-4s %4d tests, %3d at P<0.05 (%.0f expected), "
              "%d survive FDR"
              % (ct, st, len(g), int((g.p < 0.05).sum()),
                 0.05 * len(g), int((g.q < 0.05).sum())))

    # the expensive inference is spent only on what the screen flags
    T["p_perm"] = np.nan
    T["lo"] = np.nan
    T["hi"] = np.nan
    cand = list(T.index[T.q < 0.10])
    print("\nconfirming %d candidates with %d-label permutations"
          % (len(cand), NPERM))
    for i in cand:
        pp, lo, hi = confirm(T.at[i, "_a"], T.at[i, "_b"])
        T.at[i, "p_perm"] = pp
        T.at[i, "lo"] = lo
        T.at[i, "hi"] = hi
    T = T.drop(columns=["_a", "_b"])
    T = T[["contrast", "stage", "family", "feature", "n_active",
           "n_sham", "d", "lo", "hi", "p", "p_perm", "q"]]
    T.to_csv(OUT / "s117_arm_contrast.csv", index=False)
    surv = T[T.q < 0.05].sort_values("p")
    print("\nsurviving FDR within family, stage and contrast: %d"
          % len(surv))
    for _, r in surv.head(40).iterrows():
        print("  %-9s %-4s %-26s d=%+.2f [%+.2f, %+.2f] P=%.4f q=%.3f "
              "(%d vs %d)"
              % (r.contrast, r.stage, r.feature, r.d, r.lo, r.hi,
                 r.p_perm, r.q, r.n_active, r.n_sham))
    print("\nwrote s117_arm_contrast.csv")


if __name__ == "__main__":
    main()
