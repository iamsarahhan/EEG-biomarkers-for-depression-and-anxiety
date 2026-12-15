# -*- coding: utf-8 -*-
"""
s25_program.py — executes SAP.md end to end.

Builds the visit-level dataset (baseline block of each visit, per stage), then
runs analyses A1-A5 with the frozen marker hierarchy and multiplicity families,
and writes the evidence-classification table.

Run `s26_vip3_features.py` first if VIP3 fins exist; this script picks up
`vip3_features_long.csv` automatically and tags those rows cohort VIP3.
Per-cohort analyses use TB, IIT, and VIPALL (VIP plus VIP3, same naturalistic
protocol family); POOLED adds cohort fixed effects.
"""
from __future__ import annotations

import sys, io, warnings
from pathlib import Path

import config as CONFIG

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from scipy.stats import wilcoxon, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hypotheses import PREDICTIONS, exploratory_panel

warnings.filterwarnings("ignore")
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace")
except AttributeError:
    pass

OUT = HERE / "outputs"
ROOT = HERE.parent

STAGES = ["W", "N1", "N2", "REM"]
SCALES = ["BAI", "BDI2"]
PANEL7 = {
    "frontal_alpha_asym": "asym_alpha_F3F4",
    "frontal_beta": "pow_beta_rel_Frontal",
    "frontal_theta": "pow_theta_rel_Frontal",
    "fp_alpha_icoh": "icoh_alpha_Frontal_Parietal",
    "ft_alpha_icoh": "icoh_alpha_Frontal_Temporal",
    "fp_beta_icoh": "icoh_beta_Frontal_Parietal",
    "posterior_alpha": "pow_alpha_rel_Parietal",
}
PRIMARY = [("pow_theta_rel_Frontal", "REM", "BDI2", "P1 REM frontal theta x depression"),
           ("pow_beta_rel_Frontal", "W", "BAI", "P2 wake frontal beta x anxiety")]
MIN_SUBJ = 10
PERM_PRIMARY, PERM_EXPL = 2000, 1000
_RNG = np.random.default_rng(20261117)


def _z(s):
    return (s - s.mean()) / (s.std(ddof=1) + 1e-20)


def cl(d, formula, term, group="ID"):
    try:
        m = smf.ols(formula, d).fit(cov_type="cluster",
                                    cov_kwds={"groups": d[group]})
    except Exception:
        return None
    if term not in m.params.index:
        return None
    return {"beta": float(m.params[term]), "se": float(m.bse[term]),
            "lo": float(m.conf_int().loc[term, 0]),
            "hi": float(m.conf_int().loc[term, 1]),
            "p_cl": float(m.pvalues[term]), "n_obs": int(m.nobs)}


def perm_p(d, formula, term, col, obs_p, n):
    hits = 0
    for _ in range(n):
        dd = d.copy()
        dd[col] = _RNG.permutation(dd[col].values)
        r = cl(dd, formula, term)
        if r is not None and r["p_cl"] <= obs_p:
            hits += 1
    return hits / n


def perm_group_subject(d, formula, term, gcol, obs_p, n):
    """Permute a subject-level label across subjects (keeps clustering)."""
    subj = d.drop_duplicates("ID")[["ID", gcol]]
    hits = 0
    for _ in range(n):
        lab = dict(zip(subj.ID, _RNG.permutation(subj[gcol].values)))
        dd = d.copy()
        dd[gcol] = dd.ID.map(lab)
        r = cl(dd, formula, term)
        if r is not None and r["p_cl"] <= obs_p:
            hits += 1
    return hits / n


def fdr(df, fam_cols, pcol="p_perm", out="q"):
    df = df.copy()
    df[out] = np.nan
    if pcol not in df or not len(df):
        return df
    for _, idx in df.groupby(fam_cols).groups.items():
        v = df.loc[idx, pcol].dropna()
        if len(v):
            df.loc[v.index, out] = multipletests(v, method="fdr_bh")[1]
    return df


# ---------------------------------------------------------------- dataset --
def build_visits():
    sm = pd.read_csv(ROOT / "session_mapping_with_scales.csv",
                     parse_dates=["rec_time"])
    f1 = pd.read_csv(OUT / "features_with_design.csv")
    f1 = f1.merge(sm[["session", "rec_time", "Order"]].drop_duplicates("session"),
                  on="session", how="left", suffixes=("", "_sm"))
    f1["ts"] = f1.rec_time
    f1["Group"] = np.where(f1.Exp == "IIT",
                           np.where(f1.session.str.startswith("S") &
                                    f1.ID.isin(_iit_sham_ids(sm)), "SHAM",
                                    "Treatment"), None)
    frames = [f1]
    f2p = OUT / "vip_features_long.csv"
    if f2p.exists():
        f2 = pd.read_csv(f2p)
        f2["Exp"] = "VIP"; f2["Group"] = "Treatment"
        f2["ts"] = pd.to_datetime(f2.ts)
        f2["log_min"] = np.log(f2.minutes)
        frames.append(f2)
    f3p = OUT / "vip3_features_long.csv"
    if f3p.exists():
        f3 = pd.read_csv(f3p)
        f3["Exp"] = "VIP3"; f3["Group"] = "Treatment"
        f3["ts"] = pd.to_datetime(f3.ts)
        f3["log_min"] = np.log(f3.minutes)
        frames.append(f3)
        print(f"VIP3 features included: {f3.session.nunique()} sessions")
    d = pd.concat(frames, ignore_index=True)
    # IIT group from metadata (authoritative)
    iit_meta = pd.read_excel(
        str(CONFIG.DATA_ROOT)
        "IIT_Recording_metadata.xlsx")[["ID", "Group"]].drop_duplicates("ID")
    gmap = dict(zip(iit_meta.ID, iit_meta.Group))
    d.loc[d.Exp == "IIT", "Group"] = d.loc[d.Exp == "IIT", "ID"].map(gmap)
    # range-clean scores
    for c, (lo, hi) in {"BAI": (0, 63), "BDI2": (0, 63)}.items():
        d[c] = pd.to_numeric(d[c], errors="coerce")
        d.loc[d[c].notna() & ((d[c] < lo) | (d[c] > hi)), c] = np.nan
    v = d[d.block == "baseline"].copy()
    v = v.sort_values(["Exp", "ID", "ts"])
    sess = v.drop_duplicates(["Exp", "ID", "session"])[
        ["Exp", "ID", "session", "ts"]]
    sess["visit"] = sess.groupby(["Exp", "ID"]).cumcount() + 1
    v = v.merge(sess[["session", "visit"]], on="session", how="left")
    v["cohgrp"] = v.Exp.replace({"VIP": "VIPALL", "VIP3": "VIPALL"})
    # TB visit condition (stim vs no-stim visit)
    v["visit_cond"] = np.where(v.Exp == "TB",
                               np.where(v.arm == "Treatment", "stim", "nostim"),
                               None)
    return v


def _iit_sham_ids(sm):
    return set()  # placeholder; real groups come from metadata merge above


MARK_ALL = None  # filled in main


def feats_present(v):
    hyp = sorted(set(list(PREDICTIONS["dep"]) + list(PREDICTIONS["anx"])))
    exp = exploratory_panel(v.columns)
    return sorted(set(hyp) | set(exp) | set(PANEL7.values()))


# ---------------------------------------------------------------- A1 -------
def a1(v):
    rows = []
    jobs = []
    for feat, stage, scale, label in PRIMARY:
        jobs.append(("A1-primary", label, feat, stage, scale, PERM_PRIMARY))
    for name, feat in PANEL7.items():
        for stage in STAGES:
            for scale in SCALES:
                jobs.append(("A1-secondary", name, feat, stage, scale,
                             PERM_PRIMARY))
    for feat in MARK_ALL:
        for stage in STAGES:
            for scale in SCALES:
                jobs.append(("A1-exploratory", feat, feat, stage, scale, None))
    done = set()
    for fam, name, feat, stage, scale, pn in jobs:
        key = (fam, feat, stage, scale)
        if key in done or feat not in v.columns:
            continue
        done.add(key)
        for coh in ["TB", "IIT", "VIPALL", "POOLED"]:
            s = v if coh == "POOLED" else v[v.cohgrp == coh]
            s = s[s.stage == stage].dropna(subset=[feat, scale])
            if s.ID.nunique() < MIN_SUBJ:
                continue
            dd = s.assign(y=_z(s[feat]), x=_z(s[scale]))
            form = ("y ~ x + log_min + C(Exp)" if coh == "POOLED"
                    else "y ~ x + log_min")
            r = cl(dd, form, "x")
            if r is None:
                continue
            pp = np.nan
            if pn:
                pp = perm_p(dd, form, "x", "x", r["p_cl"], pn)
            elif r["p_cl"] < 0.05:
                pp = perm_p(dd, form, "x", "x", r["p_cl"], PERM_EXPL)
            rows.append({"family": fam, "name": name, "feature": feat,
                         "stage": stage, "scale": scale, "cohort": coh,
                         "n_subj": int(s.ID.nunique()), **r,
                         "p_perm": pp if np.isfinite(pp) else r["p_cl"]})
    t = pd.DataFrame(rows)
    return fdr(t, ["family", "cohort"])


# ---------------------------------------------------------------- A2 -------
def a2(v):
    rows = []
    featset = ([
        (f, st) for f, st, _, _ in PRIMARY]
        + [(f, st) for f in PANEL7.values() for st in STAGES])
    featset = list(dict.fromkeys(featset))
    expl = [(f, st) for f in MARK_ALL for st in STAGES]

    # within-active: first visit = own baseline (investigator instruction)
    def within(fam, pairs):
        for feat, stage in pairs:
            if feat not in v.columns:
                continue
            for coh in ["TB", "IIT", "VIPALL"]:
                s = v[(v.cohgrp == coh) & (v.stage == stage)
                      & (v.Group.fillna("Treatment") == "Treatment")
                      ].dropna(subset=[feat])
                g = s.sort_values("visit").groupby("ID")[feat]
                first, last = g.first(), g.last()
                nv = s.groupby("ID").visit.nunique()
                d = pd.DataFrame({"f": first, "l": last, "nv": nv}).dropna()
                d = d[d.nv >= 2]
                if len(d) < 8:
                    continue
                ch = d.l - d.f
                try:
                    p = wilcoxon(d.f, d.l)[1]
                except Exception:
                    continue
                rows.append({"family": fam, "analysis": "within_active",
                             "feature": feat, "stage": stage, "cohort": coh,
                             "n_subj": len(d),
                             "beta": float(ch.mean() / (d.f.std(ddof=1) + 1e-20)),
                             "p_perm": float(p)})
    within("A2-within", featset)
    within("A2-within-exploratory", expl)

    # controlled (IIT): visit x group
    for feat, stage in featset:
        if feat not in v.columns:
            continue
        s = v[(v.Exp == "IIT") & (v.stage == stage)].dropna(subset=[feat])
        ng = s.drop_duplicates("ID").Group.value_counts()
        if s.ID.nunique() < MIN_SUBJ or ng.get("SHAM", 0) < 3:
            continue
        dd = s.assign(y=_z(s[feat]),
                      trt=(s.Group == "Treatment").astype(int),
                      vi=s.visit.astype(float))
        r = cl(dd, "y ~ vi * trt + log_min", "vi:trt")
        if r is None:
            continue
        pp = perm_group_subject(dd, "y ~ vi * trt + log_min", "vi:trt",
                                "trt", r["p_cl"], PERM_PRIMARY)
        rows.append({"family": "A2-controlled", "analysis": "visit_x_group",
                     "feature": feat, "stage": stage, "cohort": "IIT",
                     "n_subj": int(s.ID.nunique()),
                     "n_sham": int(ng.get("SHAM", 0)), **r, "p_perm": pp})

    # TB crossover: stim vs no-stim visit, paired within subject
    for feat, stage in featset:
        if feat not in v.columns:
            continue
        s = v[(v.Exp == "TB") & (v.stage == stage)].dropna(subset=[feat])
        pv = s.pivot_table(index="ID", columns="visit_cond", values=feat,
                           aggfunc="mean")
        if not {"stim", "nostim"} <= set(pv.columns):
            continue
        pv = pv.dropna()
        if len(pv) < 8:
            continue
        try:
            p = wilcoxon(pv.stim, pv.nostim)[1]
        except Exception:
            continue
        rows.append({"family": "A2-TBcrossover", "analysis": "stim_vs_nostim",
                     "feature": feat, "stage": stage, "cohort": "TB",
                     "n_subj": len(pv),
                     "beta": float((pv.stim - pv.nostim).mean()
                                   / (pv.nostim.std(ddof=1) + 1e-20)),
                     "p_perm": float(p)})
    t = pd.DataFrame(rows)
    return fdr(t, ["family"])


# ---------------------------------------------------------------- A3-A5 ----
def subject_pairs(v, feat, stage, scale, coh):
    s = v[(v.cohgrp == coh) & (v.stage == stage)].dropna(
        subset=[feat, scale]).sort_values("visit")
    g = s.groupby("ID")
    d = pd.DataFrame({
        "mb": g[feat].first(), "mp": g[feat].last(),
        "sb": g[scale].first(), "sp": g[scale].last(),
        "nv": g.visit.nunique(),
        "Group": g.Group.first()}).dropna(subset=["mb", "mp", "sb", "sp"])
    return d[d.nv >= 2]


def a345(v):
    rows = []
    featset = [(f, st, sc) for f, st, sc, _ in PRIMARY] + \
              [(f, st, sc) for f in PANEL7.values()
               for st in ["W"] for sc in SCALES]
    featset = list(dict.fromkeys(featset))
    for feat, stage, scale in featset:
        if feat not in v.columns:
            continue
        for coh in ["TB", "IIT", "VIPALL"]:
            d = subject_pairs(v, feat, stage, scale, coh)
            if len(d) < 8:
                continue
            d = d.assign(dm=_z(d.mp - d.mb), ds=d.sp - d.sb,
                         zsb=_z(d.sb), zmp=_z(d.mp), zmb=_z(d.mb),
                         zsp=_z(d.sp), ID=d.index)
            rho, p = spearmanr(d.dm, d.ds)
            rows.append({"family": "A3-change", "feature": feat,
                         "stage": stage, "scale": scale, "cohort": coh,
                         "n_subj": len(d), "beta": float(rho),
                         "p_perm": float(p)})
            m = smf.ols("zsp ~ zsb + zmp + zmb", d).fit(cov_type="HC3")
            if "zmp" in m.params:
                obs = float(m.pvalues["zmp"])
                hits = 0
                for _ in range(PERM_PRIMARY):
                    dd = d.copy()
                    dd["zmp"] = _RNG.permutation(dd.zmp.values)
                    mm = smf.ols("zsp ~ zsb + zmp + zmb", dd).fit(
                        cov_type="HC3")
                    if float(mm.pvalues.get("zmp", 1)) <= obs:
                        hits += 1
                rows.append({"family": "A3-ancova", "feature": feat,
                             "stage": stage, "scale": scale, "cohort": coh,
                             "n_subj": len(d),
                             "beta": float(m.params["zmp"]),
                             "lo": float(m.conf_int().loc["zmp", 0]),
                             "hi": float(m.conf_int().loc["zmp", 1]),
                             "p_perm": hits / PERM_PRIMARY})
            if coh == "IIT":
                ng = d.Group.value_counts()
                if ng.get("SHAM", 0) >= 3:
                    d2 = d.assign(trt=(d.Group == "Treatment").astype(int))
                    m4 = smf.ols("ds ~ dm * trt", d2).fit(cov_type="HC3")
                    if "dm:trt" in m4.params:
                        rows.append({"family": "A4-interaction",
                                     "feature": feat, "stage": stage,
                                     "scale": scale, "cohort": "IIT",
                                     "n_subj": len(d2),
                                     "n_sham": int(ng.get("SHAM", 0)),
                                     "beta": float(m4.params["dm:trt"]),
                                     "p_perm": float(m4.pvalues["dm:trt"])})
                    m5 = smf.ols("zsp ~ zsb + zmb * trt", d2).fit(
                        cov_type="HC3")
                    if "zmb:trt" in m5.params:
                        rows.append({"family": "A5-prediction",
                                     "feature": feat, "stage": stage,
                                     "scale": scale, "cohort": "IIT",
                                     "n_subj": len(d2),
                                     "n_sham": int(ng.get("SHAM", 0)),
                                     "beta": float(m5.params["zmb:trt"]),
                                     "p_perm": float(m5.pvalues["zmb:trt"])})
                else:
                    rows.append({"family": "A4-interaction", "feature": feat,
                                 "stage": stage, "scale": scale,
                                 "cohort": "IIT", "n_subj": len(d),
                                 "n_sham": int(ng.get("SHAM", 0)),
                                 "beta": np.nan, "p_perm": np.nan})
    t = pd.DataFrame(rows)
    return fdr(t, ["family"])


# ---------------------------------------------------------------- main -----
def main():
    global MARK_ALL
    v = build_visits()
    MARK_ALL = feats_present(v)
    v.to_csv(OUT / "program_visit_dataset.csv", index=False)
    print(f"visit dataset: {len(v)} stage-cells, "
          f"{v.groupby('cohgrp').ID.nunique().to_dict()} subjects, "
          f"{len(MARK_ALL)} markers")

    r1 = a1(v); r1.to_csv(OUT / "program_A1.csv", index=False)
    print("\nA1 families:")
    print(r1.groupby(["family", "cohort"])
            .agg(n=("p_perm", "size"),
                 q05=("q", lambda s: int((s < .05).sum()))).to_string())

    r2 = a2(v); r2.to_csv(OUT / "program_A2.csv", index=False)
    print("\nA2 families:")
    print(r2.groupby("family")
            .agg(n=("p_perm", "size"),
                 q05=("q", lambda s: int((s < .05).sum()))).to_string())

    r345 = a345(v); r345.to_csv(OUT / "program_A345.csv", index=False)
    print("\nA3-A5 families:")
    print(r345.groupby("family")
              .agg(n=("p_perm", "size"),
                   q05=("q", lambda s: int((s < .05).sum()))).to_string())

    # headline: the two primary hypotheses
    print("\n=== PRIMARY HYPOTHESES ===")
    pri = r1[r1.family == "A1-primary"]
    print(pri[["name", "cohort", "n_subj", "beta", "lo", "hi",
               "p_perm", "q"]].round(3).to_string(index=False))

    surv = []
    for t in (r1, r2, r345):
        s = t[(t.q < .05) & ~t.family.str.contains("exploratory")]
        if len(s):
            surv.append(s)
    print("\n=== non-exploratory findings surviving family FDR ===")
    if surv:
        s = pd.concat(surv)
        print(s[[c for c in ["family", "name", "feature", "stage", "scale",
                             "cohort", "n_subj", "beta", "p_perm", "q"]
                 if c in s.columns]].round(3).to_string(index=False))
    else:
        print("  none")


if __name__ == "__main__":
    main()
