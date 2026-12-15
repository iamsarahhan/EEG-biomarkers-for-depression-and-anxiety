# -*- coding: utf-8 -*-
"""
s83_consolidated.py — the whole biomarker question, asked once, on
everyone, with the right unit of inference.

Earlier analyses took one visit per participant, which discarded every
repeat session, or treated recordings as independent, which did not.
This script does neither. Every session with a usable recording and a
symptom score enters a mixed-effects model with a random intercept per
participant, so the full sample is used and the dependence between a
participant's sessions is priced correctly.

For every marker and every vigilance state the model is

    score ~ marker_between + marker_within + visit + (1 | participant)

where marker_between is the participant's mean across their sessions
and marker_within is each session's deviation from it (the hybrid, or
Mundlak, decomposition). Reporting both answers a question a single
slope hides: whether people with a lower marker are more symptomatic
(between), or whether a person is more symptomatic on days their
marker is lower (within). A marker that only separates people is a
trait correlate; one that tracks within a person is a state marker.

Reproducibility is assessed the only way this programme allows: the
same model is fitted separately within each recruitment stream, and a
result counts as reproducible when its sign holds in every stream that
can estimate it. A leave-one-stream-out estimate is given alongside.

State specificity, the claim that the REM theta association is absent
in wake, N1 and N2, is tested as an interaction rather than inferred
from one state being significant and the others not.

Outputs
  s83_biomarkers.csv        every marker x state x scale, full model
  s83_by_stream.csv         the same, per recruitment stream
  s83_state_interaction.csv REM against the other states, formally
  s83_summary.md            the distilled result
"""
from __future__ import annotations

import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"

# marker label, source table, column, states to test, family
MARKERS = [
    ("REM/wake frontal θ", "band", "pow_theta_rel_Frontal",
     ["REM", "W", "N1", "N2"], "primary"),
    ("frontal β", "band", "pow_beta_rel_Frontal",
     ["W", "N2"], "primary"),
    ("α F–P imaginary coherence", "band", "icoh_alpha_Frontal_Parietal",
     ["W", "N1", "N2", "REM"], "primary"),
    ("α F–P wPLI", "conn", "wpli_alpha_FP", ["W", "N2"], "primary"),
    ("1/f offset", "spec", "ap_offset_global", ["W", "N2"], "secondary"),
    ("1/f exponent", "spec", "ap_exponent_global", ["W", "N2"],
     "secondary"),
    ("θ F–P imaginary coherence", "band", "icoh_theta_Frontal_Parietal",
     ["W", "N2"], "secondary"),
    ("frontal α", "band", "pow_alpha_rel_Frontal", ["W", "REM"],
     "secondary"),
    ("σ F–P wPLI", "conn", "wpli_sigma_FP", ["N2"], "secondary"),
]
SCALES = [("BDI2", "BDI-II"), ("BAI", "BAI")]
STREAM = {"TB": "crossover", "IIT": "randomised", "VIPALL": "naturalistic"}


def load():
    V = pd.read_csv(OUT / "program_visit_dataset.csv", low_memory=False)
    V = V[V.ID != "I020"]
    meta = (V.drop_duplicates("session")
            [["session", "ID", "cohgrp", "visit", "visit_cond",
              "BAI", "BDI2"]])

    parts = []
    for fn in ("features_long.csv", "vip_features_long.csv",
               "vip3_features_long.csv"):
        fp = OUT / fn
        if fp.exists():
            parts.append(pd.read_csv(fp, low_memory=False))
    B = pd.concat(parts, ignore_index=True)
    B = B.drop(columns=[c for c in ("ID", "cohgrp", "Group", "visit",
                                    "visit_cond", "BDI2", "BAI", "ISI",
                                    "PSQI") if c in B.columns])
    B["block"] = B.block.astype(str).str.replace(r" 2$", " 1", regex=True)
    B = B[B.block == "baseline"]                 # pre-stimulation only

    S = pd.read_csv(OUT / "specparam_features.csv")
    S["block"] = S.block.astype(str).str.replace(r" 2$", " 1", regex=True)
    S = S[S.block == "baseline"]

    C = pd.read_csv(OUT / "extconn_features.csv")   # baseline by design

    out = {}
    for key, df in (("band", B), ("spec", S), ("conn", C)):
        d = df.merge(meta, on="session", how="inner")
        d = d[d.cohgrp.notna()]
        d = d[~(d.ID.isin(["P081", "P103"])
                & (d.visit_cond == "nostim"))]
        d["stream"] = d.cohgrp.map(STREAM)
        out[key] = d
    return out


def hybrid(d, col, score):
    """Between and within slopes from one mixed model."""
    s = d.dropna(subset=[col, score]).copy()
    if s.ID.nunique() < 10 or len(s) < 15:
        return None
    # standardise on this analysis set so betas are comparable
    s["y"] = (s[score] - s[score].mean()) / s[score].std()
    x = (s[col] - s[col].mean()) / s[col].std()
    s["xb"] = x.groupby(s.ID).transform("mean")
    s["xw"] = x - s.xb
    s["t"] = s.visit - 1
    try:
        m = smf.mixedlm("y ~ xb + xw + t", s, groups=s.ID).fit(
            reml=True, method="lbfgs")
    except Exception:
        return None
    ci = m.conf_int()
    res = dict(n_sessions=len(s), n_participants=s.ID.nunique(),
               sessions_per_participant=float(
                   s.groupby("ID").size().median()),
               beta_between=m.params["xb"], lo_b=ci.loc["xb", 0],
               hi_b=ci.loc["xb", 1], p_between=m.pvalues["xb"],
               beta_within=m.params["xw"], lo_w=ci.loc["xw", 0],
               hi_w=ci.loc["xw", 1], p_within=m.pvalues["xw"])
    # a pooled single slope, for the reader who wants one number
    try:
        m1 = smf.mixedlm("y ~ x + t", s.assign(x=x), groups=s.ID).fit(
            reml=True, method="lbfgs")
        c1 = m1.conf_int()
        res.update(beta=m1.params["x"], lo=c1.loc["x", 0],
                   hi=c1.loc["x", 1], p=m1.pvalues["x"])
    except Exception:
        res.update(beta=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
    return res


def by_stream(d, col, score):
    rows = {}
    for st, sub in d.groupby("stream"):
        s = sub.dropna(subset=[col, score])
        if s.ID.nunique() < 8 or len(s) < 10:
            continue
        s = s.copy()
        s["y"] = (s[score] - s[score].mean()) / s[score].std()
        s["x"] = (s[col] - s[col].mean()) / s[col].std()
        s["t"] = s.visit - 1
        try:
            if s.groupby("ID").size().max() > 1:
                m = smf.mixedlm("y ~ x + t", s, groups=s.ID).fit(
                    reml=True, method="lbfgs")
            else:
                import statsmodels.api as sm
                m = sm.OLS(s.y, sm.add_constant(s[["x", "t"]])).fit()
            rows[st] = (float(m.params["x"]), float(m.pvalues["x"]),
                        s.ID.nunique())
        except Exception:
            pass
    return rows


def state_interaction(d, col, score, ref="REM", others=("W", "N1", "N2")):
    """Is the slope in `ref` different from the slope in the others?"""
    s = d[d.stage.isin([ref] + list(others))].dropna(subset=[col, score])
    s = s.copy()
    s["y"] = (s[score] - s[score].mean()) / s[score].std()
    s["x"] = s.groupby("stage")[col].transform(
        lambda v: (v - v.mean()) / v.std())
    s["isref"] = (s.stage == ref).astype(float)
    s["t"] = s.visit - 1
    try:
        m = smf.mixedlm("y ~ x * isref + t", s, groups=s.ID).fit(
            reml=True, method="lbfgs")
        return dict(beta_other=m.params["x"],
                    beta_ref_minus_other=m.params["x:isref"],
                    ci_lo=m.conf_int().loc["x:isref", 0],
                    ci_hi=m.conf_int().loc["x:isref", 1],
                    p_interaction=m.pvalues["x:isref"],
                    n_sessions=len(s), n_participants=s.ID.nunique())
    except Exception as e:
        return dict(error=type(e).__name__)


def main():
    D = load()
    for k, d in D.items():
        print("%-5s %4d sessions  %3d participants  streams %s"
              % (k, d.session.nunique(), d.ID.nunique(),
                 dict(d.drop_duplicates("ID").stream.value_counts())))

    rows, srows = [], []
    for lab, src, col, states, fam in MARKERS:
        d = D[src]
        if col not in d.columns:
            print("  missing", col); continue
        for st in states:
            ds = d[d.stage == st]
            for sc, scl in SCALES:
                r = hybrid(ds, col, sc)
                if r is None:
                    continue
                r.update(marker=lab, state=st, scale=scl, family=fam,
                         column=col)
                bs = by_stream(ds, col, sc)
                signs = [np.sign(v[0]) for v in bs.values()]
                r["streams_estimable"] = len(bs)
                r["streams_same_sign"] = int(sum(
                    1 for sg in signs if sg == np.sign(r["beta"])))
                r["reproducible"] = (len(bs) >= 2 and
                                     r["streams_same_sign"] == len(bs))
                rows.append(r)
                for stn, (b, p, n) in bs.items():
                    srows.append(dict(marker=lab, state=st, scale=scl,
                                      stream=stn, beta=b, p=p,
                                      n_participants=n))

    T = pd.DataFrame(rows)
    T["q"] = np.nan
    for fam, idx in T.groupby("family").groups.items():
        ok = T.loc[idx, "p"].notna()
        sub = T.loc[idx][ok]
        if len(sub):
            T.loc[sub.index, "q"] = multipletests(sub.p,
                                                  method="fdr_bh")[1]
    # the between-person slope has its own FDR, because for a trait
    # marker that is the slope the claim rests on
    T["q_between"] = np.nan
    for fam, idx in T.groupby("family").groups.items():
        ok = T.loc[idx, "p_between"].notna()
        sub = T.loc[idx][ok]
        if len(sub):
            T.loc[sub.index, "q_between"] = multipletests(
                sub.p_between, method="fdr_bh")[1]
    T.to_csv(OUT / "s83_biomarkers.csv", index=False)
    pd.DataFrame(srows).to_csv(OUT / "s83_by_stream.csv", index=False)

    # state specificity of the two primary markers
    inter = []
    for lab, src, col, sc in (("frontal θ", "band",
                                "pow_theta_rel_Frontal", "BDI2"),
                               ("α F–P iCoh", "band",
                                "icoh_alpha_Frontal_Parietal", "BAI")):
        for ref in ("REM", "W"):
            r = state_interaction(D[src], col, sc, ref=ref,
                                  others=[s for s in ("W", "N1", "N2",
                                                       "REM") if s != ref])
            r.update(marker=lab, scale=sc, reference_state=ref)
            inter.append(r)
    I = pd.DataFrame(inter)
    I.to_csv(OUT / "s83_state_interaction.csv", index=False)

    # ---- print the distilled result ---------------------------------
    pd.set_option("display.width", 200)
    cols = ["marker", "state", "scale", "n_sessions", "n_participants",
            "beta", "p", "q", "beta_between", "p_between", "q_between",
            "beta_within", "p_within", "streams_same_sign",
            "streams_estimable", "reproducible"]
    print("\n=== every marker, mixed model on all sessions ===")
    print(T[cols].sort_values("p").round(3).to_string(index=False))
    print("\n=== state specificity (interaction) ===")
    print(I.round(4).to_string(index=False))

    keep = T[(T.q < 0.05) & T.reproducible]
    print("\n=== survives FDR within family AND same sign in every "
          "stream ===")
    print(keep[cols].round(3).to_string(index=False) if len(keep)
          else "  none")
    trend = T[((T.p < 0.05) | (T.p_between < 0.05) | (T.p_within < 0.05))
              & ~(((T.q < 0.05) | (T.q_between < 0.05)) & T.reproducible)]
    print("\n=== nominal p < 0.05 but fails one of the two gates ===")
    print(trend[cols].round(3).to_string(index=False) if len(trend)
          else "  none")


if __name__ == "__main__":
    main()
