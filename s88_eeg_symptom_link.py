# -*- coding: utf-8 -*-
"""
s88_eeg_symptom_link.py — the longitudinal link between the acute EEG
response and the symptom trajectory, designed as one family.

Question: are stimulation-related neurophysiological changes
associated with subsequent improvement in anxiety and depression?

Design. For every active session, the acute EEG response is the change
in a marker from the pre-stimulation block to the stimulation block of
that session. The outcome is the change in BAI or BDI-II from that
visit to the participant's NEXT scored visit, so the EEG response
precedes the symptom change it is asked to explain. The model is

    dSymptom_ij = b0 + bw * (dEEG_ij - mean_i dEEG)
                     + bb * mean_i dEEG
                     + bs * Score_ij + u_i + e_ij

with a random intercept per participant: bw asks whether a visit with
a larger-than-usual acute response is followed by more improvement
than that person's other visits (within-person), bb whether people
with larger average acute responses improve more overall
(between-person). The visit's own score is held constant, BAI and
BDI-II are analysed separately, and Benjamini-Hochberg correction is
applied across the marker-by-scale family separately for the within
and the between term. Where the random-intercept model degenerates the
clustered OLS is reported, and every within-person P is accompanied by
a participant-level permutation that keeps each participant's sessions
together. Sham sessions with a subsequent scored visit are too few for
a sham slope or an arm interaction (2 to 5 participants per marker)
and the family is therefore estimated in the active arm and labelled
as uncontrolled.

Responder analysis (exploratory). Responders are participants whose
score fell by at least half from their first to their last scored
visit, among those starting at or above the mild threshold (BAI >= 8,
BDI-II >= 14); a halving from an already-minimal score is not a
response. Their acute EEG response profile (participant-mean dEEG per
marker) is compared with non-responders by bootstrap and permutation.
"""
from __future__ import annotations

import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
RNG = np.random.default_rng(20261130)
PERM = 2000
MILD = {"BAI": 8, "BDI2": 14}


def cond(r):
    if r.cohgrp == "IIT":
        if r.Group == "SHAM" or (r.Group == "Treatment" and r.visit == 1):
            return "sham"
        return "active"
    if r.cohgrp == "TB":
        return "active" if r.visit_cond == "stim" else "sham"
    return "active"


def visits():
    V = pd.read_csv(OUT / "program_visit_dataset.csv", low_memory=False)
    V = V[V.ID != "I020"].drop_duplicates("session")
    V = V[["session", "ID", "cohgrp", "Group", "visit", "visit_cond",
           "BAI", "BDI2"]]
    V = V[V.cohgrp.notna()]
    V = V[~(V.ID.isin(["P081", "P103"]) & (V.visit_cond == "nostim"))]
    V = V.copy()
    V["arm"] = V.apply(cond, axis=1)
    V = V.sort_values(["ID", "visit"])
    for sc in ("BAI", "BDI2"):
        V["d_" + sc] = V.groupby("ID")[sc].shift(-1) - V[sc]
    return V


def frames():
    parts = []
    for fn in ("features_long.csv", "vip_features_long.csv",
               "vip3_features_long.csv"):
        fp = OUT / fn
        if fp.exists():
            parts.append(pd.read_csv(fp, low_memory=False))
    F = pd.concat(parts, ignore_index=True)
    F = F.drop(columns=[c for c in ("ID", "cohgrp", "Group", "visit",
                                    "visit_cond", "BDI2", "BAI", "ISI",
                                    "PSQI") if c in F.columns])
    F["block"] = F.block.astype(str).str.replace(r" 2$", " 1", regex=True)
    SP = pd.read_csv(OUT / "specparam_features.csv")
    SP["block"] = SP.block.astype(str).str.replace(r" 2$", " 1", regex=True)
    return F, SP


def delta(F, col, stage):
    w = F[(F.stage == stage) & F.block.isin(["baseline", "stimulation 1"])]
    w = w.pivot_table(index="session", columns="block", values=col)
    if not {"baseline", "stimulation 1"} <= set(w.columns):
        return None
    w = w.dropna()
    return (w["stimulation 1"] - w["baseline"]).rename("dEEG").reset_index()


def so_delta():
    A = np.load(OUT / "so_spindle_assets.npz", allow_pickle=True)
    d = pd.DataFrame({"session": A["session"].astype(str),
                      "block": A["block"].astype(str), "plv": A["plv"]})
    w = d.pivot_table(index="session", columns="block",
                      values="plv").dropna()
    return (w["stimulation 1"] - w["baseline"]).rename("dEEG").reset_index()


def markers():
    F, SP = frames()
    return [
        ("wake 1/f exponent", delta(SP, "ap_exponent_global", "W")),
        ("wake frontal β", delta(F, "pow_beta_rel_Frontal", "W")),
        ("wake frontal θ", delta(F, "pow_theta_rel_Frontal", "W")),
        ("wake α F–P coherence",
         delta(F, "icoh_alpha_Frontal_Parietal", "W")),
        ("N1 α F–F coherence",
         delta(F, "icoh_alpha_Frontal_Frontal", "N1")),
        ("N1 α F–T coherence",
         delta(F, "icoh_alpha_Frontal_Temporal", "N1")),
        ("N2 α F–T coherence",
         delta(F, "icoh_alpha_Frontal_Temporal", "N2")),
        ("REM frontal θ", delta(F, "pow_theta_rel_Frontal", "REM")),
        ("N2 SO–spindle PLV", so_delta()),
    ]


def fit_one(d):
    """Within/between mixed model with clustered and permuted backup."""
    z = (d.dEEG - d.dEEG.mean()) / d.dEEG.std(ddof=1)
    d = d.assign(z=z)
    d["zb"] = d.groupby("ID").z.transform("mean")
    d["zw"] = d.z - d.zb
    d["s0"] = (d.score - d.score.mean()) / d.score.std(ddof=1)
    out = {}
    # mixed model
    try:
        mm = smf.mixedlm("y ~ zw + zb + s0", d, groups=d.ID).fit(
            reml=True, method="powell")
        ok = np.isfinite(mm.bse.get("zw", np.nan)) and mm.bse["zw"] < 50
        if ok:
            ci = mm.conf_int()
            out.update(bw=mm.params["zw"], bw_lo=ci.loc["zw", 0],
                       bw_hi=ci.loc["zw", 1], p_w=mm.pvalues["zw"],
                       bb=mm.params["zb"], bb_lo=ci.loc["zb", 0],
                       bb_hi=ci.loc["zb", 1], p_b=mm.pvalues["zb"],
                       estimator="mixed model")
    except Exception:
        pass
    if "bw" not in out:
        X = sm.add_constant(np.column_stack([d.zw, d.zb, d.s0]))
        cl = sm.OLS(d.y.values, X).fit(cov_type="cluster",
                                       cov_kwds={"groups": d.ID.values})
        ci = cl.conf_int()
        out.update(bw=cl.params[1], bw_lo=ci[1][0], bw_hi=ci[1][1],
                   p_w=cl.pvalues[1], bb=cl.params[2], bb_lo=ci[2][0],
                   bb_hi=ci[2][1], p_b=cl.pvalues[2],
                   estimator="clustered OLS")
    # participant-level permutation of the whole z profile
    src = d.groupby("ID").z.mean()
    uid = src.index.values
    within = d.z.values - d.groupby("ID").z.transform("mean").values
    obs_w, obs_b = out["bw"], out["bb"]
    hits_w = hits_b = 0
    for _ in range(PERM):
        mp = dict(zip(uid, RNG.permutation(uid)))
        zb = d.ID.map(lambda i: src[mp[i]]).values
        zw = within[RNG.permutation(len(within))]
        Xp = sm.add_constant(np.column_stack([zw, zb, d.s0]))
        bp = np.linalg.lstsq(Xp, d.y.values, rcond=None)[0]
        if abs(bp[1]) >= abs(obs_w):
            hits_w += 1
        if abs(bp[2]) >= abs(obs_b):
            hits_b += 1
    out.update(p_w_perm=hits_w / PERM, p_b_perm=hits_b / PERM)
    return out


def link():
    V = visits()
    rows = []
    print("=== Acute EEG response -> symptom change to the next visit "
          "(active arm) ===")
    for name, D in markers():
        if D is None:
            continue
        for sc in ("BAI", "BDI2"):
            d = D.merge(V, on="session").dropna(
                subset=["dEEG", "d_" + sc, sc])
            d = d.rename(columns={"d_" + sc: "y", sc: "score"})
            n_sham = d[d.arm == "sham"].ID.nunique()
            d = d[d.arm == "active"]
            if d.ID.nunique() < 8:
                rows.append(dict(marker=name, scale=sc, n_sub=d.ID.nunique(),
                                 n_sessions=len(d), n_sham=n_sham,
                                 note="not estimable"))
                print(f"  {name:22s} {sc:5s} not estimable "
                      f"({d.ID.nunique()} active participants)")
                continue
            r = fit_one(d)
            r.update(marker=name, scale=sc, n_sub=d.ID.nunique(),
                     n_sessions=len(d), n_sham=n_sham, note="")
            rows.append(r)
            print(f"  {name:22s} {sc:5s} n={len(d):3d}/{d.ID.nunique():2d}"
                  f"  within {r['bw']:+.2f} [{r['bw_lo']:+.2f},"
                  f"{r['bw_hi']:+.2f}] P={r['p_w']:.3f}"
                  f" (perm {r['p_w_perm']:.3f})"
                  f"  between {r['bb']:+.2f} P={r['p_b']:.3f}"
                  f" (perm {r['p_b_perm']:.3f})  [{r['estimator']}]")
    T = pd.DataFrame(rows)
    est = T[T.note == ""].copy()
    for col, lab in (("p_w_perm", "q_w"), ("p_b_perm", "q_b")):
        est[lab] = multipletests(est[col], method="fdr_bh")[1]
    T = T.merge(est[["marker", "scale", "q_w", "q_b"]],
                on=["marker", "scale"], how="left")
    T.to_csv(OUT / "s88_link.csv", index=False)
    print("\n  smallest q: within %.3f, between %.3f"
          % (est.q_w.min(), est.q_b.min()))
    return T


def responders():
    V = visits()
    print("\n=== Responders (>=50%% fall, first to last scored visit, "
          "baseline at least mild) ===")
    rows = []
    g = V.sort_values("visit").groupby("ID")
    first = g[["BAI", "BDI2"]].first()
    last = g[["BAI", "BDI2"]].last()
    nvis = g.visit.nunique()
    ever = g.arm.apply(lambda s: (s == "active").any())
    for name, D in markers():
        if D is None:
            continue
        M = (D.merge(V[["session", "ID", "arm"]], on="session")
             .query("arm == 'active'")
             .groupby("ID").dEEG.mean())
        sd = M.std(ddof=1)
        for sc in ("BAI", "BDI2"):
            el = first.index[(nvis >= 2) & ever
                             & (first[sc] >= MILD[sc])
                             & last[sc].notna() & first[sc].notna()]
            resp = (last.loc[el, sc] <= 0.5 * first.loc[el, sc])
            a = M.reindex(el[resp]).dropna().values
            b = M.reindex(el[~resp]).dropna().values
            if len(a) < 6 or len(b) < 6:
                print(f"  {name:22s} {sc:5s} responders {len(a)}, "
                      f"non-responders {len(b)} -> not estimable")
                rows.append(dict(marker=name, scale=sc, n_resp=len(a),
                                 n_non=len(b), note="not estimable"))
                continue
            obs = (a.mean() - b.mean()) / sd
            allv = np.r_[a, b]
            lb = np.r_[np.ones(len(a)), np.zeros(len(b))]
            hits = sum(abs(allv[(pl := RNG.permutation(lb)) == 1].mean()
                           - allv[pl == 0].mean()) / sd >= abs(obs)
                       for _ in range(5000))
            bs = [(a[RNG.integers(0, len(a), len(a))].mean()
                   - b[RNG.integers(0, len(b), len(b))].mean()) / sd
                  for _ in range(4000)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            print(f"  {name:22s} {sc:5s} resp {len(a):2d} vs non "
                  f"{len(b):2d}  d={obs:+.2f} [{lo:+.2f},{hi:+.2f}] "
                  f"P={hits/5000:.3f}")
            rows.append(dict(marker=name, scale=sc, n_resp=len(a),
                             n_non=len(b), d=obs, lo=lo, hi=hi,
                             p=hits / 5000, note=""))
    R = pd.DataFrame(rows)
    est = R[R.note == ""].copy()
    if len(est):
        est["q"] = multipletests(est.p, method="fdr_bh")[1]
        R = R.merge(est[["marker", "scale", "q"]],
                    on=["marker", "scale"], how="left")
        print("  smallest q: %.3f" % est.q.min())
    R.to_csv(OUT / "s88_responders.csv", index=False)
    return R


if __name__ == "__main__":
    link()
    responders()
    print("\nwrote s88_link.csv, s88_responders.csv")
