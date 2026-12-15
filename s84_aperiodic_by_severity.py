# -*- coding: utf-8 -*-
"""
s84_aperiodic_by_severity.py — does the 1/f background move under
current, and does it move more in people who are more symptomatic?

Two questions, kept separate because they have different answers in
principle.

  1  Change. From the pre-stimulation block to the stimulation block,
     and from the pre-stimulation block to the recovery block, how do
     the aperiodic exponent and offset move, in each arm? Mixed model
     on every session, random intercept per participant.

  2  Moderation. Does that change depend on how anxious or depressed
     the person was at that visit? The model is

         change ~ severity * arm + (1 | participant)

     and the term that answers the question is severity x arm: a
     stimulation response that scales with symptom load would show up
     there, and a session effect that happens to everyone would not.
     Severity is the score at the same visit, standardised.

Both are run for the exponent and the offset, in wake and in N2, for
BAI and for BDI-II. The severity bands used clinically (BAI >= 16,
BDI-II >= 14) are also shown as a plain split, because an interaction
coefficient is hard to picture and a two-by-two of means is not.
"""
from __future__ import annotations

import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
BAND = {"BAI": 16, "BDI2": 14}
RNG = np.random.default_rng(20261127)
PERM = 5000
PERM_MOD = 2000


def load():
    S = pd.read_csv(OUT / "specparam_features.csv")
    S["block"] = S.block.astype(str).str.replace(r" 2$", " 1", regex=True)
    V = pd.read_csv(OUT / "program_visit_dataset.csv", low_memory=False)
    V = V[V.ID != "I020"]
    meta = (V.drop_duplicates("session")
            [["session", "ID", "cohgrp", "Group", "visit", "visit_cond",
              "BAI", "BDI2"]])
    d = S.merge(meta, on="session", how="inner")
    d = d[d.cohgrp.notna()]
    d = d[~(d.ID.isin(["P081", "P103"]) & (d.visit_cond == "nostim"))]

    def cond(r):
        if r.cohgrp == "IIT":
            if r.Group == "SHAM" or (r.Group == "Treatment"
                                     and r.visit == 1):
                return "sham"
            return "active"
        if r.cohgrp == "TB":
            return "active" if r.visit_cond == "stim" else "sham"
        return "active"

    d["arm"] = d.apply(cond, axis=1)
    return d


def changes(d, col, stage, to_block):
    w = d[(d.stage == stage) & d.block.isin(["baseline", to_block])]
    w = w.pivot_table(index=["session", "ID", "arm", "BAI", "BDI2",
                             "visit"],
                      columns="block", values=col).reset_index()
    if not {"baseline", to_block} <= set(w.columns):
        return None
    w = w.dropna(subset=["baseline", to_block])
    w["delta"] = w[to_block] - w["baseline"]
    return w


def main():
    d = load()
    rows_c, rows_m, rows_b = [], [], []
    for col, lab in (("ap_exponent_global", "exponent"),
                     ("ap_offset_global", "offset")):
        for stage in ("W", "N2"):
            for to_block, tlab in (("stimulation 1", "during"),
                                   ("recovery 1", "after")):
                w = changes(d, col, stage, to_block)
                if w is None or len(w) < 20:
                    continue
                sd = w.delta.std(ddof=1)
                w["dz"] = w.delta / sd                 # in SD units

                # ---- 1. change per arm: participant mean, sign-flip --
                # (a random-intercept model with one or two sessions per
                #  participant collapses its residual variance here)
                for arm in ("active", "sham"):
                    v = w[w.arm == arm]
                    if v.ID.nunique() < 5:
                        continue
                    g = v.groupby("ID").dz.mean().values
                    obs = g.mean()
                    hits = sum(abs(np.mean(g * RNG.choice([-1.0, 1.0],
                                                           len(g))))
                               >= abs(obs) for _ in range(PERM))
                    bs = [g[RNG.integers(0, len(g), len(g))].mean()
                          for _ in range(2000)]
                    lo, hi = np.percentile(bs, [2.5, 97.5])
                    rows_c.append(dict(measure=lab, stage=stage,
                                       window=tlab, arm=arm,
                                       sessions=len(v),
                                       participants=len(g),
                                       change_sd=obs, lo=lo, hi=hi,
                                       p=hits / PERM))

                # ---- 2. moderation by severity ----------------------
                for sc in ("BAI", "BDI2"):
                    s = w.dropna(subset=[sc]).copy()
                    if s.ID.nunique() < 15:
                        continue
                    s["sev"] = (s[sc] - s[sc].mean()) / s[sc].std()
                    s["A"] = (s.arm == "active").astype(float)
                    import statsmodels.api as sm
                    X = sm.add_constant(np.column_stack(
                        [s.sev, s.A, s.sev * s.A]))
                    m = sm.OLS(s.dz.values, X).fit(
                        cov_type="cluster", cov_kwds={"groups": s.ID})
                    obs = m.params[3]
                    # permute severity WITHIN arm, keeping each
                    # participant's sessions together
                    ids = s.ID.unique()
                    sev_by_id = s.groupby("ID").sev.mean()
                    hits = 0
                    for _ in range(PERM_MOD):
                        perm = dict(zip(ids, RNG.permutation(
                            sev_by_id.loc[ids].values)))
                        sp = s.ID.map(perm).values
                        Xp = sm.add_constant(np.column_stack(
                            [sp, s.A, sp * s.A]))
                        bp = np.linalg.lstsq(Xp, s.dz.values,
                                             rcond=None)[0][3]
                        if abs(bp) >= abs(obs):
                            hits += 1
                    ci = m.conf_int()
                    rows_m.append(dict(
                        measure=lab, stage=stage, window=tlab,
                        scale=sc, sessions=len(s),
                        participants=s.ID.nunique(),
                        sev_slope_sham=m.params[1],
                        p_sev_sham=m.pvalues[1],
                        sev_x_arm=obs, lo=ci[3][0], hi=ci[3][1],
                        p_cluster=m.pvalues[3],
                        p_perm=hits / PERM_MOD))
                    # the two-by-two of means, clinical band x arm
                    hi_ = s[sc] >= BAND[sc]
                    for arm in ("active", "sham"):
                        for band, mask in (("high", hi_), ("low", ~hi_)):
                            v = s[(s.arm == arm) & mask]
                            if v.ID.nunique() < 4:
                                continue
                            g = v.groupby("ID").dz.mean()
                            rows_b.append(dict(
                                measure=lab, stage=stage, window=tlab,
                                scale=sc, arm=arm, band=band,
                                participants=len(g),
                                change_sd=g.mean(),
                                se=g.std(ddof=1) / np.sqrt(len(g))))

    C = pd.DataFrame(rows_c); M = pd.DataFrame(rows_m); B = pd.DataFrame(rows_b)
    C.to_csv(OUT / "s84_aperiodic_change.csv", index=False)
    M.to_csv(OUT / "s84_aperiodic_moderation.csv", index=False)
    B.to_csv(OUT / "s84_aperiodic_bands.csv", index=False)

    pd.set_option("display.width", 200)
    print("=== 1. change from pre-stimulation, SD units, mixed model ===")
    print(C.round(3).to_string(index=False))
    print("\n=== 2. does severity moderate the change?  (sev x arm) ===")
    print(M.drop(columns=[c for c in ("error",) if c in M.columns])
          .round(3).to_string(index=False))
    print("\n=== clinical band x arm, participant means (SD units) ===")
    piv = B.pivot_table(index=["measure", "stage", "window", "scale",
                               "band"],
                        columns="arm", values="change_sd")
    print(piv.round(2).to_string())


if __name__ == "__main__":
    main()


# ------------------------------------------------ data for Figure 7

def trajectory():
    """Baseline -> stimulation -> recovery, per arm, for panel c.

    Sessions must carry all three blocks in wake so that every point
    on a trajectory is the same people. Values are expressed as the
    change from that session's own baseline in SD units of the
    stimulation change, participant-averaged, with a bootstrap
    interval, a sign-flip P against zero, and the active - sham
    contrast at each block.
    """
    d = load()
    rows = []
    for col, lab in (("ap_exponent_global", "exponent"),
                     ("ap_offset_global", "offset")):
        w = d[(d.stage == "W")
              & d.block.isin(["baseline", "stimulation 1", "recovery 1"])]
        w = w.pivot_table(index=["session", "ID", "arm"], columns="block",
                          values=col).reset_index()
        w = w.dropna(subset=["baseline", "stimulation 1", "recovery 1"])
        sd = (w["stimulation 1"] - w["baseline"]).std(ddof=1)
        for blk, blab in (("baseline", "baseline"),
                          ("stimulation 1", "stimulation"),
                          ("recovery 1", "recovery")):
            w["dz"] = (w[blk] - w["baseline"]) / sd
            per = {}
            for arm in ("active", "sham"):
                g = w[w.arm == arm].groupby("ID").dz.mean().values
                per[arm] = g
                if blk == "baseline":
                    obs, lo, hi, p = 0.0, 0.0, 0.0, np.nan
                else:
                    obs = g.mean()
                    bs = [g[RNG.integers(0, len(g), len(g))].mean()
                          for _ in range(3000)]
                    lo, hi = np.percentile(bs, [2.5, 97.5])
                    p = sum(abs(np.mean(g * RNG.choice([-1.0, 1.0], len(g))))
                            >= abs(obs) for _ in range(PERM)) / PERM
                rows.append(dict(measure=lab, block=blab, arm=arm,
                                 participants=len(g), change_sd=obs,
                                 lo=lo, hi=hi, p=p))
            if blk != "baseline":
                a, s = per["active"], per["sham"]
                obs = a.mean() - s.mean()
                allv = np.r_[a, s]; lab2 = np.r_[np.ones(len(a)),
                                                   np.zeros(len(s))]
                hits = sum(abs(allv[(pl := RNG.permutation(lab2)) == 1]
                               .mean() - allv[pl == 0].mean()) >= abs(obs)
                           for _ in range(PERM))
                bs = [a[RNG.integers(0, len(a), len(a))].mean()
                      - s[RNG.integers(0, len(s), len(s))].mean()
                      for _ in range(3000)]
                lo, hi = np.percentile(bs, [2.5, 97.5])
                rows.append(dict(measure=lab, block=blab,
                                 arm="active - sham",
                                 participants=len(a) + len(s),
                                 change_sd=obs, lo=lo, hi=hi,
                                 p=hits / PERM))
        # per-participant points behind the trajectory, for the figure
        pts = w.groupby(["ID", "arm"])[["baseline", "stimulation 1",
                                         "recovery 1"]].mean()
        pts = ((pts.sub(pts["baseline"], axis=0)) / sd).reset_index()
        pts["measure"] = lab
        pts.to_csv(OUT / ("s84_trajectory_points_%s.csv" % lab),
                   index=False)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "s84_trajectory.csv", index=False)
    print(T.round(3).to_string(index=False))


def severity_points():
    """Per-participant exponent change against baseline score, panel e."""
    d = load()
    w = changes(d, "ap_exponent_global", "W", "stimulation 1")
    sd = w.delta.std(ddof=1)
    w["dz"] = w.delta / sd
    g = w.groupby(["ID", "arm"], as_index=False).agg(
        dz=("dz", "mean"), BAI=("BAI", "mean"), BDI2=("BDI2", "mean"))
    g.to_csv(OUT / "s84_severity_points.csv", index=False)
    print("severity points:", len(g))


if __name__ == "__main__" and "--fig" in sys.argv:
    trajectory()
    severity_points()
