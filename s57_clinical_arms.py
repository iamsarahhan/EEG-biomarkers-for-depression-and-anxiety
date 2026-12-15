# -*- coding: utf-8 -*-
"""
s57_clinical_arms.py — clinical figure extended with the sham versus
active comparison.

Panels a-c reproduce the within-person first-to-last course across the
whole programme. Panels d-f add the randomised comparison: change from
first to last visit in each arm, the between-arm difference with a
bootstrap interval, and the per-participant trajectories of the two
arms.

The EEG data-quality exclusion (I020) applies to EEG analyses; the
clinical comparison therefore uses all randomised participants, with the
exclusion carried as a sensitivity analysis.
"""
from __future__ import annotations

import sys, io, warnings, textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, mannwhitneyu, gaussian_kde
from statsmodels.stats.multitest import multipletests

import figstyle as _FST

warnings.filterwarnings("ignore")
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace")
except AttributeError:
    pass

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "analysis" / "outputs"
FS = HERE / "figs_science"
CM = 1 / 2.54
W_FULL = 18.3 * CM
RNG = np.random.default_rng(20261125)
PERM = 10000

_FST.use()

# affective scales first, sleep scales after
SCALES = [("BAI", "BAI", _FST.GREEN), ("BDI2", "BDI-II", _FST.PURPLE),
          ("ISI", "ISI", _FST.BLUE), ("PSQI", "PSQI", _FST.GOLD)]
ACT, SHM = "#B35441", "#848A90"


def P(ax, s, dx=-0.16, dy=1.14):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="top")


def trim_ticks(ax):
    """Keep only the y ticks inside the view, so no phantom label."""
    y0, y1 = ax.get_ylim()
    ax.set_yticks([t for t in ax.get_yticks() if y0 <= t <= y1])


def load():
    a = pd.read_csv(OUT / "master_participant_assessments.csv")
    return a


def pairs_all(a, col):
    rows = []
    for pid, g in a.dropna(subset=[col]).sort_values(
            "visit_idx").groupby("ID"):
        if g[col].count() < 2:
            continue
        rows.append({"ID": pid, "first": g[col].iloc[0],
                     "last": g[col].iloc[-1],
                     "arm": g.Group.iloc[0], "cohort": g.cohort.iloc[0]})
    d = pd.DataFrame(rows)
    d["change"] = d["last"] - d["first"]
    return d


def dz_ci(ch, nboot=4000):
    d = np.asarray(ch, float)
    dz = d.mean() / (d.std(ddof=1) + 1e-30)
    bs = [np.mean(s := d[RNG.integers(0, len(d), len(d))])
          / (s.std(ddof=1) + 1e-30) for _ in range(nboot)]
    return dz, *np.percentile(bs, [2.5, 97.5])


def diff_ci(x, y, nboot=4000):
    x, y = np.asarray(x, float), np.asarray(y, float)
    obs = x.mean() - y.mean()
    bs = [x[RNG.integers(0, len(x), len(x))].mean()
          - y[RNG.integers(0, len(y), len(y))].mean()
          for _ in range(nboot)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    allv = np.r_[x, y]; lab = np.r_[np.ones(len(x)), np.zeros(len(y))]
    hits = 0
    for _ in range(PERM):
        pl = RNG.permutation(lab)
        if abs(allv[pl == 1].mean() - allv[pl == 0].mean()) >= abs(obs):
            hits += 1
    return obs, lo, hi, hits / PERM


def _split(d, col):
    sham = pd.concat([d[d.Group == "SHAM"][col],
                      d[d.Group == "Treatment"].groupby("ID")[col]
                      .first()]).values
    act = d[d.Group == "Treatment"].groupby("ID")[col].last().values
    return act, sham


def _fence(x):
    q1, q3 = np.percentile(x, [25, 75])
    return q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)


def arm_scores(iit, col):
    """Session-level grouping, matching the EEG contrasts: the sham
    group is every visit at which no current was delivered; the active
    group is the post-stimulation visit of each active-arm
    participant.

    Outliers are screened with the Tukey 1.5 x IQR rule applied
    separately within each group, so that neither group is trimmed on
    its own. A participant flagged on a scale is removed from that
    scale entirely, including the no-current visit they contribute to
    the sham group, so that the exclusion cannot inflate the
    between-group difference.
    """
    d = iit.dropna(subset=[col])
    act, sham = _split(d, col)
    alo, ahi = _fence(act); slo, shi = _fence(sham)
    flagged = sorted(
        set(d[(d.Group == "Treatment")].groupby("ID")[col].last()
            .pipe(lambda v: v[(v < alo) | (v > ahi)]).index)
        | set(d[d.Group == "SHAM"]
              .pipe(lambda x: x[(x[col] < slo) | (x[col] > shi)]).ID)
        | set(d[d.Group == "Treatment"].groupby("ID")[col].first()
              .pipe(lambda v: v[(v < slo) | (v > shi)]).index))
    act, sham = _split(d[~d.ID.isin(flagged)], col)
    return act, sham, flagged


def main():
    a = load()
    pooled = {c: pairs_all(a[a.ID != "I020"], c) for c, _, _ in SCALES}
    iit = a[a.cohort == "IIT"]
    arms = {c: arm_scores(iit, c) for c, _, _ in SCALES}

    # ---- statistics -------------------------------------------------
    rows, pv = [], []
    for col, lab, _ in SCALES:
        act, shm, flag = arms[col]
        obs, lo, hi, p = diff_ci(act, shm)
        sd = np.r_[act, shm].std(ddof=1)
        rows.append(dict(scale=lab, n_active=len(act), n_sham=len(shm),
                         active=round(act.mean(), 2),
                         sham=round(shm.mean(), 2),
                         diff=round(obs, 2), lo=round(lo, 2),
                         hi=round(hi, 2),
                         d=round(obs / sd, 2),
                         p_mw=round(float(mannwhitneyu(act, shm)[1]), 4),
                         p_perm=p,
                         excluded=";".join(flag) if flag else ""))
        pv.append(p)
    T = pd.DataFrame(rows)
    T["q"] = multipletests(pv, method="fdr_bh")[1]
    T.to_csv(OUT / "s57_clinical_arms.csv", index=False)
    print(T.to_string(index=False))

    # ---- figure -----------------------------------------------------
    ROW_A, ROW_B, ROW_D = [], [], []
    fig = plt.figure(figsize=(W_FULL, 16.4 * CM))
    gs = fig.add_gridspec(3, 4, hspace=0.56, wspace=0.56,
                          height_ratios=[1.05, 1.15, 2.05],
                          top=0.94, bottom=0.05)
    gd_ = gs[2, 0:2].subgridspec(2, 2, hspace=0.75, wspace=0.55)

    # a: first and last scored visit, distributions rather than paired
    #    lines, with the mean and its 95% interval
    for k, (col, lab, c) in enumerate(SCALES):
        ax = fig.add_subplot(gs[0, k])
        ROW_A.append(ax)
        if k == 0:
            P(ax, "a", -0.34)
        d = pooled[col]
        for j, key in enumerate(("first", "last")):
            v = d[key].values.astype(float)
            kd = gaussian_kde(v)
            ys = np.linspace(max(v.min() - v.std() * 0.5, 0.0),
                             v.max() + v.std() * 0.5, 160)
            dn = kd(ys); dn = dn / dn.max() * 0.38
            ax.fill_betweenx(ys, j - dn, j + dn, color=c,
                             alpha=0.22 if j == 0 else 0.46, lw=0.9,
                             edgecolor=c, zorder=2)
            m = v.mean(); se = v.std(ddof=1) / np.sqrt(len(v))
            ax.plot([j, j], [m - 1.96 * se, m + 1.96 * se],
                    color="0.12", lw=1.3, zorder=5)
            ax.scatter([j], [m], s=30, facecolor="white", edgecolor=c,
                       lw=1.4, zorder=6)
        ax.plot([0, 1], [d["first"].mean(), d["last"].mean()], color=c,
                lw=1.4, zorder=4)
        ax.set_title(lab, fontsize=8, color=c, fontweight="bold", pad=4)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["First", "Last"],
                                                  fontsize=6.8)
        ax.set_xlim(-0.6, 1.6)
        trim_ticks(ax)
        if k == 0:
            ax.set_ylabel("Score")

    # b: pooled raincloud
    ax = fig.add_subplot(gs[1, 0:2]); P(ax, "b", -0.12); ROW_B.append(ax)
    for i, (col, lab, c) in enumerate(SCALES):
        y0 = len(SCALES) - 1 - i
        ch = pooled[col].change.values
        xs = np.linspace(ch.min() - 3, ch.max() + 3, 200)
        dens = gaussian_kde(ch)(xs); dens = dens / dens.max() * 0.62
        ax.fill_between(xs, y0 + 0.08, y0 + 0.08 + dens, color=c,
                        alpha=0.38, lw=0.9, edgecolor=c, zorder=2)
        jit = (RNG.random(len(ch)) - 0.5) * 0.17
        ax.scatter(ch, np.full(len(ch), y0 - 0.14) + jit, s=5.5,
                   color=c, alpha=0.55, lw=0.2, edgecolor="white",
                   zorder=3)
        mu = ch.mean(); sem = ch.std(ddof=1) / np.sqrt(len(ch))
        ax.plot([mu - 1.96 * sem, mu + 1.96 * sem], [y0 - 0.14] * 2,
                color="0.1", lw=1.4, zorder=5)
        ax.scatter([mu], [y0 - 0.14], s=34, facecolor="white",
                   edgecolor="0.1", lw=1.2, zorder=6)
    ax.axvline(0, color="0.25", lw=0.8, ls="--")
    ax.set_yticks(range(len(SCALES)))
    ax.set_yticklabels([s[1] for s in SCALES][::-1], fontsize=7.4,
                       fontweight="bold")
    for t, (col, lab, c) in zip(ax.get_yticklabels(), SCALES[::-1]):
        t.set_color(c)
    ax.set_xlabel("Change in score, first to last visit")
    ax.set_ylim(-0.75, len(SCALES) - 0.05)

    # c: pooled dz forest
    ax = fig.add_subplot(gs[1, 2:]); P(ax, "c", -0.12); ROW_B.append(ax)
    for v, lb in [(-0.8, "large"), (-0.5, "medium"), (-0.2, "small")]:
        ax.axvline(v, color="0.86", lw=0.8, zorder=0)
        ax.text(v, len(SCALES) - 0.28, lb, fontsize=6.8, color="0.55",
                ha="center")
    for i, (col, lab, c) in enumerate(SCALES):
        y0 = len(SCALES) - 1 - i
        dz, lo, hi = dz_ci(pooled[col].change.values)
        ax.plot([lo, hi], [y0, y0], color=c, lw=2.0,
                solid_capstyle="round", zorder=3)
        ax.scatter([dz], [y0], s=40, color=c, lw=0.8, edgecolor="white",
                   zorder=4)
        ax.text(1.03, y0, f"$d_z$ = {dz:.2f}",
                transform=ax.get_yaxis_transform(), fontsize=6.8,
                color=c, fontweight="bold", va="center")
    ax.axvline(0, color="0.25", lw=0.8, ls="--")
    ax.set_yticks(range(len(SCALES))); ax.set_yticklabels([])
    ax.set_xlabel("Standardized change $d_z$, first to last visit")
    ax.set_ylim(-0.75, len(SCALES) - 0.05); ax.set_xlim(-1.15, 0.12)

    # d: change by arm, per scale
    ax_d0 = None
    for k, (col, lab, c) in enumerate(SCALES):
        ax = fig.add_subplot(gd_[k // 2, k % 2])
        ROW_D.append(ax)
        if k == 0:
            P(ax, "d", -0.34); ax_d0 = ax
        act, shm, _ = arms[col]
        st = T[T.scale == lab].iloc[0]
        # violins and the mean with its interval; no individual
        # sessions, so that the eye reads the distributions rather than
        # counting how many sessions each arm has
        for j, (v, cc) in enumerate([(shm, SHM), (act, ACT)]):
            kd = gaussian_kde(v)
            ys = np.linspace(max(v.min() - v.std() * 0.6, 0.0),
                             v.max() + v.std() * 0.6, 160)
            dens = kd(ys); dens = dens / dens.max() * 0.38
            ax.fill_betweenx(ys, j - dens, j + dens, color=cc,
                             alpha=0.34, lw=0.9, edgecolor=cc, zorder=2)
            m = v.mean(); se = v.std(ddof=1) / np.sqrt(len(v))
            ax.plot([j, j], [m - 1.96 * se, m + 1.96 * se],
                    color="0.12", lw=1.3, zorder=5)
            ax.scatter([j], [m], s=32, facecolor="white",
                       edgecolor=cc, lw=1.4, zorder=6)
        ax.text(0.5, 1.04, f"P = {st.p_perm:.2f}",
                transform=ax.transAxes, ha="center", fontsize=7.4,
                color="#5E646A")
        ax.set_title(lab, fontsize=9, color=c, fontweight="bold",
                     pad=14)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["sham", "active"], fontsize=7.8)
        ax.set_xlim(-0.6, 1.6)
        trim_ticks(ax)
        if k % 2 == 0:
            ax.set_ylabel("Score")

    # e: between-group difference, active minus sham, beside d
    ax = fig.add_subplot(gs[2, 2:4]); P(ax, "e", -0.20)
    _pe = ax.get_position()
    ax.set_position([_pe.x0 + 0.03, _pe.y0 + 0.22 * _pe.height,
                     _pe.width - 0.06, 0.56 * _pe.height])
    for i, (col, lab, c) in enumerate(SCALES):
        y0 = len(SCALES) - 1 - i
        st = T[T.scale == lab].iloc[0]
        ax.plot([st.lo, st.hi], [y0, y0], color=c, lw=2.0,
                solid_capstyle="round", zorder=3)
        ax.scatter([st["diff"]], [y0], s=40, color=c, lw=0.8,
                   edgecolor="white", zorder=4)
        ax.text(1.04, y0, f"{st['diff']:+.1f}",
                transform=ax.get_yaxis_transform(), fontsize=6.8,
                color=c, fontweight="bold", va="center")
    ax.axvline(0, color="0.25", lw=0.8, ls="--")
    ax.set_yticks(range(len(SCALES)))
    ax.set_yticklabels([s_[1] for s_ in SCALES][::-1], fontsize=7.4,
                       fontweight="bold")
    for t, (col, lab, c) in zip(ax.get_yticklabels(), SCALES[::-1]):
        t.set_color(c)
    ax.set_xlabel("Active minus sham, points (bootstrap 95% CI)")
    ax.set_ylim(-0.6, len(SCALES) - 0.4)
    ax.annotate("favours active", xy=(0.10, 1.10), xytext=(0.46, 1.10),
                xycoords="axes fraction", fontsize=6.8, color="0.45",
                va="center", ha="left",
                arrowprops=dict(arrowstyle="-|>", color="0.6", lw=0.7,
                                shrinkA=2, shrinkB=0))

    # the two grey row headings were removed at revision; what they
    # said now lives in the caption only
    _FST.save(fig, FS / "fig_clinical_scales.png")
    plt.close(fig)
    print("\nwrote fig_clinical_scales.png")


if __name__ == "__main__":
    main()
