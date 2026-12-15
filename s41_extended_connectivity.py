# -*- coding: utf-8 -*-
"""
s41_extended_connectivity.py — the four connectivity families not previously
computed (user request, 2026-11-24):

  1. debiased wPLI in NON-sigma bands: delta, theta, alpha, beta
     (pairs: frontal-parietal, frontal-temporal, interhemispheric)
  2. DIRECTED connectivity: phase slope index (PSI, Nolte 2008),
     frontal->parietal, per band (positive = frontal leads)
  3. cross-regional phase-amplitude coupling (Tort modulation index):
     wake theta(4-8)phase -> gamma(30-45)amp, frontal-frontal and
     frontal->parietal; N2 delta(0.5-4)phase -> sigma(12-16)amp frontal
  4. graph-theory metrics on the 13-channel wPLI adjacency per band
     (theta, alpha, beta; + sigma): mean node strength, weighted
     clustering coefficient (Onnela), global efficiency

Per session, BASELINE block, stages W and N2 (epochs capped at 75).
Output: extconn_features.csv; analyses: earliest-session severity (BAI /
BDI-II) and prognosis (baseline -> change), pooled participant-level
Spearman + 2000-permutation p, BH-FDR per family. Post-hoc; nominal p
reported alongside q per the investigator's request.
"""
from __future__ import annotations

import sys, io, time, warnings
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import mne
from scipy.signal import hilbert, welch, csd
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace")
except AttributeError:
    pass

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s02_features as F

OUT = HERE / "outputs"
ROOT = HERE.parent
RNG = np.random.default_rng(20261124)
PERM = 2000
STAGE_CODE = {"W": 0, "N2": 3}
MAXEP = 75
BANDS = {"delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 12.0),
         "beta": (16.0, 30.0), "sigma": (12.0, 16.0)}
REG = {"Frontal": ["Fp1", "Fp2", "F3", "F4", "F7", "F8"],
       "Parietal": ["P3", "P4"], "Temporal": ["T3", "T4"]}
HOMO = [("Fp1", "Fp2"), ("F3", "F4"), ("F7", "F8"), ("C3", "C4"),
        ("T3", "T4"), ("P3", "P4")]


def session_paths():
    key = pd.read_excel(ROOT / "sessions_key.xlsx")
    m = {r.session_id: ROOT / r.fif_path for _, r in key.iterrows()}
    vu = pd.read_csv(ROOT / "_incoming/vip_usable.csv")
    V = pd.read_csv(OUT / "program_visit_dataset.csv", low_memory=False)
    vipmap = {}
    for _, r in vu[vu.fin.notna()].iterrows():
        vipmap[f"{r.ID}|{r.ts}"] = Path(r.fin)
    for p in (ROOT / "_incoming/vip3_pipeline/Data/VIP3").rglob(
            "*_raw_fin.fif"):
        sid = p.name.split("_")[0]; order = int(p.name.split("_")[1])
        vipmap[f"{sid}|{order:02d}"] = p
    out = {}
    for s in V.session.unique():
        if s in m:
            out[s] = m[s]
        elif s in vipmap:
            out[s] = vipmap[s]
    return out


def band_analytic(flat, sf, lo, hi, shape):
    filt = mne.filter.filter_data(flat, sf, lo, hi, verbose="ERROR")
    return hilbert(filt.reshape(shape), axis=-1)


def wpli_pair(z, i, j):
    im = np.imag(z[i] * np.conj(z[j])).mean(axis=-1)      # per epoch
    den = np.mean(np.abs(im))
    return np.abs(np.mean(im)) / den if den > 0 else np.nan


def tort_mi(ph, amp, nbins=18):
    bins = np.linspace(-np.pi, np.pi, nbins + 1)
    m = np.array([amp[(ph >= bins[k]) & (ph < bins[k + 1])].mean()
                  for k in range(nbins)])
    if np.any(~np.isfinite(m)) or m.sum() <= 0:
        return np.nan
    p = m / m.sum()
    return float((np.log(nbins) + np.sum(p * np.log(p))) / np.log(nbins))


def graph_metrics(Wm):
    n = Wm.shape[0]
    Wn = Wm / (Wm.max() + 1e-20)
    k = (Wm > 0).sum(axis=1)
    cw = np.cbrt(Wn)
    num = np.diag(cw @ cw @ cw)
    C = np.where(k > 1, num / (k * (k - 1) + 1e-20), 0.0)
    D = np.where(Wm > 0, 1.0 / (Wm + 1e-20), np.inf)
    np.fill_diagonal(D, 0.0)
    for kk in range(n):                                   # Floyd-Warshall
        D = np.minimum(D, D[:, kk:kk + 1] + D[kk:kk + 1, :])
    inv = 1.0 / D[np.triu_indices(n, 1)]
    inv = inv[np.isfinite(inv)]
    return {"strength": float(Wm.sum(axis=1).mean()),
            "clustering": float(C.mean()),
            "efficiency": float(inv.mean()) if len(inv) else np.nan}


def session_features(fif):
    raw = mne.io.read_raw_fif(fif, preload=True, verbose="ERROR")
    sf = raw.info["sfreq"]
    out = []
    for stg, code in STAGE_CODE.items():
        try:
            ep, ch = F.clean_epochs(raw, code, "baseline")
        except Exception:
            continue
        if ep.shape[0] < 10:
            continue
        ep = ep[:MAXEP]
        nE, nC, nT = ep.shape
        ix = {c: i for i, c in enumerate(ch)}
        flat = ep.transpose(1, 0, 2).reshape(nC, -1).astype(float)
        row = {"stage": stg, "n_epochs": int(nE)}

        fp_pairs = [(ix[a], ix[b]) for a in REG["Frontal"]
                    for b in REG["Parietal"] if a in ix and b in ix]
        ft_pairs = [(ix[a], ix[b]) for a in REG["Frontal"]
                    for b in REG["Temporal"] if a in ix and b in ix]
        ih_pairs = [(ix[a], ix[b]) for a, b in HOMO
                    if a in ix and b in ix]

        zs = {}
        for bname, (lo, hi) in BANDS.items():
            z = band_analytic(flat, sf, lo, hi, (nC, nE, nT))
            zs[bname] = z
            if bname != "sigma":
                for lab, pairs in [("FP", fp_pairs), ("FT", ft_pairs),
                                   ("IH", ih_pairs)]:
                    v = [wpli_pair(z, i, j) for i, j in pairs]
                    row[f"wpli_{bname}_{lab}"] = float(np.nanmean(v)) \
                        if v else np.nan
            # graph on full 13-ch wPLI adjacency
            if bname in ("theta", "alpha", "beta", "sigma"):
                Wm = np.zeros((nC, nC))
                for i, j in combinations(range(nC), 2):
                    w = wpli_pair(z, i, j)
                    Wm[i, j] = Wm[j, i] = 0.0 if not np.isfinite(w) else w
                g = graph_metrics(Wm)
                for k2, v2 in g.items():
                    row[f"graph_{bname}_{k2}"] = v2

        # PSI frontal->parietal per band (welch cross-spectra)
        nseg = nT
        for bname, (lo, hi) in BANDS.items():
            if bname == "delta":
                continue
            vals = []
            for i, j in fp_pairs:
                fr, pxi = welch(flat[i], fs=sf, nperseg=nseg)
                _, pxj = welch(flat[j], fs=sf, nperseg=nseg)
                _, pij = csd(flat[i], flat[j], fs=sf, nperseg=nseg)
                sel = np.where((fr >= lo) & (fr <= hi))[0]
                if len(sel) < 3:
                    continue
                coh = pij / np.sqrt(pxi * pxj + 1e-30)
                psi = np.sum(np.imag(np.conj(coh[sel[:-1]])
                                     * coh[sel[1:]]))
                vals.append(psi)
            row[f"psi_{bname}_F2P"] = float(np.nanmean(vals)) \
                if vals else np.nan

        # PAC (Tort MI) on region-mean signals
        def regmean(reg):
            sel = [ix[c] for c in REG[reg] if c in ix]
            return flat[sel].mean(axis=0) if sel else None

        fm, pm = regmean("Frontal"), regmean("Parietal")
        if fm is not None:
            if stg == "W" and sf / 2 > 45:
                ph = np.angle(hilbert(mne.filter.filter_data(
                    fm[None], sf, 4, 8, verbose="ERROR")[0]))
                for lab, sigl in [("FF", fm), ("FP", pm)]:
                    if sigl is None:
                        continue
                    amp = np.abs(hilbert(mne.filter.filter_data(
                        sigl[None], sf, 30, 45, verbose="ERROR")[0]))
                    row[f"pac_thetagamma_{lab}"] = tort_mi(ph, amp)
            if stg == "N2":
                ph = np.angle(hilbert(mne.filter.filter_data(
                    fm[None], sf, 0.5, 4, verbose="ERROR")[0]))
                amp = np.abs(hilbert(mne.filter.filter_data(
                    fm[None], sf, 12, 16, verbose="ERROR")[0]))
                row["pac_deltasigma_FF"] = tort_mi(ph, amp)
        out.append(row)
    return out


def extract():
    paths = session_paths()
    print(f"sessions: {len(paths)}", flush=True)
    rows, t0 = [], time.time()
    for k, (sess, p) in enumerate(sorted(paths.items()), 1):
        try:
            for r in session_features(p):
                r["session"] = sess
                rows.append(r)
        except Exception as e:
            print(f"  !! {sess}: {type(e).__name__}: {e}", flush=True)
        if k % 20 == 0 or k == len(paths):
            print(f"  {k}/{len(paths)} rows={len(rows)} "
                  f"{(time.time()-t0)/60:.1f} min", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "extconn_features.csv", index=False)
    print("wrote extconn_features.csv", df.shape)
    return df


def perm_spear(x, y, obs):
    hits = sum(abs(spearmanr(RNG.permutation(np.asarray(x)), y)[0])
               >= abs(obs) for _ in range(PERM))
    return hits / PERM


def analyse(df):
    meta = (pd.read_csv(OUT / "program_visit_dataset.csv",
                        low_memory=False).drop_duplicates("session")
            [["session", "ID", "cohgrp", "visit", "BAI", "BDI2"]])
    d = df.merge(meta, on="session", how="left")
    d = d[d.cohgrp.notna() & (d.ID != "I020")]
    feats = [c for c in d.columns if c.startswith(
        ("wpli_", "psi_", "pac_", "graph_"))]
    fam = {"wpli": "wPLI non-sigma", "psi": "directed (PSI)",
           "pac": "PAC", "graph": "graph"}

    S1, S2 = [], []
    for stg in ["W", "N2"]:
        b = d[d.stage == stg].sort_values("visit")
        for col in feats:
            d0 = b.dropna(subset=[col])
            if not len(d0):
                continue
            g = d0.groupby("ID")
            first = pd.DataFrame({
                "m": g[col].first(), "BAI": g.BAI.first(),
                "BDI2": g.BDI2.first(), "bai_l": g.BAI.last(),
                "bdi_l": g.BDI2.last(), "nvis": g.visit.nunique()})
            for sc, lab in [("BAI", "BAI"), ("BDI2", "BDI-II")]:
                dd = first.dropna(subset=["m", sc])
                if len(dd) >= 12:
                    r = spearmanr(dd.m, dd[sc])[0]
                    S1.append({"family": fam[col.split("_")[0]],
                               "feature": col, "stage": stg, "scale": lab,
                               "n": len(dd), "rho": round(r, 3),
                               "p_perm": perm_spear(dd.m, dd[sc], r)})
            first["dBAI"] = first.bai_l - first.BAI
            first["dBDI2"] = first.bdi_l - first.BDI2
            for sc, lab in [("dBAI", "dBAI"), ("dBDI2", "dBDI-II")]:
                dd = first[first.nvis >= 2].dropna(subset=["m", sc])
                if len(dd) >= 12:
                    r = spearmanr(dd.m, dd[sc])[0]
                    S2.append({"family": fam[col.split("_")[0]],
                               "feature": col, "stage": stg, "scale": lab,
                               "n": len(dd), "rho": round(r, 3),
                               "p_perm": perm_spear(dd.m, dd[sc], r)})

    for nm, rows in [("S1_severity", S1), ("S2_prognosis", S2)]:
        t = pd.DataFrame(rows)
        t["q"] = np.nan
        for f_, idx in t.groupby("family").groups.items():
            v = t.loc[idx, "p_perm"].dropna()
            if len(v):
                t.loc[v.index, "q"] = multipletests(v,
                                                    method="fdr_bh")[1]
        t.to_csv(OUT / f"extconn_{nm}.csv", index=False)
        sig = t[t.p_perm < 0.05].sort_values("p_perm")
        print(f"\n=== extconn {nm}: nominal p<0.05 "
              f"({len(sig)}/{len(t)}) ===")
        print(sig.to_string(index=False) if len(sig) else "  none")


if __name__ == "__main__":
    f = OUT / "extconn_features.csv"
    df = pd.read_csv(f) if f.exists() else extract()
    analyse(df)
