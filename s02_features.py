# -*- coding: utf-8 -*-
"""
s02_features.py — EEG biomarker panel per session x block x sleep stage.

Biomarker families follow Zaheer & Malik (2026) IEEE TAFFC Table I, restricted to
what a 13-channel montage without occipital electrodes can support:

  1 FREQUENCY   absolute + relative power in delta/theta/alpha/beta/gamma,
                per channel and per region; delta/beta and theta/beta ratios.
  2 ASYMMETRY   ln(right) - ln(left) per band for 6 homologous pairs
                (Fp1/Fp2, F3/F4, F7/F8, C3/C4, T3/T4, P3/P4).
  3 COMPLEXITY  ApEn, SampEn, PermEn, SpecEn, Higuchi FD, Katz FD, Lempel-Ziv.
  4 CONNECTIVITY  magnitude coherence AND imaginary coherence per band,
                summarised over region pairs + homologous interhemispheric pairs.

NOT computed (and why): all ERP components (no task, no per-pulse trigger log);
any occipital marker (no O1/O2); microstates (13 channels is marginal for a
stable 4-5 map solution -- deferred); FuzzyEn and MsEn (no validated
implementation available -- ApEn/SampEn and PermEn stand in for them).

Output: one row per session x block x stage, written to
        analysis/outputs/features_long.csv
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import mne
from scipy.signal import welch, csd

import antropy as ant

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis" / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------- config --
BANDS = {"delta": (0.5, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0),
         "beta": (13.0, 30.0), "gamma": (30.0, 45.0)}

REGIONS = {"PFC": ["Fp1", "Fp2"],
           "Frontal": ["F3", "F4", "F7", "F8"],
           "Central": ["C3", "C4"],
           "Midline": ["Cz"],
           "Temporal": ["T3", "T4"],
           "Parietal": ["P3", "P4"]}

PAIRS = [("Fp1", "Fp2"), ("F3", "F4"), ("F7", "F8"),
         ("C3", "C4"), ("T3", "T4"), ("P3", "P4")]

# region pairs the review names for connectivity
CONN_REGION_PAIRS = [("Frontal", "Frontal"), ("Frontal", "Parietal"),
                     ("Frontal", "Temporal"), ("Temporal", "Parietal"),
                     ("PFC", "Frontal"), ("PFC", "Parietal"),
                     ("Central", "Parietal")]

STAGES = {0: "W", 1: "REM", 2: "N1", 3: "N2", 4: "N3"}   # J pipeline codes:
# config.py SleepDetectionConfig.stage_mapping = {'UNK':-1,'W':0,'R':1,'N1':2,'N2':3,'N3':4}
# NOT the conventional 0..4 = W,N1,N2,N3,REM. Confirmed in IIT Codes/README.md,
# 04_SHARED/code/tvns/cohorts.py:40, and empirically: code 4 carries the highest
# delta (0.84 rel) and lowest beta (0.015), i.e. deep N3, while code 1 does not.

EPOCH_S = 4.0            # epoch length for spectra / complexity
MIN_MINUTES = 2.0        # a cell needs >= this many minutes of clean data
MAX_EPOCHS_COMPLEX = 40  # cap per cell for the O(n^2) entropy measures
RNG = np.random.default_rng(20261029)


# ------------------------------------------------------------- utilities --
def clean_epochs(raw, stage_code, block_name):
    """Return (n_epochs, n_ch, n_times) array of artefact-free epochs that lie
    wholly inside `block_name` and wholly within one sleep stage."""
    sf = raw.info["sfreq"]
    n_samp = int(EPOCH_S * sf)

    picks = mne.pick_types(raw.info, eeg=True)
    data = raw.get_data(picks=picks)
    data = data - data.mean(axis=0, keepdims=True)     # average reference
    ch_names = [raw.ch_names[i] for i in picks]

    sleep = raw.get_data(picks="sleep")[0]

    bad = np.zeros(data.shape[1], bool)
    block = np.zeros(data.shape[1], bool)
    for ann in raw.annotations:
        i0 = max(int(ann["onset"] * sf), 0)
        i1 = min(i0 + int(ann["duration"] * sf), data.shape[1])
        if ann["description"].startswith("BAD"):
            bad[i0:i1] = True
        elif ann["description"] == block_name:
            block[i0:i1] = True

    ok = block & ~bad & (sleep == stage_code)
    # contiguous full-length epochs only
    segs, n = [], data.shape[1]
    i = 0
    while i + n_samp <= n:
        if ok[i:i + n_samp].all():
            segs.append(data[:, i:i + n_samp])
            i += n_samp
        else:
            i += n_samp // 4
    if not segs:
        return np.empty((0, len(ch_names), n_samp)), ch_names
    return np.stack(segs), ch_names


def band_powers(ep, sf):
    """Mean PSD over epochs -> absolute and relative band power per channel."""
    freqs, psd = welch(ep, fs=sf, nperseg=ep.shape[-1], axis=-1)
    psd = psd.mean(axis=0)                                   # (n_ch, n_freq)
    total_m = (freqs >= 0.5) & (freqs <= 45.0)
    total = np.trapezoid(psd[:, total_m], freqs[total_m], axis=-1)
    out = {}
    for band, (lo, hi) in BANDS.items():
        m = (freqs >= lo) & (freqs < hi)
        p = np.trapezoid(psd[:, m], freqs[m], axis=-1)
        out[band] = p
        out[band + "_rel"] = p / np.where(total > 0, total, np.nan)
    return out, freqs, psd


def complexity(ep, sf):
    """Per-channel complexity, averaged over a capped epoch sample."""
    n = ep.shape[0]
    idx = RNG.choice(n, size=min(n, MAX_EPOCHS_COMPLEX), replace=False)
    sub = ep[idx]
    n_ch = ep.shape[1]
    acc = {k: np.zeros(n_ch) for k in
           ["ApEn", "SampEn", "PermEn", "SpecEn", "HFD", "KFD", "LZC"]}
    for e in sub:
        for c in range(n_ch):
            x = e[c]
            xs = (x - x.mean()) / (x.std() + 1e-20)
            acc["ApEn"][c] += ant.app_entropy(xs)
            acc["SampEn"][c] += ant.sample_entropy(xs)
            acc["PermEn"][c] += ant.perm_entropy(xs, normalize=True)
            acc["SpecEn"][c] += ant.spectral_entropy(xs, sf=sf, method="welch",
                                                     normalize=True)
            acc["HFD"][c] += ant.higuchi_fd(xs)
            acc["KFD"][c] += ant.katz_fd(xs)
            acc["LZC"][c] += ant.lziv_complexity(xs > np.median(xs),
                                                 normalize=True)
    return {k: v / len(sub) for k, v in acc.items()}


def connectivity(ep, sf, ch_names):
    """Magnitude and imaginary coherence for every channel pair, band-averaged.

    Imaginary coherence is reported alongside magnitude because with 13
    average-referenced channels, volume conduction inflates magnitude
    coherence; icoh is insensitive to zero-lag leakage.
    """
    n_ch = len(ch_names)
    nper = ep.shape[-1]
    # concatenate epochs along time so welch/csd average over them
    flat = ep.transpose(1, 0, 2).reshape(n_ch, -1)
    freqs, pxx = welch(flat, fs=sf, nperseg=nper, axis=-1)
    coh = {b: np.full((n_ch, n_ch), np.nan) for b in BANDS}
    icoh = {b: np.full((n_ch, n_ch), np.nan) for b in BANDS}
    for i in range(n_ch):
        for j in range(i + 1, n_ch):
            _, pxy = csd(flat[i], flat[j], fs=sf, nperseg=nper)
            denom = pxx[i] * pxx[j]
            with np.errstate(invalid="ignore", divide="ignore"):
                cxy = pxy / np.sqrt(np.where(denom > 0, denom, np.nan))
            for b, (lo, hi) in BANDS.items():
                m = (freqs >= lo) & (freqs < hi)
                coh[b][i, j] = coh[b][j, i] = np.nanmean(np.abs(cxy[m]))
                icoh[b][i, j] = icoh[b][j, i] = np.nanmean(np.abs(cxy[m].imag))
    return coh, icoh


def summarise(ch_names, powers, cx, coh, icoh):
    """Collapse per-channel arrays into the review's regional markers."""
    ix = {c: k for k, c in enumerate(ch_names)}
    row = {}

    def reg_mean(arr, chans):
        v = [arr[ix[c]] for c in chans if c in ix]
        return float(np.nanmean(v)) if v else np.nan

    # --- 1 frequency -------------------------------------------------------
    for band in list(BANDS) + [b + "_rel" for b in BANDS]:
        arr = powers[band]
        for reg, chans in REGIONS.items():
            row[f"pow_{band}_{reg}"] = reg_mean(arr, chans)
        for c in ch_names:
            row[f"pow_{band}_{c}"] = float(arr[ix[c]])
    for reg in REGIONS:
        d, t, b_ = (row[f"pow_delta_{reg}"], row[f"pow_theta_{reg}"],
                    row[f"pow_beta_{reg}"])
        row[f"ratio_delta_beta_{reg}"] = d / b_ if b_ else np.nan
        row[f"ratio_theta_beta_{reg}"] = t / b_ if b_ else np.nan

    # --- 2 asymmetry: ln(right) - ln(left); positive = right-dominant ------
    for band in BANDS:
        arr = powers[band]
        for left, right in PAIRS:
            if left in ix and right in ix:
                lp, rp = arr[ix[left]], arr[ix[right]]
                row[f"asym_{band}_{left}{right}"] = (
                    float(np.log(rp) - np.log(lp)) if lp > 0 and rp > 0 else np.nan)
        # frontal composite (F3/F4 + F7/F8 + Fp1/Fp2)
        vals = [row.get(f"asym_{band}_{l}{r}")
                for l, r in [("Fp1", "Fp2"), ("F3", "F4"), ("F7", "F8")]]
        vals = [v for v in vals if v is not None and np.isfinite(v)]
        row[f"asym_{band}_frontal_composite"] = float(np.mean(vals)) if vals else np.nan

    # --- 3 complexity ------------------------------------------------------
    for k, arr in cx.items():
        for reg, chans in REGIONS.items():
            row[f"cx_{k}_{reg}"] = reg_mean(arr, chans)
        row[f"cx_{k}_global"] = float(np.nanmean(arr))

    # --- 4 connectivity ----------------------------------------------------
    for tag, mat in (("coh", coh), ("icoh", icoh)):
        for band in BANDS:
            M = mat[band]
            for ra, rb in CONN_REGION_PAIRS:
                a = [ix[c] for c in REGIONS[ra] if c in ix]
                b = [ix[c] for c in REGIONS[rb] if c in ix]
                if not a or not b:
                    continue
                sub = M[np.ix_(a, b)]
                if ra == rb:
                    sub = sub[np.triu_indices(len(a), k=1)]
                row[f"{tag}_{band}_{ra}_{rb}"] = float(np.nanmean(sub))
            # homologous interhemispheric
            v = [M[ix[l], ix[r]] for l, r in PAIRS if l in ix and r in ix]
            row[f"{tag}_{band}_interhemispheric"] = float(np.nanmean(v))
            row[f"{tag}_{band}_global"] = float(
                np.nanmean(M[np.triu_indices(M.shape[0], k=1)]))
    return row


# ------------------------------------------------------------------ main --
def process(fif_path, session_id, arm):
    raw = mne.io.read_raw_fif(fif_path, preload=True, verbose="ERROR")
    sf = raw.info["sfreq"]
    blocks = sorted({a["description"] for a in raw.annotations
                     if not a["description"].startswith("BAD")})
    rows = []
    for block in blocks:
        for code, stage in STAGES.items():
            ep, ch_names = clean_epochs(raw, code, block)
            minutes = ep.shape[0] * EPOCH_S / 60.0
            if minutes < MIN_MINUTES:
                continue
            powers, _, _ = band_powers(ep, sf)
            cx = complexity(ep, sf)
            coh, icoh = connectivity(ep, sf, ch_names)
            row = {"session": session_id, "arm": arm, "block": block,
                   "stage": stage, "n_epochs": int(ep.shape[0]),
                   "minutes": round(minutes, 2)}
            row.update(summarise(ch_names, powers, cx, coh, icoh))
            rows.append(row)
    return rows


def main(limit=None):
    key = pd.read_excel(ROOT / "sessions_key.xlsx")
    if limit:
        key = key.head(limit)
    all_rows, t0 = [], time.time()
    for n, (_, r) in enumerate(key.iterrows(), 1):
        try:
            all_rows += process(ROOT / r.fif_path, r.session_id, r.arm)
        except Exception as exc:                        # keep going, log it
            print(f"  !! {r.session_id}: {type(exc).__name__}: {exc}", flush=True)
        if n % 10 == 0 or n == len(key):
            el = time.time() - t0
            print(f"  {n}/{len(key)} sessions, {len(all_rows)} cells, "
                  f"{el/60:.1f} min elapsed, ~{el/n*(len(key)-n)/60:.1f} min left",
                  flush=True)
    df = pd.DataFrame(all_rows)
    dest = OUT / ("features_long.csv" if not limit else "features_long_SMOKE.csv")
    df.to_csv(dest, index=False)
    print(f"wrote {dest}  shape={df.shape}")
    return df


if __name__ == "__main__":
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(lim)
