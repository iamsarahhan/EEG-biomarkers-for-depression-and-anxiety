# -*- coding: utf-8 -*-
"""
s112_spindle_sw_features.py — spindle and slow-wave morphology, the two
families the feature matrix never had.

The screen in s111 showed that conventional band power carries fewer
associations with symptom severity than chance, while the families that
do carry signal are network and aperiodic measures. Spindles and
slow-wave morphology were simply absent: the pipeline produced band
powers and a slow-oscillation count, but never the shape of the waves
or the properties of individual spindles. Two people can have identical
N3 delta power and quite different slow waves, and that difference is
what this extracts.

Detection reuses the rules already validated in this programme
the shared coupling pipeline, which reproduces the
original database at r = 0.98 for coupled ratio), so the new
morphology sits on the same events as the existing SO-spindle coupling
work rather than on a second, inconsistent detection:

  slow oscillations  0.16-1.25 Hz zero-phase Butterworth, negative-going
                     zero crossings bounding 0.8-3.0 s cycles, peak-to-
                     peak above the channel's 75th percentile
  spindles           12-16 Hz fast and 9-12 Hz slow, 200 ms RMS
                     envelope above the channel's 75th percentile,
                     duration 0.5-3.0 s

Everything is computed per session, block, stage and region, matching
the existing feature tables so the result merges straight into them.
A stage must contribute at least 2 minutes within the block, the same
floor the rest of the feature extraction uses.

Output  outputs/spindle_sw_features.csv
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "outputs"

SO_BAND = (0.16, 1.25)
FAST_SP = (12.0, 16.0)
SLOW_SP = (9.0, 12.0)
PCTL = 75
MIN_MIN = 2.0                      # minutes of a stage needed in a block
STAGE_CODE = {"N2": 3, "N3": 4}    # pipeline codes: W0 R1 N1-2 N2-3 N3-4
REGIONS = {"Frontal": ["F3", "F4"], "Central": ["C3", "C4"],
           "Parietal": ["P3", "P4"], "PFC": ["Fp1", "Fp2"]}


def bandpass(x, sf, lo, hi, order=3):
    sos = signal.butter(order, [lo / (sf / 2), hi / (sf / 2)],
                        btype="band", output="sos")
    return signal.sosfiltfilt(sos, np.asarray(x, float))


def slow_waves(x, sf):
    """Detected slow oscillations with their morphology.

    Returns one record per wave: peak-to-peak and the two peak
    amplitudes, the cycle duration and the duration of each phase, and
    the slopes into and out of the negative trough. Slopes are the
    quantity band power cannot see - two waves of equal amplitude can
    have very different transition rates.
    """
    xf = bandpass(x, sf, *SO_BAND)
    # negative-going zero crossings bound each candidate cycle
    sgn = np.sign(xf)
    zc = np.where((sgn[:-1] > 0) & (sgn[1:] <= 0))[0]
    if len(zc) < 2:
        return pd.DataFrame()
    cand = []
    for a, b in zip(zc[:-1], zc[1:]):
        dur = (b - a) / sf
        if not (0.8 <= dur <= 3.0):
            continue
        seg = xf[a:b]
        if len(seg) < 4:
            continue
        it = int(np.argmin(seg))
        ip = int(np.argmax(seg[it:])) + it if it < len(seg) - 1 else it
        neg, pos = seg[it], seg[ip]
        cand.append((a, b, it, ip, pos - neg, neg, pos, dur))
    if not cand:
        return pd.DataFrame()
    ptp = np.array([c[4] for c in cand])
    thr = np.percentile(ptp, PCTL)
    rows = []
    for (a, b, it, ip, p2p, neg, pos, dur) in cand:
        if p2p < thr:
            continue
        # the zero crossing inside the cycle separates the two phases
        seg = xf[a:b]
        up = np.where(seg[it:] >= 0)[0]
        negdur = (up[0] / sf) if len(up) else dur
        down_slope = abs(neg) / max(it / sf, 1e-6)
        up_slope = (pos - neg) / max((ip - it) / sf, 1e-6)
        rows.append(dict(ptp=p2p, neg_amp=neg, pos_amp=pos, dur=dur,
                         neg_dur=negdur, pos_dur=max(dur - negdur, 0),
                         down_slope=down_slope, up_slope=up_slope,
                         freq=1.0 / dur))
    return pd.DataFrame(rows)


def spindles(x, sf, band):
    """Detected spindles with amplitude, duration and in-event frequency."""
    xf = bandpass(x, sf, *band)
    env = pd.Series(np.abs(signal.hilbert(xf)) ** 2).rolling(
        int(0.2 * sf), center=True, min_periods=1).mean().values
    env = np.sqrt(env)
    thr = np.percentile(env, PCTL)
    above = env > thr
    if not above.any():
        return pd.DataFrame()
    edges = np.diff(above.astype(int))
    starts = list(np.where(edges == 1)[0] + 1)
    ends = list(np.where(edges == -1)[0] + 1)
    if above[0]:
        starts = [0] + starts
    if above[-1]:
        ends = ends + [len(above)]
    rows = []
    for s0, s1 in zip(starts, ends):
        dur = (s1 - s0) / sf
        if not (0.5 <= dur <= 3.0):
            continue
        seg = xf[s0:s1]
        amp = float(np.ptp(seg))
        # in-event frequency from zero crossings of the filtered signal
        sg = np.sign(seg)
        nz = np.sum((sg[:-1] > 0) & (sg[1:] <= 0))
        rows.append(dict(amp=amp, dur=dur,
                         freq=nz / dur if dur > 0 else np.nan,
                         peak_env=float(np.max(env[s0:s1]))))
    return pd.DataFrame(rows)


def main():
    import mne
    mne.set_log_level("ERROR")
    key = pd.read_excel(ROOT / "sessions_key.xlsx")
    rows, nfile = [], 0
    for _, r in key.iterrows():
        fp = ROOT / r.fif_path
        try:
            raw = mne.io.read_raw_fif(fp, preload=True, verbose="ERROR")
            sf = raw.info["sfreq"]
            sleep = raw.get_data(picks="sleep")[0].astype(int)
        except Exception:
            continue
        nfile += 1
        sess = Path(r.fif_path).stem.replace("_raw_fin", "")
        bad = np.zeros(raw.n_times, bool)
        for a in raw.annotations:
            if str(a["description"]).startswith("BAD"):
                bad[int(a["onset"] * sf):
                    int((a["onset"] + a["duration"]) * sf)] = True
        blocks = {a["description"]: (a["onset"], a["onset"] + a["duration"])
                  for a in raw.annotations
                  if a["description"] in ("baseline", "stimulation 1",
                                          "recovery 1")}
        for bname, (b0, b1) in blocks.items():
            i0, i1 = int(b0 * sf), int(b1 * sf)
            for sname, code in STAGE_CODE.items():
                m = np.zeros(raw.n_times, bool)
                m[i0:i1] = True
                m &= (sleep == code) & (~bad)
                mins = m.sum() / sf / 60.0
                if mins < MIN_MIN:
                    continue
                rec = dict(session=sess, block=bname, stage=sname,
                           minutes=round(mins, 2))
                for reg, chans in REGIONS.items():
                    picks = [c for c in chans if c in raw.ch_names]
                    if not picks:
                        continue
                    sw_all, fs_all, ss_all = [], [], []
                    for ch in picks:
                        x = raw.get_data(picks=[ch])[0][m]
                        if len(x) < sf * 60 * MIN_MIN * 0.9:
                            continue
                        sw_all.append(slow_waves(x, sf))
                        fs_all.append(spindles(x, sf, FAST_SP))
                        ss_all.append(spindles(x, sf, SLOW_SP))
                    if not sw_all:
                        continue
                    SW = pd.concat(sw_all, ignore_index=True)
                    FSp = pd.concat(fs_all, ignore_index=True)
                    SSp = pd.concat(ss_all, ignore_index=True)
                    nch = max(1, len(sw_all))
                    p = "%s_" % reg
                    if len(SW):
                        rec.update({
                            "sw_density_" + reg: len(SW) / nch / mins,
                            "sw_ptp_" + reg: SW.ptp.mean(),
                            "sw_negamp_" + reg: SW.neg_amp.mean(),
                            "sw_posamp_" + reg: SW.pos_amp.mean(),
                            "sw_dur_" + reg: SW.dur.mean(),
                            "sw_negdur_" + reg: SW.neg_dur.mean(),
                            "sw_posdur_" + reg: SW.pos_dur.mean(),
                            "sw_downslope_" + reg: SW.down_slope.mean(),
                            "sw_upslope_" + reg: SW.up_slope.mean(),
                            "sw_freq_" + reg: SW.freq.mean(),
                            "sw_ptp_sd_" + reg: SW.ptp.std(),
                        })
                    if len(FSp):
                        rec.update({
                            "spf_density_" + reg: len(FSp) / nch / mins,
                            "spf_amp_" + reg: FSp.amp.mean(),
                            "spf_dur_" + reg: FSp.dur.mean(),
                            "spf_freq_" + reg: FSp.freq.mean(),
                        })
                    if len(SSp):
                        rec.update({
                            "sps_density_" + reg: len(SSp) / nch / mins,
                            "sps_amp_" + reg: SSp.amp.mean(),
                            "sps_dur_" + reg: SSp.dur.mean(),
                        })
                rows.append(rec)
        if nfile % 40 == 0:
            print("   %d files, %d records" % (nfile, len(rows)), flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "spindle_sw_features.csv", index=False)
    feat = [c for c in T.columns
            if c not in ("session", "block", "stage", "minutes")]
    print("\nfiles read        : %d" % nfile)
    print("records           : %d" % len(T))
    print("new features      : %d" % len(feat))
    print("sessions          : %d" % T.session.nunique())
    print("by stage/block    :")
    print(T.groupby(["stage", "block"]).size().to_string())
    print("\nwrote spindle_sw_features.csv")


if __name__ == "__main__":
    main()
