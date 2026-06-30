#!/usr/bin/env python
"""Injection-recovery (efficiency) plot for pycbc_multi_inspiral_fir.

Each injection has the same in-bank intrinsic parameters but a different distance
and coalescence time. The optimal SNR is proportional to 1/distance, so the
recovered coherent SNR should track 1/distance (calibrated to the loudest
recovered injection). This plot pairs each injection (by coalescence time) with
its nearest recovered FIR trigger and shows:

  - recovered coherent SNR vs expected SNR (1/distance, calibrated) -- should sit
    on y = x for found injections;
  - recovered coherent SNR vs distance (log-log) -- should follow a -1 slope.

Usage:
  plot_efficiency.py --fir fir.hdf --injection inj.hdf --out out.png
                     [--match-window 0.1] [--sample-rate 2048]
"""
import argparse
import numpy as np
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fir', required=True)
    ap.add_argument('--injection', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--match-window', type=float, default=0.2,
                    help='|t_trigger - t_injection| (s) to call it recovered')
    ap.add_argument('--sample-rate', type=float, default=2048.0)
    args = ap.parse_args()

    with h5py.File(args.injection, 'r') as f:
        inj_tc = f['tc'][:]
        inj_dist = f['distance'][:]

    with h5py.File(args.fir, 'r') as f:
        g = f['network']
        coh = g['coherent_snr'][:]
        rew = g['reweighted_snr'][:]
        # network time_index is in the first detector's frame; convert to GPS via
        # that detector's end_time_gc if present, else use H1 end_time.
        if 'end_time_gc' in g:
            t_trig = g['end_time_gc'][:]
        else:
            t_trig = f['H1']['end_time'][:]

    # Pair each injection to its nearest-in-time recovered trigger.
    exp_snr_cal = None
    rows = []
    for tc, dist in zip(inj_tc, inj_dist):
        if len(t_trig) == 0:
            rows.append((dist, np.nan, np.nan)); continue
        k = int(np.argmin(np.abs(t_trig - tc)))
        dt = abs(t_trig[k] - tc)
        found = dt < args.match_window
        rows.append((dist, coh[k] if found else np.nan,
                     rew[k] if found else np.nan))
    rows = np.array(rows)
    dist, rec_coh, rec_rew = rows[:, 0], rows[:, 1], rows[:, 2]
    found = np.isfinite(rec_coh)

    # Calibrate the expected 1/distance law to the loudest recovered injection.
    if found.any():
        i_loud = np.nanargmax(rec_coh)
        cal = rec_coh[i_loud] * dist[i_loud]   # SNR * distance = const
        exp_snr = cal / dist
    else:
        exp_snr = np.full_like(dist, np.nan)

    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    fig.suptitle('pycbc_multi_inspiral_fir injection recovery '
                 f'({found.sum()}/{len(dist)} found, window '
                 f'{args.match_window:g}s)', fontsize=12)

    # Panel 1: recovered vs expected SNR.
    a = ax[0]
    a.scatter(exp_snr[found], rec_coh[found], s=40, edgecolor='k',
              linewidth=0.4, zorder=3, label='recovered')
    if found.sum():
        lim = [0, np.nanmax([exp_snr[found].max(), rec_coh[found].max()]) * 1.08]
        a.plot(lim, lim, 'r--', lw=1, label='y = x')
        a.set_xlim(lim); a.set_ylim(lim)
    a.set_xlabel('expected SNR  (calibrated $\\propto 1/$distance)')
    a.set_ylabel('recovered coherent SNR')
    a.set_title('Recovered vs expected SNR')
    a.legend(loc='upper left'); a.grid(alpha=0.3)

    # Panel 2: recovered SNR vs distance (log-log, -1 slope expected).
    b = ax[1]
    b.loglog(dist[found], rec_coh[found], 'o', ms=7, mec='k', mew=0.4,
             label='recovered coherent SNR', zorder=3)
    if (~found).any():
        for d in dist[~found]:
            b.axvline(d, color='gray', ls=':', lw=0.6, alpha=0.5)
        b.plot([], [], color='gray', ls=':', label='missed injection')
    if found.sum():
        dd = np.array([dist[found].min(), dist[found].max()])
        b.loglog(dd, cal / dd, 'r--', lw=1, label='$\\propto 1/$distance')
    b.set_xlabel('injected distance [Mpc]')
    b.set_ylabel('recovered coherent SNR')
    b.set_title('Recovered SNR vs distance (expect $-1$ slope)')
    b.legend(loc='upper right'); b.grid(alpha=0.3, which='both')

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(args.out, dpi=120)
    print(f"wrote {args.out}")
    order = np.argsort(dist)
    for d, rc, rr in zip(dist[order], rec_coh[order], rec_rew[order]):
        tag = f"coh={rc:6.2f} rew={rr:6.2f}" if np.isfinite(rc) else "MISSED"
        print(f"  distance {d:7.1f} Mpc -> {tag}")


if __name__ == '__main__':
    main()
