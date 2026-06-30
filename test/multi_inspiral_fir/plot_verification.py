#!/usr/bin/env python
"""Diagnostic plots for the FIR-de-chirped coherent search + its signal-consistency
vetoes (pycbc_multi_inspiral_fir).

Given a FIR trigger file (ideally run with --newsnr-threshold 0 so the full
trigger distribution is present) and, optionally, the matching brute
pycbc_multi_inspiral file and the injection file, this produces a multi-panel
figure that lets you SEE the pipeline working:

  A. Recovery   -- FIR vs brute coherent SNR for matched triggers (should sit on
                   y = x to the FIR tap accuracy). Confirms the de-chirp engine.
  B. Veto       -- network reduced chi-square vs coherent SNR, the recovered
                   injection highlighted. A real chirp sits at reduced chi^2 < 1
                   (low), noise/saturation rings high -- the separation the veto
                   exploits.
  C. Reweight   -- reweighted (chi^2 + null) network SNR vs coherent SNR, coloured
                   by reduced chi-square, with the --newsnr-threshold line. Shows
                   high-chi^2 triggers pushed below the cut while the signal stays.
  D. Cutoff     -- surviving trigger count vs --newsnr-threshold, with the
                   injection's reweighted SNR marked. Shows the tunable knob and
                   that the signal survives well above where the background is cut.

Usage:
  plot_verification.py --fir fir.hdf [--brute brute.hdf] [--injection inj.hdf]
                       --out out.png [--ifo H1]
"""
import argparse
import numpy as np
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_network(path):
    with h5py.File(path, 'r') as f:
        g = f['network']
        d = {k: g[k][:] for k in ('coherent_snr', 'reweighted_snr',
                                  'my_network_chisq', 'time_index')
             if k in g}
        # Per-detector columns, linked to the network rows by event_id.
        d['ifos'] = {}
        for ifo in ('H1', 'L1', 'V1'):
            if ifo in f and f'{ifo}_event_id' in g:
                eid = g[f'{ifo}_event_id'][:]
                order = {int(e): j for j, e in enumerate(f[ifo]['event_id'][:])}
                rows = np.array([order[int(e)] for e in eid])
                d['ifos'][ifo] = {
                    'auto_chisq': f[ifo]['auto_chisq'][:][rows],
                    'auto_chisq_dof': f[ifo]['auto_chisq_dof'][:][rows],
                    'chisq': f[ifo]['chisq'][:][rows],
                    'snr': np.abs(f[ifo]['snr'][:][rows]),
                    'template_hash': f[ifo]['template_hash'][:][rows],
                    'time_index': f[ifo]['time_index'][:][rows],
                }
    return d


def find_injection(d, ifo):
    """Index of the recovered injection: simply the loudest coherent trigger
    (the directed-search injection is by far the loudest in these tests)."""
    return int(np.argmax(d['coherent_snr']))


def match_brute(fir, brute, ifo):
    """Pair FIR and brute triggers by (template_hash, rounded ifo time)."""
    if ifo not in fir['ifos'] or ifo not in brute['ifos']:
        return None, None
    def key(d):
        return list(zip(d['ifos'][ifo]['template_hash'].tolist(),
                        (d['ifos'][ifo]['time_index'] // 4).tolist()))
    kf, kb = key(fir), key(brute)
    bmap = {}
    for j, k in enumerate(kb):
        bmap.setdefault(k, j)
    fi, bi = [], []
    for j, k in enumerate(kf):
        if k in bmap:
            fi.append(j); bi.append(bmap[k])
    return np.array(fi, int), np.array(bi, int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fir', required=True)
    ap.add_argument('--brute')
    ap.add_argument('--injection')
    ap.add_argument('--ifo', default='H1')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    fir = load_network(args.fir)
    brute = load_network(args.brute) if args.brute else None
    ifo = args.ifo if args.ifo in fir['ifos'] else list(fir['ifos'])[0]

    coh = fir['coherent_snr']
    rew = fir['reweighted_snr']
    rchisq = np.real(fir['my_network_chisq'])  # network reduced chi-square
    inj = find_injection(fir, ifo)

    fig, ax = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle('pycbc_multi_inspiral_fir verification  '
                 f'(N={len(coh)} triggers, ifo={ifo})', fontsize=13)

    # --- A. Recovery: FIR vs brute coherent SNR --------------------------
    a = ax[0, 0]
    if brute is not None:
        fi, bi = match_brute(fir, brute, ifo)
        if fi is not None and len(fi):
            bc = brute['coherent_snr'][bi]; fc = coh[fi]
            a.scatter(bc, fc, s=22, alpha=0.7, edgecolor='k', linewidth=0.3)
            lim = [0, max(bc.max(), fc.max()) * 1.05]
            a.plot(lim, lim, 'r--', lw=1, label='y = x')
            worst = np.max(np.abs(fc - bc) / np.maximum(bc, 1e-6))
            a.set_xlim(lim); a.set_ylim(lim)
            a.set_title(f'A. Recovery: FIR vs brute coherent SNR\n'
                        f'{len(fi)} matched, max rel diff {worst*100:.2f}%')
            a.legend(loc='upper left')
        else:
            a.text(0.5, 0.5, 'no matched triggers', ha='center')
    else:
        a.text(0.5, 0.5, 'no brute file (--brute) for recovery panel',
               ha='center', va='center')
        a.set_title('A. Recovery: FIR vs brute coherent SNR')
    a.set_xlabel('brute coherent SNR'); a.set_ylabel('FIR coherent SNR')

    # --- B. Veto separation: reduced chi-square vs coherent SNR ----------
    b = ax[0, 1]
    b.scatter(coh, np.maximum(rchisq, 1e-3), s=22, alpha=0.6,
              edgecolor='k', linewidth=0.3, label='triggers')
    b.scatter([coh[inj]], [max(rchisq[inj], 1e-3)], s=160, marker='*',
              color='red', edgecolor='k', zorder=5,
              label=f'injection (coh={coh[inj]:.1f}, '
                    f'red.$\\chi^2$={rchisq[inj]:.2f})')
    b.axhline(1.0, color='gray', ls=':', lw=1, label='reduced $\\chi^2$ = 1')
    b.set_yscale('log')
    b.set_xlabel('coherent SNR'); b.set_ylabel('network reduced $\\chi^2$')
    b.set_title('B. Veto: signal (low $\\chi^2$) vs background (high $\\chi^2$)')
    b.legend(loc='best', fontsize=8)

    # --- C. Reweight: reweighted SNR vs coherent SNR ---------------------
    c = ax[1, 0]
    sc = c.scatter(coh, rew, c=np.log10(np.maximum(rchisq, 1e-3)), s=24,
                   cmap='viridis', edgecolor='k', linewidth=0.3)
    lim = [0, coh.max() * 1.05]
    c.plot(lim, lim, 'r--', lw=1, label='y = x (no down-weight)')
    c.scatter([coh[inj]], [rew[inj]], s=160, marker='*', color='red',
              edgecolor='k', zorder=5, label='injection')
    c.set_xlim(lim); c.set_ylim([0, max(rew.max(), coh[inj]) * 1.05])
    c.set_xlabel('coherent SNR'); c.set_ylabel('reweighted network SNR')
    c.set_title('C. Reweight by $\\chi^2$ + null')
    plt.colorbar(sc, ax=c, label='$\\log_{10}$ reduced $\\chi^2$')
    c.legend(loc='upper left', fontsize=8)

    # --- D. --newsnr-threshold sweep -------------------------------------
    d = ax[1, 1]
    thr = np.linspace(0, max(rew.max(), 1.0) * 1.02, 250)
    surviving = np.array([(rew > t).sum() for t in thr])
    d.plot(thr, surviving, lw=2)
    d.axvline(rew[inj], color='red', ls='--', lw=1.2,
              label=f'injection reweighted SNR = {rew[inj]:.1f}')
    # Background ceiling: loudest non-injection reweighted SNR.
    bg = np.delete(rew, inj)
    if len(bg):
        d.axvline(bg.max(), color='gray', ls=':', lw=1.2,
                  label=f'loudest background = {bg.max():.1f}')
    d.set_xlabel('--newsnr-threshold'); d.set_ylabel('surviving triggers')
    d.set_title('D. Tunable cutoff: surviving count vs threshold')
    d.set_yscale('symlog'); d.legend(loc='best', fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(args.out, dpi=120)
    print(f"wrote {args.out}")
    print(f"  injection: coherent SNR {coh[inj]:.3f}, reweighted {rew[inj]:.3f}, "
          f"network reduced chi^2 {rchisq[inj]:.3f}")
    if len(bg):
        print(f"  background: {len(bg)} triggers, loudest reweighted {bg.max():.3f}, "
              f"reduced chi^2 range [{np.delete(rchisq, inj).min():.2f}, "
              f"{np.delete(rchisq, inj).max():.2f}]")


if __name__ == '__main__':
    main()
