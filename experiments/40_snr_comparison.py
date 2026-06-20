"""
experiments/40_snr_comparison.py
================================
RMSE vs SNR for MF, MF-CNN, MUSIC, MT-CNN, NF-Subspace over
{-5,0,5,10,15,20,25,30} dB, with the standard deviation across trials drawn
as a shaded band around the mean.

Output: results/figures/compare/exp40_snr.png  (+ exp40_snr.csv)

Usage:  python experiments/40_snr_comparison.py [--quick]
"""
import os, csv, argparse
import numpy as np
import matplotlib.pyplot as plt
import comparison_lib as L

FIG = os.path.join(L._ROOT, 'results', 'figures', 'compare')
TAB = os.path.join(L._ROOT, 'results', 'tables')
for d in (FIG, TAB): os.makedirs(d, exist_ok=True)
plt.rcParams.update({'figure.dpi': 130, 'font.size': 12,
                     'axes.spines.top': False, 'axes.spines.right': False})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--quick', action='store_true')
    args = ap.parse_args()

    st = L.build_setup(7, 7, [27e9, 28e9, 29e9],
                       os.path.join(L.CKPT, 'multitone_cnn.pt'),
                       os.path.join(L.CKPT, 'cnn_param_net.pt'))
    SNRS = [-5, 0, 5, 10, 15, 20, 25, 30]
    n = L.N if not args.quick else 80
    K = 6 if not args.quick else 3              # trials per SNR (for mean +/- std)
    LEVEL = 0.5
    trajs = [L.traj_linear(st, n), L.traj_sin(st, n), L.traj_random(st, n, 0)]

    avail = ['MF', 'MUSIC', 'MT-CNN'] + (['MF-CNN'] if st['mfcnn'] else []) \
            + (['NF-Subspace'] if st['with_nf'] else [])
    mean = {m: [] for m in avail}; std = {m: [] for m in avail}

    print(f"  methods: {avail}\n  SNR sweep ({K} trials each)")
    for snr in SNRS:
        per = {m: [] for m in avail}
        for k in range(K):
            rng = np.random.default_rng(1000 + 7*k)
            eps, d, sz = L.draw_pert(LEVEL, rng)
            tj = trajs[k % len(trajs)].copy()
            tj[:, 2] = np.clip(tj[:, 2] + rng.normal(0, sz, n), 1e-3, None)
            gt = tj[:, :2]
            Ys = L.sim_cube(st, tj, eps, d, snr, seed=1000 + 7*k)
            r = L.run_all(st, Ys, gt, sz, snr, seed=1000 + 7*k)
            for m in avail: per[m].append(r[m])
        for m in avail:
            mean[m].append(float(np.mean(per[m]))); std[m].append(float(np.std(per[m])))
        print(f"    {snr:>3} dB  " + "  ".join(f"{m[:5]}={mean[m][-1]:5.2f}" for m in avail))

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for m in avail:
        mu, sd = np.array(mean[m]), np.array(std[m])
        ax.plot(SNRS, mu, color=L.COLORS[m], marker=L.MARK[m], lw=2.2, ms=6, label=m)
        ax.fill_between(SNRS, np.clip(mu-sd, 1e-3, None), mu+sd, color=L.COLORS[m], alpha=0.18)
    ax.set_yscale('log'); ax.set_xlabel('SNR [dB]'); ax.set_ylabel('RMSE [mm] (log)')
    ax.set_title(f'RMSE vs SNR (level={LEVEL}, mean $\\pm$ std over {K} trials)',
                 fontweight='bold')
    ax.legend(fontsize=10); ax.grid(alpha=0.3, which='both'); fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'exp40_snr.png'), dpi=150, bbox_inches='tight'); plt.close()

    with open(os.path.join(TAB, 'exp40_snr.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['method', 'snr_db', 'mean_rmse', 'std_rmse'])
        for m in avail:
            for i, s in enumerate(SNRS):
                w.writerow([m, s, f'{mean[m][i]:.4f}', f'{std[m][i]:.4f}'])
    print(f"\n  Saved -> {os.path.join(FIG, 'exp40_snr.png')} and exp40_snr.csv")

    # Figure with RMSE (no log scale) vs SNR for each method, with shaded bands for std deviation across trials
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for m in avail:
        mu, sd = np.array(mean[m]), np.array(std[m])
        ax.plot(SNRS, mu, color=L.COLORS[m], marker=L.MARK[m], lw=2.2, ms=6, label=m)
        ax.fill_between(SNRS, np.clip(mu-sd, 1e-3, None), mu+sd, color=L.COLORS[m], alpha=0.18)
    ax.set_xlabel('SNR [dB]'); ax.set_ylabel('RMSE [mm]')
    ax.set_title(f'RMSE vs SNR (level={LEVEL}, mean $\\pm$ std over {K} trials)', fontweight='bold')
    ax.legend(fontsize=10); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'exp40_snr_linear.png'), dpi=150, bbox_inches='tight'); plt.close()
    print(f"  Also saved linear-scale figure -> {os.path.join(FIG, 'exp40_snr_linear.png')}")


if __name__ == '__main__':
    main()
