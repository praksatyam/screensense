"""
experiments/42_dimension_comparison.py
======================================
Per-dimension robustness for MF, MF-CNN, MUSIC, MT-CNN (NF-Subspace excluded:
it is blind to these parameters). Three separate graphs are saved, one per
swept dimension: permittivity, skin depth, hover height. Each point is a
mean +/- std over trials (shaded band).

Output (results/figures/compare/):
  exp42_permittivity.png, exp42_skindepth.png, exp42_hoverheight.png
  + results/tables/exp42_dimensions.csv

Usage:  python experiments/42_dimension_comparison.py [--quick]
"""
import os, csv, argparse
import numpy as np
import matplotlib.pyplot as plt
import comparison_lib as L
from core.finger import z_f0

FIG = os.path.join(L._ROOT, 'results', 'figures', 'compare')
TAB = os.path.join(L._ROOT, 'results', 'tables')
for d in (FIG, TAB): os.makedirs(d, exist_ok=True)
plt.rcParams.update({'figure.dpi': 130, 'font.size': 12,
                     'axes.spines.top': False, 'axes.spines.right': False})

DIM_METHODS = ['MF', 'MF-CNN', 'MUSIC', 'MT-CNN']     # NF-Subspace excluded


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--quick', action='store_true')
    args = ap.parse_args()
    n = L.N if not args.quick else 80
    K = 5 if not args.quick else 3
    npts = 9 if not args.quick else 5
    SNR = 25

    st = L.build_setup(7, 7, [27e9, 28e9, 29e9],
                       os.path.join(L.CKPT, 'multitone_cnn.pt'),
                       os.path.join(L.CKPT, 'cnn_param_net.pt'),
                       with_nf=False)
    avail = [m for m in DIM_METHODS if m != 'MF-CNN' or st['mfcnn'] is not None]

    sweeps = {
        'permittivity': dict(file='exp42_permittivity.png', xlabel=r'permittivity $\varepsilon_r$',
                             vals=np.linspace(8, 33, npts),
                             mk=lambda v: (v, L.D_NOM, z_f0), xs=lambda v: v),
        'skindepth':    dict(file='exp42_skindepth.png', xlabel='skin depth [mm]',
                             vals=np.linspace(0.5e-3, 5e-3, npts),
                             mk=lambda v: (L.EPS_NOM, v, z_f0), xs=lambda v: v*1e3),
        'hoverheight':  dict(file='exp42_hoverheight.png', xlabel='hover height [mm]',
                             vals=np.linspace(5e-3, 20e-3, npts),
                             mk=lambda v: (L.EPS_NOM, L.D_NOM, v), xs=lambda v: v*1e3),
    }

    rows = []                          # (dim, value, method, mean, std)
    for name, cfg in sweeps.items():
        print(f"\n  [{name}] methods: {avail}")
        mean = {m: [] for m in avail}; std = {m: [] for m in avail}
        xs = [cfg['xs'](v) for v in cfg['vals']]
        for v in cfg['vals']:
            eps, d, z = cfg['mk'](v)
            per = {m: [] for m in avail}
            for k in range(K):
                base = [L.traj_linear, L.traj_sin, L.traj_random][k % 3]
                tj = base(st, n) if base is not L.traj_random else base(st, n, k)
                tj = tj.copy(); tj[:, 2] = z
                gt = tj[:, :2]
                Ys = L.sim_cube(st, tj, eps, d, SNR, seed=3000 + 7*k)
                r = {'MF': L.rmse_mm(L.run_mf(st, Ys[st['ctr']]), gt),
                     'MUSIC': L.rmse_mm(L.run_music(st, Ys[st['ctr']]), gt),
                     'MT-CNN': L.rmse_mm(L.run_mtcnn(st, Ys), gt)}
                pm = L.run_mfcnn(st, Ys[st['ctr']])
                if pm is not None: r['MF-CNN'] = L.rmse_mm(pm, gt)
                for m in avail: per[m].append(r[m])
            for m in avail:
                mu, sd = float(np.mean(per[m])), float(np.std(per[m]))
                mean[m].append(mu); std[m].append(sd)
                rows.append((name, cfg['xs'](v), m, mu, sd))

        fig, ax = plt.subplots(figsize=(7.5, 5))
        for m in avail:
            mu, sd = np.array(mean[m]), np.array(std[m])
            ax.plot(xs, mu, color=L.COLORS[m], marker=L.MARK[m], lw=2.2, ms=6, label=m)
            ax.fill_between(xs, np.clip(mu-sd, 1e-3, None), mu+sd, color=L.COLORS[m], alpha=0.18)
        ax.set_xlabel(cfg['xlabel']); ax.set_ylabel('RMSE [mm]')
        ax.set_title(f'{name.capitalize()} robustness (SNR={SNR} dB)', fontweight='bold')
        ax.legend(fontsize=10); ax.grid(alpha=0.3); fig.tight_layout()
        fig.savefig(os.path.join(FIG, cfg['file']), dpi=150, bbox_inches='tight'); plt.close()
        print(f"    saved -> {cfg['file']}")

    with open(os.path.join(TAB, 'exp42_dimensions.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['dimension', 'value', 'method', 'mean_rmse', 'std_rmse'])
        for dim, val, m, mu, sd in rows:
            w.writerow([dim, f'{val:.3f}', m, f'{mu:.4f}', f'{sd:.4f}'])
    print(f"\n  Saved CSV -> {os.path.join(TAB, 'exp42_dimensions.csv')}")


if __name__ == '__main__':
    main()
