"""
experiments/41_arraysize_comparison.py
======================================
RMSE vs array size (5, 7, 10, 14) for MF, MF-CNN, MUSIC, MT-CNN, NF-Subspace,
with a shaded std band. Per-size CNN checkpoints are required:
  MT-CNN : checkpoints/multitone_cnn_{S}x{S}.pt   (train_multitone_arraysizes.py)
  MF-CNN : checkpoints/cnn_param_net_{S}x{S}.pt    (your per-size param nets)
A size is skipped for a method whose checkpoint is missing.

Output:
  results/figures/compare/exp41_array.png
  results/tables/exp41_array.csv   (columns: method, number_of_elements,
                                     mean_rmse, std_rmse)

Usage:  python experiments/41_arraysize_comparison.py [--quick] [--sizes 5 7 10 14]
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
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--sizes', type=int, nargs='+', default=[5, 7, 10, 14])
    args = ap.parse_args()
    n = L.N if not args.quick else 80
    K = 6 if not args.quick else 3
    LEVEL, SNR = 0.5, 25

    rows = {}        # (method) -> list of (S, mean, std)
    sizes_seen = []
    for Sx in args.sizes:
        mt = os.path.join(L.CKPT, f'multitone_cnn_{Sx}x{Sx}.pt')
        mfc = os.path.join(L.CKPT, f'cnn_param_net_{Sx}x{Sx}.pt')
        if not os.path.exists(mt):
            print(f"  [{Sx}x{Sx}] missing {os.path.basename(mt)} -- skip"); continue
        st = L.build_setup(Sx, Sx, [27e9, 28e9, 29e9], mt, mfc)
        avail = ['MF', 'MUSIC', 'MT-CNN'] + (['MF-CNN'] if st['mfcnn'] else []) \
                + (['NF-Subspace'] if st['with_nf'] else [])
        per = {m: [] for m in avail}
        trajs = [L.traj_linear(st, n), L.traj_sin(st, n), L.traj_random(st, n, 0)]
        for k in range(K):
            rng = np.random.default_rng(2000 + 7*k)
            eps, d, sz = L.draw_pert(LEVEL, rng)
            tj = trajs[k % len(trajs)].copy()
            tj[:, 2] = np.clip(tj[:, 2] + rng.normal(0, sz, n), 1e-3, None)
            gt = tj[:, :2]
            Ys = L.sim_cube(st, tj, eps, d, SNR, seed=2000 + 7*k)
            r = L.run_all(st, Ys, gt, sz, SNR, seed=2000 + 7*k)
            for m in avail: per[m].append(r[m])
        for m in avail:
            rows.setdefault(m, []).append((Sx, float(np.mean(per[m])), float(np.std(per[m]))))
        sizes_seen.append(Sx)
        print(f"  [{Sx}x{Sx}] " + "  ".join(f"{m[:5]}={np.mean(per[m]):5.2f}" for m in avail))

    if not sizes_seen:
        print("No sizes evaluated (missing checkpoints)."); return

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for m, pts in rows.items():
        xs = [p[0] for p in pts]; mu = np.array([p[1] for p in pts]); sd = np.array([p[2] for p in pts])
        ax.plot(xs, mu, color=L.COLORS[m], marker=L.MARK[m], lw=2.2, ms=7, label=m)
        ax.fill_between(xs, np.clip(mu-sd, 1e-3, None), mu+sd, color=L.COLORS[m], alpha=0.18)
    ax.set_xlabel('number of elements per side ($S_x = S_y$)')
    ax.set_ylabel('RMSE [mm]'); ax.set_xticks(sizes_seen)
    ax.set_title(f'RMSE vs array size (level={LEVEL}, SNR={SNR} dB, mean $\\pm$ std)',
                 fontweight='bold')
    ax.legend(fontsize=10); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'exp41_array.png'), dpi=150, bbox_inches='tight'); plt.close()

    with open(os.path.join(TAB, 'exp41_array.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['method', 'number_of_elements', 'mean_rmse', 'std_rmse'])
        for m, pts in rows.items():
            for Sx, mu, sd in pts:
                w.writerow([m, Sx*Sx, f'{mu:.4f}', f'{sd:.4f}'])
    print(f"\n  Saved -> {os.path.join(FIG, 'exp41_array.png')} and exp41_array.csv")


if __name__ == '__main__':
    main()
