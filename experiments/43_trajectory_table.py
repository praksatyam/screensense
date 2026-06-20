"""
experiments/43_trajectory_table.py
==================================
Two deliverables from one run:

  (1) A TABLE of 2D-localisation RMSE (mean +/- std, mm) for every available
      method (MF, MF-CNN, MUSIC, MT-CNN, NF-Subspace), aggregated over several
      trajectory shapes (sinusoidal, linear, random) and a few noise trials.
      Emitted as printed summary, CSV, and a ready-to-paste LaTeX table.

  (2) A single SIMPLE figure showing tracking on the SINUSOIDAL trajectory only,
      for MT-CNN, MF-CNN and NF-Subspace (one small panel per method, ground
      truth in grey). Kept deliberately uncluttered for a paper column.

Fixed perturbation level and SNR (the "realistic" operating point). The table
uses many trajectories; the figure uses one sinusoidal path at full resolution.

Outputs:
  results/figures/trajectory/exp43_sinusoidal_tracking.png
  results/tables/exp43_trajectory_rmse.csv
  results/tables/exp43_trajectory_rmse.tex

Usage:
  python experiments/43_trajectory_table.py
  python experiments/43_trajectory_table.py --level 0.5 --snr 25 --trials 3
  python experiments/43_trajectory_table.py --quick
"""

import argparse, csv, os, sys, time
import numpy as np
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')

import comparison_lib as L

FIG = os.path.join(_ROOT, 'results', 'figures', 'trajectory')
TAB = os.path.join(_ROOT, 'results', 'tables')
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

plt.rcParams.update({'figure.dpi': 130, 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False})

# Methods shown in the tracking figure (in this order)
FIG_METHODS = ['MT-CNN', 'MF-CNN', 'NF-Subspace']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--level',   type=float, default=0.5)
    ap.add_argument('--snr',     type=int,   default=25)
    ap.add_argument('--trials',  type=int,   default=20)   # noise trials per path
    ap.add_argument('--randoms', type=int,   default=4)   # number of random paths
    ap.add_argument('--quick',   action='store_true')
    args = ap.parse_args()

    n       = 100 if not args.quick else 60
    trials  = args.trials  if not args.quick else 2
    randoms = args.randoms if not args.quick else 2
    LEVEL, SNR = args.level, args.snr

    st = L.build_setup(7, 7, [27e9, 28e9, 29e9],
                       os.path.join(L.CKPT, 'multitone_cnn.pt'),
                       os.path.join(L.CKPT, 'cnn_param_net.pt'))

    # ── trajectories for the TABLE (multiple shapes) ─────────────────────────
    trajs = [('sinusoidal', L.traj_sin(st, n)),
             ('linear',     L.traj_linear(st, n))]
    for i in range(randoms):
        trajs.append((f'random{i+1}', L.traj_random(st, n, seed=11 + i)))

    acc = {m: [] for m in L.METHODS}          # pooled RMSE per method

    print("=" * 72)
    print(f"  Trajectory RMSE table  (level={LEVEL}, SNR={SNR} dB, "
          f"{len(trajs)} paths x {trials} trials, N={n})")
    print("=" * 72)
    t0 = time.time()

    active = None
    for ti, (name, traj) in enumerate(trajs):
        gt = traj[:, :2]
        for k in range(trials):
            seed = 1000 + ti * 101 + k * 7
            eps, d, sz = L.draw_pert(LEVEL, np.random.default_rng(seed))
            Ys = L.sim_cube(st, traj, eps, d, SNR, seed)
            r = L.run_all(st, Ys, gt, sz, SNR, seed)
            for m, v in r.items():
                acc[m].append(v)
            if active is None:
                active = list(r.keys())
        present = [m for m in L.METHODS if acc[m]]
        means = {m: float(np.mean(acc[m])) for m in present}
        print(f"  {name:<12} " +
              "  ".join(f"{m.split('-')[0][:5]}={means[m]:5.2f}" for m in present))

    print(f"\n  Methods: {active}")
    print(f"  Compute: {time.time() - t0:.0f}s")

    # ── aggregate table ──────────────────────────────────────────────────────
    rows = []
    for m in L.METHODS:
        if acc[m]:
            v = np.array(acc[m])
            rows.append((m, float(v.mean()), float(v.std()), float(np.median(v))))

    print(f"\n  {'Method':<14}{'RMSE [mm]':>12}{'Std [mm]':>11}{'Median':>10}")
    print("  " + "-" * 46)
    for m, mu, sd, md in rows:
        print(f"  {m:<14}{mu:>12.2f}{sd:>11.2f}{md:>10.2f}")

    csv_path = os.path.join(TAB, 'exp43_trajectory_rmse.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'rmse_mm', 'std_mm', 'median_mm', 'n_runs'])
        for m, mu, sd, md in rows:
            w.writerow([m, f'{mu:.4f}', f'{sd:.4f}', f'{md:.4f}', len(acc[m])])
    print(f"\n  Saved -> {csv_path}")

    # LaTeX table (booktabs; swap \toprule/\midrule/\bottomrule for \hline if needed)
    tex_path = os.path.join(TAB, 'exp43_trajectory_rmse.tex')
    with open(tex_path, 'w') as f:
        f.write("\\begin{table}[t]\n  \\centering\n")
        f.write(f"  \\caption{{2D localisation RMSE over {len(trajs)} "
                f"trajectories at SNR~$={SNR}$\\,dB and perturbation "
                f"level~$={LEVEL}$ (mean $\\pm$ std).}}\n")
        f.write("  \\label{tab:trajectory_rmse}\n")
        f.write("  \\begin{tabular}{lcc}\n    \\toprule\n")
        f.write("    Method & RMSE [mm] & Std [mm] \\\\\n    \\midrule\n")
        for m, mu, sd, _ in rows:
            f.write(f"    {m} & {mu:.2f} & {sd:.2f} \\\\\n")
        f.write("    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")
    print(f"  Saved -> {tex_path}")

    # ── sinusoidal tracking figure (MT-CNN, MF-CNN, NF-Subspace) ─────────────
    traj = L.traj_sin(st, n)
    gt = traj[:, :2]
    seed = 4242
    eps, d, sz = L.draw_pert(LEVEL, np.random.default_rng(seed))
    Ys = L.sim_cube(st, traj, eps, d, SNR, seed)

    preds = {'MT-CNN': L.run_mtcnn(st, Ys)}
    pm = L.run_mfcnn(st, Ys[st['ctr']])
    if pm is not None:
        preds['MF-CNN'] = pm
    pn = L.run_nf(st, gt, sz, SNR, seed)        # full resolution for the figure
    if pn is not None:
        preds['NF-Subspace'] = pn

    order = [m for m in FIG_METHODS if m in preds]

    # common, equal limits so panels are directly comparable
    xs = np.concatenate([gt[:, 0]] + [preds[m][:, 0] for m in order]) * 1e3
    ys = np.concatenate([gt[:, 1]] + [preds[m][:, 1] for m in order]) * 1e3
    px = 0.08 * (xs.max() - xs.min() + 1e-9)
    py = 0.08 * (ys.max() - ys.min() + 1e-9)
    xlim = (xs.min() - px, xs.max() + px)
    ylim = (ys.min() - py, ys.max() + py)

    fig, axes = plt.subplots(1, len(order), figsize=(3.1 * len(order), 3.3))
    if len(order) == 1:
        axes = [axes]
    for ax, m in zip(axes, order):
        ax.plot(gt[:, 0] * 1e3, gt[:, 1] * 1e3, color='0.65', lw=2.6,
                label='Ground truth', zorder=1)
        p = preds[m]
        ax.plot(p[:, 0] * 1e3, p[:, 1] * 1e3, color=L.COLORS[m], lw=1.3,
                marker=L.MARK[m], ms=3.2, markevery=max(1, len(p) // 22),
                zorder=2)
        ax.set_title(m, color=L.COLORS[m], fontweight='bold', fontsize=11)
        ax.set_xlim(xlim); ax.set_ylim(ylim)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('x [mm]')
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel('y [mm]')

    # single grey legend entry; method = panel title colour
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=1, fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    out = os.path.join(FIG, 'exp43_sinusoidal_tracking.png')
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved -> {out}\nDone.")


if __name__ == '__main__':
    main()
