"""
experiments/45_subspace_mechanism.py
====================================
Isolate the dominant cause of MUSIC's degradation with array size, using the same
ExtendedMUSIC estimator employed throughout the experiments.

Three mechanisms are confounded in the array-size sweep (exp 41):
  (1) rank deficiency      -- the covariance window W = S/2 < S,
  (2) window scaling       -- W grows with S, so each covariance spans a longer arc,
  (3) moving-source smear  -- a larger aperture resolves finer near-field cells, so a
                              moving finger crosses more of them within a window.

2x2 control:  {moving finger, static finger}  x  {W = S/2 (scales),  W = WFIX (fixed)}.

  * STATIC keeps the rank-deficient W=S/2 covariance but removes finger motion.
    If it stays flat across S, mechanisms (1)-(2) are NOT the cause.
  * MOVING, fixed W isolates the smear from the window growth.

Both conditions run ExtendedMUSIC through the same sliding-window procedure as
run_music (reset_buffer + per-snapshot estimate). MUSIC is single-tone (centre tone),
so no learned checkpoints are required.

Note on fidelity to Table (array size): the moving, W=S/2 cell here uses the same
estimator and procedure as exp 41, but scores only full-window estimates (the
buffer-fill transient is skipped). Absolute values therefore track exp 41 closely;
the cross-condition contrast -- the actual claim -- is independent of this choice.

Output:
  results/figures/compare/exp45_mechanism.png
  results/tables/exp45_mechanism.csv

Usage:
  python experiments/45_subspace_mechanism.py
  python experiments/45_subspace_mechanism.py --quick --wfix 16
  python experiments/45_subspace_mechanism.py --snr 30
"""
import os, csv, argparse
import numpy as np
import matplotlib.pyplot as plt
import comparison_lib as L

FIG = os.path.join(L._ROOT, 'results', 'figures', 'compare')
TAB = os.path.join(L._ROOT, 'results', 'tables')
for d in (FIG, TAB):
    os.makedirs(d, exist_ok=True)
plt.rcParams.update({'figure.dpi': 130, 'font.size': 12,
                     'axes.spines.top': False, 'axes.spines.right': False})


def rmse_mm(p, t):
    return float(np.sqrt(np.mean(np.sum((np.asarray(p) - np.asarray(t))**2, axis=-1)))) * 1e3


# ── geometry, estimator, signal ───────────────────────────────────────────────
def build_geom(Sx):
    array_pos = L.build_array(Sx, Sx, L.de)
    C_mat = L.build_coupling_matrix(array_pos, L.K0, L.EPSILON)   # centre-tone coupling
    L_ap = (Sx - 1) * L.de
    gp = min(50, max(20, int(L_ap / max(L.z_f0 * L.lam / (2 * L_ap), 0.1e-3)) + 1))
    return array_pos, C_mat, gp


def build_music(array_pos, C_mat, gp, Sx, W):
    return L.ExtendedMUSIC(array_pos, L.K0, L.sigma_f_phys, L.a_x, L.a_y,
                           L.beta_min, L.phi_max, C_mat, L.z_f0,
                           grid_points=gp, Sx=Sx, Sy=Sx, window=W, loading=0.05)


def make_traj(Sx, M):
    XM = (Sx - 1) / 2 * L.de
    t = np.linspace(0, 2 * np.pi, M)
    xy = np.stack([0.8 * XM * np.sin(t), 0.8 * XM * np.sin(2 * t)], 1)
    return np.concatenate([xy, np.full((M, 1), L.z_f0)], 1)


def sim_seq(array_pos, C_mat, tj, snr, rng):
    """Noiseless extended-model response for a trajectory, plus AWGN at `snr`."""
    Y0, _, _ = L.simulate_extended(tj, array_pos, L.K0, L.sigma_f_phys,
                                   L.a_x, L.a_y, L.beta_min, L.phi_max, C_mat, 0.0)
    P = np.mean(np.abs(Y0)**2)
    sn2 = P / (10 ** (snr / 10))
    noise = (rng.standard_normal(Y0.shape) +
             1j * rng.standard_normal(Y0.shape)) * np.sqrt(sn2 / 2)
    return Y0 + noise


# ── config evaluators (both drive ExtendedMUSIC via its buffer API) ───────────
def eval_moving(array_pos, C_mat, gp, Sx, W, tj, snr, trials, rng):
    M = len(tj)
    if W >= M:
        return np.nan
    errs = []
    for _ in range(trials):
        Y = sim_seq(array_pos, C_mat, tj, snr, rng)
        mu = build_music(array_pos, C_mat, gp, Sx, W)
        mu.reset_buffer()
        preds = np.array([mu.estimate(Y[t]) for t in range(M)])
        e = np.sum((preds[W:] - tj[W:, :2])**2, axis=1)     # full-window estimates only
        errs.append(e)
    return float(np.sqrt(np.mean(np.concatenate(errs)))) * 1e3


def eval_static(array_pos, C_mat, gp, Sx, W, positions, snr, trials, rng):
    """Finger held fixed for a full window W; same sliding-window estimator."""
    mu = build_music(array_pos, C_mat, gp, Sx, W)
    errs = []
    for p0 in positions:
        tj = np.tile([p0[0], p0[1], L.z_f0], (W, 1))         # W snapshots, no motion
        for _ in range(trials):
            Y = sim_seq(array_pos, C_mat, tj, snr, rng)
            mu.reset_buffer()
            est = None
            for y in Y:                                       # fill buffer to W
                est = mu.estimate(y)
            errs.append((est[0] - p0[0])**2 + (est[1] - p0[1])**2)
    return float(np.sqrt(np.mean(errs))) * 1e3


def d_eff(Sx, W, M):
    """Order-of-magnitude effective signal-subspace dimension within a window."""
    L_ap = (Sx - 1) * L.de
    extent = 0.8 * (Sx - 1) * L.de                            # x-extent of the path
    dL = (W / M) * extent                                     # finger travel per window
    dx = L.lam * L.z_f0 / L_ap                                 # near-field cross-range res.
    return dL / dx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--sizes', type=int, nargs='+', default=[5, 7, 10, 14])
    ap.add_argument('--snr', type=int, default=25)
    ap.add_argument('--wfix', type=int, default=16)
    args = ap.parse_args()

    M = 200 if not args.quick else 120
    trials = 4 if not args.quick else 2
    trials_static = 2                                          # static has low variance
    n_static = 16 if not args.quick else 10
    SNR, WFIX = args.snr, args.wfix

    configs = ['moving, W=S/2', 'static, W=S/2',
               f'moving, W={WFIX}', f'static, W={WFIX}']
    COL = {configs[0]: '#e63946', configs[1]: '#1d3557',
           configs[2]: '#f4a261', configs[3]: '#2a9d8f'}
    MK = {configs[0]: 'o', configs[1]: 's', configs[2]: '^', configs[3]: 'D'}

    res = {c: [] for c in configs}
    print("=" * 80)
    print(f"  Subspace mechanism isolation (ExtendedMUSIC, SNR={SNR} dB, M={M})")
    print(f"  {'size':>5}  {'W=S/2':>5}  {'D_eff':>6}  " +
          "  ".join(f"{c:>14}" for c in configs))
    print("=" * 80)

    for Sx in args.sizes:
        S = Sx * Sx
        Wfull = max(2, S // 2)
        array_pos, C_mat, gp = build_geom(Sx)
        tj = make_traj(Sx, M)
        positions = tj[np.linspace(0, M - 1, n_static).astype(int), :2]
        rng = np.random.default_rng(4500 + Sx)

        row = {
            configs[0]: eval_moving(array_pos, C_mat, gp, Sx, Wfull, tj, SNR, trials, rng),
            configs[1]: eval_static(array_pos, C_mat, gp, Sx, Wfull, positions, SNR, trials_static, rng),
            configs[2]: eval_moving(array_pos, C_mat, gp, Sx, WFIX, tj, SNR, trials, rng),
            configs[3]: eval_static(array_pos, C_mat, gp, Sx, WFIX, positions, SNR, trials_static, rng),
        }
        for c in configs:
            res[c].append((S, row[c]))
        print(f"  {Sx:>2}x{Sx:<2}  {Wfull:>5}  {d_eff(Sx, Wfull, M):>6.1f}  " +
              "  ".join(f"{row[c]:>14.2f}" for c in configs))

    # ── figure ────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for c in configs:
        xs = [p[0] for p in res[c]]
        ys = [p[1] for p in res[c]]
        ax.plot(xs, ys, color=COL[c], marker=MK[c], lw=2.2, ms=8, label=c)
    ax.set_xlabel('number of elements $S$')
    ax.set_ylabel('MUSIC RMSE [mm]')
    ax.set_title(f'Isolating MUSIC degradation with array size (SNR={SNR} dB)',
                 fontweight='bold')
    ax.legend(fontsize=10); ax.grid(alpha=0.3); fig.tight_layout()
    out = os.path.join(FIG, 'exp45_mechanism.png')
    fig.savefig(out, dpi=150, bbox_inches='tight'); plt.close()

    # ── CSV ─────────────────────────────────────────────────────────────────────
    with open(os.path.join(TAB, 'exp45_mechanism.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['config', 'number_of_elements', 'rmse_mm'])
        for c in configs:
            for S, v in res[c]:
                w.writerow([c, S, f'{v:.4f}'])

    # ── verdict ─────────────────────────────────────────────────────────────────
    def factor(c):
        ys = [p[1] for p in res[c] if np.isfinite(p[1])]
        return ys[-1] / max(ys[0], 1e-6) if len(ys) >= 2 else float('nan')

    print("\n  Degradation factor (largest / smallest array):")
    for c in configs:
        print(f"    {c:<16} x{factor(c):.2f}")
    print("\n  If the two STATIC factors are near 1 while the MOVING factors are large,")
    print("  finger motion within the covariance window is the dominant cause.")
    print(f"\n  Saved -> {out} and exp45_mechanism.csv")


if __name__ == '__main__':
    main()