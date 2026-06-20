"""
experiments/33_dimension_and_trajectory.py
============================================
Two studies focused on the adaptive CNN matched filter:

PART A — Per-dimension robustness (MF vs MF-CNN)
    Each physical dimension is perturbed on its own, held constant over
    the trajectory, while the others stay nominal:
      (1) skin permittivity  eps_r  in [8, 33]
      (2) skin depth         d      in [0.5, 5] mm
      (3) hover height       z      in [5, 20] mm
    The fixed MF (built at nominal eps/d and z=10 mm) is compared against
    the MF-CNN, which predicts the parameter and rebuilds its template.
    This isolates which dimension the CNN successfully tracks.

PART B — Trajectory testing under realistic perturbation (all methods)
    At a realistic operating point (combined perturbation level, with
    per-step height jitter), the estimated paths of MF, MUSIC,
    NF-Subspace, and MF-CNN are overlaid on the ground truth for each
    trajectory shape, with per-step error.

Outputs (results/figures/dim_traj/ and results/tables/):
  exp33_dimension_sweeps.png     3-panel MF vs MF-CNN per dimension
  exp33_trajectories.png         path overlays + per-step error, all methods
  exp33_dimension_sweeps.csv, exp33_trajectory_rmse.csv

Usage:
  python experiments/33_dimension_and_trajectory.py
  python experiments/33_dimension_and_trajectory.py --quick
  python experiments/33_dimension_and_trajectory.py --model mlp --ckpt checkpoints/param_net.pt
"""

import sys, os, csv, time, argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.ndimage import uniform_filter1d

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')

from config import SX, SY, EPSILON, RANDOM_SEED, TRAIN_SNR_DB
from core.array import build_array, build_coupling_matrix
from core.trajectory import screen_bounds
from core.finger import (
    simulate_extended, sigma_f_phys, a_x, a_y,
    beta_min, phi_max, k as k0, lam, de, N, dt, z_f0)
from baselines.matched_filter import ExtendedMatchedFilter
from baselines.music import ExtendedMUSIC
from baselines.mlp_matched_filter import (
    AdaptiveMatchedFilter, derive_finger_params, load_param_net)
from baselines.cnn_matched_filter import load_cnn_param_net

_NFSSN_ROOT = os.path.join(_ROOT, 'AI-Subspace-Methods')
if _NFSSN_ROOT not in sys.path:
    sys.path.insert(1, _NFSSN_ROOT)
import torch
from src.system_model import SystemModel, SystemModelParams
from src.signal_creation import Samples
from src.methods_pack.music import MUSIC as NFSSN_MUSIC

CKPT_DIR = os.path.join(_ROOT, 'checkpoints')
FIG_DIR  = os.path.join(_ROOT, 'results', 'figures', 'dim_traj')
TAB_DIR  = os.path.join(_ROOT, 'results', 'tables')
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)
np.random.seed(RANDOM_SEED)

LAM_M  = 3e8 / 28e9
DE_M   = LAM_M / 2
Z_NF_M = 0.015
EPS_SD_MAX, DEPTH_SD_MAX, Z_JITTER_MAX = 8.0, 1.5e-3, 6.0e-3
EPS_R_NOM, DEPTH_NOM = 17.5, 1.533e-3

Sx = 7
Sy = 7
S = Sx * Sy

plt.rcParams.update({'figure.dpi': 130, 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False})

ADAPT = 'MF-CNN'
ALL_METHODS = ['MF-refined', 'MUSIC', 'NF-Subspace', ADAPT]
COLORS = {'MF-refined': '#1d3557', 'MUSIC': '#e63946',
          'NF-Subspace': '#2a9d8f', ADAPT: '#9d4edd'}
MARKERS = {'MF-refined': 'o', ADAPT: 'D'}


def rmse_mm(p, t):
    return float(np.sqrt(np.mean(np.sum((p - t)**2, axis=1)))) * 1e3


# ── shapes ────────────────────────────────────────────────────────────────────
def screen_bounds_m():
    return (-(Sx-1)/2*DE_M, (Sx-1)/2*DE_M, -(Sy-1)/2*DE_M, (Sy-1)/2*DE_M)

def shape_linear(Np):
    xn, xx, yn, yx = screen_bounds_m(); t = np.linspace(0, 1, Np)
    return np.stack([(xn*0.8)+(xx*0.8-xn*0.8)*t, (yn*0.8)+(yx*0.8-yn*0.8)*t], 1)

def shape_sinusoidal(Np):
    xn, xx, yn, yx = screen_bounds_m(); t = np.linspace(0, 2*np.pi, Np)
    return np.stack([(xx*0.8)*np.sin(t), (yx*0.8)*np.sin(2*t)], 1)

def shape_random(Np, seed=42):
    rng = np.random.default_rng(seed); xn, xx, yn, yx = screen_bounds_m()
    step = DE_M*0.3
    dx = uniform_filter1d(rng.normal(0, step, Np), 10)
    dy = uniform_filter1d(rng.normal(0, step, Np), 10)
    x = np.cumsum(dx); x -= x.mean(); y = np.cumsum(dy); y -= y.mean()
    sc = min((xx*0.8)/(np.abs(x).max()+1e-9), (yx*0.8)/(np.abs(y).max()+1e-9))
    return np.stack([np.clip(x*sc, xn, xx), np.clip(y*sc, yn, yx)], 1)

def make_traj_3d(xy, z):
    return np.concatenate([xy, np.full((len(xy), 1), z)], axis=1)


# ── extended-model methods ────────────────────────────────────────────────────
array_pos = build_array(Sx, Sy, de)
C_mat     = build_coupling_matrix(array_pos, k0, EPSILON)
L_ap = (Sx - 1) * de
gp   = min(50, max(20, int(L_ap / max(z_f0*lam/(2*L_ap), 0.1e-3)) + 1))
W    = S // 2
mf = ExtendedMatchedFilter(array_pos, k0, sigma_f_phys, a_x, a_y,
                           beta_min, phi_max, C_mat, z_f0,
                           grid_points=gp, Sx=Sx, Sy=Sy)
music_ext = ExtendedMUSIC(array_pos, k0, sigma_f_phys, a_x, a_y,
                          beta_min, phi_max, C_mat, z_f0,
                          grid_points=gp, Sx=Sx, Sy=Sy, window=W, loading=0.05)

def run_mf(Y):
    pred = np.zeros((len(Y), 2))
    for t in range(len(Y)):
        sc = np.abs(mf.T_n.conj() @ Y[t])**2
        b = np.argmax(sc); bi, bj = b // gp, b % gp
        Sm = sc.reshape(gp, gp); xi, yi = mf.gx[bj], mf.gy[bi]
        if 1 <= bi < gp-1 and 1 <= bj < gp-1:
            dxd = 2*(2*Sm[bi,bj]-Sm[bi,bj-1]-Sm[bi,bj+1])
            dyd = 2*(2*Sm[bi,bj]-Sm[bi-1,bj]-Sm[bi+1,bj])
            if abs(dxd) > 1e-30:
                xi += np.clip((Sm[bi,bj+1]-Sm[bi,bj-1])/dxd, -0.5, 0.5)*(mf.gx[1]-mf.gx[0])
            if abs(dyd) > 1e-30:
                yi += np.clip((Sm[bi+1,bj]-Sm[bi-1,bj])/dyd, -0.5, 0.5)*(mf.gy[1]-mf.gy[0])
        pred[t] = [xi, yi]
    return pred

def run_music(Y):
    music_ext.reset_buffer()
    pred = np.zeros((len(Y), 2))
    for t in range(len(Y)):
        pred[t] = music_ext.estimate(Y[t])
    return pred


def signal_fixed(xy, eps_r, depth, z_height, snr_db, seed):
    """One physical condition, constant over the whole trajectory."""
    rng = np.random.default_rng(seed)
    beta, phi, sigf, _ = derive_finger_params(eps_r, d_finger=depth)
    traj = make_traj_3d(xy, z_height)
    Y0, _, _ = simulate_extended(traj, array_pos, k0, sigf, a_x, a_y,
                                 beta, phi, C_mat, 0.0)
    P = np.mean(np.abs(Y0)**2); sn2 = P / (10 ** (snr_db / 10))
    noise = (rng.standard_normal(Y0.shape) +
             1j*rng.standard_normal(Y0.shape)) * np.sqrt(sn2/2)
    return Y0 + noise


def signal_realistic(xy, level, snr_db, seed):
    """Combined perturbation with per-step height jitter (as exp 30/32)."""
    rng = np.random.default_rng(seed)
    eps_r = np.clip(EPS_R_NOM + rng.normal(0, level*EPS_SD_MAX), 6.0, 35.0)
    depth = np.clip(DEPTH_NOM + rng.normal(0, level*DEPTH_SD_MAX), 0.4e-3, 6e-3)
    sigma_z = level * Z_JITTER_MAX
    beta, phi, sigf, _ = derive_finger_params(eps_r, d_finger=depth)
    traj = make_traj_3d(xy, z_f0)
    if sigma_z > 0:
        traj[:, 2] = np.clip(z_f0 + rng.normal(0, sigma_z, len(traj)), 1e-3, None)
    Y0, _, _ = simulate_extended(traj, array_pos, k0, sigf, a_x, a_y,
                                 beta, phi, C_mat, 0.0)
    P = np.mean(np.abs(Y0)**2); sn2 = P / (10 ** (snr_db / 10))
    noise = (rng.standard_normal(Y0.shape) +
             1j*rng.standard_normal(Y0.shape)) * np.sqrt(sn2/2)
    return Y0 + noise, sigma_z


# ── NF-Subspace (for trajectory testing) ──────────────────────────────────────
def coord_to_theta_rho(p, z): return np.arctan2(p, z), np.sqrt(p**2+z**2)/LAM_M
def theta_rho_to_coord(th, r): return r*LAM_M*np.sin(th)

def build_nfssn_axis(N_ula, snr_db, T_snaps=100):
    params = SystemModelParams()
    for kk, vv in dict(N=N_ula, M=1, T=T_snaps, snr=snr_db, field_type='near',
                       signal_type='narrowband', signal_nature='non-coherent',
                       wavelength=1, doa_range=60, doa_resolution=0.5,
                       max_range_ratio_to_limit=0.9, range_resolution=0.5).items():
        params.set_parameter(kk, vv)
    sm = SystemModel(params)
    mus = NFSSN_MUSIC(sm, estimation_parameter='angle, range',
                      model_order_estimation='aic')
    sam = Samples(params)
    z_lam = Z_NF_M/LAM_M; x_max = (Sx-1)/2*DE_M
    rho_max = np.sqrt(x_max**2 + (Z_NF_M+Z_JITTER_MAX*3)**2)/LAM_M
    new_r = torch.arange(max(0.5, z_lam*0.5),
                         min(float(sm.fraunhofer*0.9), rho_max+5), 0.25,
                         dtype=torch.float64)
    mus.ranges_dict = new_r; mus.set_search_grid()
    mus.cell_size_range = max(1, int(new_r.shape[0]*0.15))
    if mus.cell_size_range % 2 == 0: mus.cell_size_range += 1
    return params, mus, sam

def estimate_axis(sam, mus, theta, rho, params):
    sam.set_labels(number_of_sources=1, angles=[float(np.degrees(theta))],
                   distances=[float(rho)])
    Y, _, _, _ = sam.samples_creation(source_number=1)
    cov = (Y @ Y.conj().T) / params.T
    res, _, _ = mus.forward(cov.unsqueeze(0).to(torch.complex128),
                            number_of_sources=1)
    return (float(res[0].squeeze().detach().cpu()),
            float(res[1].squeeze().detach().cpu()))

def run_nfssn(xy, sigma_z, snr_db, axes, seed=0):
    (px, mx, sx), (py, my, sy) = axes
    n = len(xy); pred = np.zeros((n, 2))
    rng = np.random.default_rng(seed + 7000)
    zs = (np.clip(Z_NF_M + rng.normal(0, sigma_z, n), 1e-3, None)
          if sigma_z > 0 else np.full(n, Z_NF_M))
    for t in range(n):
        np.random.seed(t); torch.manual_seed(t)
        x_t, y_t = xy[t]; z_t = zs[t]
        thx, rhx = coord_to_theta_rho(x_t, z_t)
        try: a, b = estimate_axis(sx, mx, thx, rhx, px); pred[t,0]=theta_rho_to_coord(a,b)
        except Exception: pred[t,0]=0.0
        thy, rhy = coord_to_theta_rho(y_t, z_t)
        try: a, b = estimate_axis(sy, my, thy, rhy, py); pred[t,1]=theta_rho_to_coord(a,b)
        except Exception: pred[t,1]=0.0
    return pred


def load_adaptive(model_kind, ckpt):
    net, cfg = (load_cnn_param_net(ckpt) if model_kind == 'cnn'
                else load_param_net(ckpt))
    amf = AdaptiveMatchedFilter(array_pos, k0, sigma_f_phys, a_x, a_y, C_mat,
                                net, grid_points=gp, Sx=Sx, Sy=Sy,
                                smooth_bp=15, refine=True)
    return amf, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--model', choices=['cnn', 'mlp'], default='cnn')
    ap.add_argument('--ckpt', type=str, default=None)
    args = ap.parse_args()

    ckpt = args.ckpt or os.path.join(
        CKPT_DIR, 'cnn_param_net.pt' if args.model == 'cnn' else 'param_net.pt')
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"Missing checkpoint {ckpt}")
    amf, cfg = load_adaptive(args.model, ckpt)
    print(f"  Adaptive model: {args.model} ({cfg})")

    npts   = 6 if args.quick else 9
    npaths = 2 if args.quick else 4
    SNR    = 25
    paths  = ([shape_linear(N), shape_sinusoidal(N)] +
              [shape_random(N, seed=s) for s in range(npaths - 2)])

    # ══════════════════════════════════════════════════════════════════════
    # PART A — per-dimension sweeps (MF vs MF-CNN)
    # ══════════════════════════════════════════════════════════════════════
    print("\n  [A] Per-dimension sweeps (MF vs MF-CNN)")
    EPS_VALS   = np.linspace(8.0, 33.0, npts)
    DEPTH_VALS = np.linspace(0.5e-3, 5.0e-3, npts)
    Z_VALS     = np.linspace(5e-3, 20e-3, npts)

    sweeps = {
        'permittivity': {'x': EPS_VALS, 'xlabel': r'$\varepsilon_r$',
                         'gen': lambda v, xy, sd: signal_fixed(xy, v, DEPTH_NOM, z_f0, SNR, sd)},
        'skin depth':   {'x': DEPTH_VALS*1e3, 'xlabel': 'skin depth [mm]',
                         'gen': lambda v, xy, sd: signal_fixed(xy, EPS_R_NOM, v, z_f0, SNR, sd)},
        'hover height': {'x': Z_VALS*1e3, 'xlabel': 'hover height [mm]',
                         'gen': lambda v, xy, sd: signal_fixed(xy, EPS_R_NOM, DEPTH_NOM, v, SNR, sd)},
    }
    raw_vals = {'permittivity': EPS_VALS, 'skin depth': DEPTH_VALS,
                'hover height': Z_VALS}

    A = {name: {'MF-refined': [], ADAPT: []} for name in sweeps}
    for name, spec in sweeps.items():
        for v in raw_vals[name]:
            rm, ra = [], []
            for i, xy in enumerate(paths):
                Y = spec['gen'](v, xy, 500 + i)
                rm.append(rmse_mm(run_mf(Y), xy))
                ra.append(rmse_mm(amf.locate_trajectory(Y)[0], xy))
            A[name]['MF-refined'].append(np.mean(rm))
            A[name][ADAPT].append(np.mean(ra))
        print(f"    {name:<14s} done")

    # figure A
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (name, spec) in zip(axes, sweeps.items()):
        x = spec['x']
        ax.plot(x, A[name]['MF-refined'], 'o-', color=COLORS['MF-refined'],
                lw=2, ms=6, label='MF-refined')
        ax.plot(x, A[name][ADAPT], 'D-', color=COLORS[ADAPT],
                lw=2, ms=6, label=ADAPT)
        ax.set_xlabel(spec['xlabel']); ax.set_title(name.capitalize(),
                                                    fontweight='bold')
        ax.grid(True, alpha=0.3)
        if name == 'permittivity':
            ax.set_ylabel('RMSE [mm]'); ax.legend(fontsize=9)
    fig.suptitle('Exp 33 — Per-dimension robustness: fixed MF vs MF-CNN '
                 f'(SNR={SNR} dB)', fontsize=12, fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'exp33_dimension_sweeps.png'),
                dpi=150, bbox_inches='tight'); plt.close()
    print("  Saved -> exp33_dimension_sweeps.png")

    with open(os.path.join(TAB_DIR, 'exp33_dimension_sweeps.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['dimension', 'value', 'MF_mm', 'MFCNN_mm'])
        for name, spec in sweeps.items():
            for i, xv in enumerate(spec['x']):
                w.writerow([name, f'{xv:.3f}',
                            f"{A[name]['MF-refined'][i]:.4f}",
                            f"{A[name][ADAPT][i]:.4f}"])

    # ══════════════════════════════════════════════════════════════════════
    # PART B — trajectory testing under realistic perturbation (all methods)
    # ══════════════════════════════════════════════════════════════════════
    LEVEL = 0.3
    print(f"\n  [B] Trajectory testing, all methods @ level={LEVEL}, SNR={SNR}")
    print("    building NF-Subspace axes ...")
    nf_axes = (build_nfssn_axis(Sx, SNR), build_nfssn_axis(Sy, SNR))

    TRAJ = {'linear': shape_linear(N), 'sinusoidal': shape_sinusoidal(N),
            'random': shape_random(N, seed=0)}
    traj_data = {}
    traj_rmse = {name: {} for name in TRAJ}
    for tname, xy in TRAJ.items():
        Y, sigma_z = signal_realistic(xy, LEVEL, SNR, seed=900)
        preds = {
            'MF-refined':  run_mf(Y),
            'MUSIC':       run_music(Y),
            ADAPT:         amf.locate_trajectory(Y)[0],
            'NF-Subspace': run_nfssn(xy, sigma_z, SNR, nf_axes, seed=900),
        }
        traj_data[tname] = {'gt': xy.copy(), 'preds': preds}
        for m in ALL_METHODS:
            traj_rmse[tname][m] = rmse_mm(preds[m], xy)
        print(f"    {tname:<11s} " +
              "  ".join(f"{m.split('-')[0][:5]}={traj_rmse[tname][m]:5.2f}"
                        for m in ALL_METHODS))

    bx = [v*1000 for v in screen_bounds(Sx, Sy, de)]
    fig = plt.figure(figsize=(15, 9))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.30, wspace=0.28)
    for col, tname in enumerate(TRAJ):
        d = traj_data[tname]; gt = d['gt']*1000; n = len(gt); t_ax = np.arange(n)
        ax0 = fig.add_subplot(gs[0, col])
        ax0.add_patch(plt.Rectangle((bx[0], bx[2]), bx[1]-bx[0], bx[3]-bx[2],
                      fill=True, facecolor='#f5f5f5', edgecolor='#999',
                      lw=1.0, ls='--', zorder=0))
        ax0.plot(gt[:, 0], gt[:, 1], '-', color='black', lw=2.2,
                 label='Ground truth', zorder=4)
        for m in ALL_METHODS:
            p = d['preds'][m]*1000
            ax0.plot(p[:, 0], p[:, 1], '--', color=COLORS[m], lw=1.3,
                     label=m, alpha=0.8, zorder=3)
        ax0.set_xlim(bx[0]*1.15, bx[1]*1.15); ax0.set_ylim(bx[2]*1.15, bx[3]*1.15)
        ax0.set_aspect('equal'); ax0.set_xlabel('x [mm]')
        ax0.set_title(tname.capitalize(), fontweight='bold')
        if col == 0: ax0.set_ylabel('y [mm]'); ax0.legend(fontsize=7, loc='upper left')
        ax0.grid(True, alpha=0.25)

        ax1 = fig.add_subplot(gs[1, col])
        for m in ALL_METHODS:
            p = d['preds'][m]*1000
            err = np.sqrt(np.sum((p - gt)**2, axis=1))
            ax1.plot(t_ax, err, '-', color=COLORS[m], lw=1.3,
                     label=f'{m} ({np.mean(err):.1f})', alpha=0.85)
        ax1.set_xlabel('Time step')
        if col == 0: ax1.set_ylabel('2D error [mm]')
        ax1.legend(fontsize=7); ax1.grid(True, alpha=0.25)
    fig.suptitle(f'Exp 33 — Trajectory tracking under realistic perturbation '
                 f'(level={LEVEL}, SNR={SNR} dB)', fontsize=12, fontweight='bold')
    fig.savefig(os.path.join(FIG_DIR, 'exp33_trajectories.png'),
                dpi=150, bbox_inches='tight'); plt.close()
    print("  Saved -> exp33_trajectories.png")

    with open(os.path.join(TAB_DIR, 'exp33_trajectory_rmse.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['trajectory'] + ALL_METHODS)
        for tname in TRAJ:
            w.writerow([tname] + [f'{traj_rmse[tname][m]:.4f}' for m in ALL_METHODS])
    print(f"  Saved CSVs -> {TAB_DIR}\nDone.")


if __name__ == '__main__':
    main()
