"""
experiments/32_cnn_comparison.py
=================================
Compares four DEPLOYABLE methods (no oracle) under combined realistic
perturbation:

  MF-refined  : fixed nominal templates
  MUSIC       : fixed nominal templates
  NF-Subspace : point-source ULA, dual-axis (own ideal conditions)
  MF-Adaptive : ParamNet-adaptive templates  (default: CNN model)

The adaptive method is loaded from a checkpoint, so this script can
compare against any iteration of the parameter network — pass --model
{cnn,mlp} and --ckpt to swap. The combined-perturbation model and SNR
convention match experiment 30.

Studies:
  A  RMSE vs SNR        (fixed perturbation level)
  B  RMSE vs level      (fixed SNR)
  D  realistic point    (bar chart, mean +/- std)
  + robustness scorecard

Outputs (results/figures/cnn/ and results/tables/):
  exp32_rmse_vs_snr.png, exp32_rmse_vs_perturbation.png,
  exp32_realistic_bars.png, exp32_scorecard.png, exp32_*.csv

Usage:
  python experiments/32_cnn_comparison.py
  python experiments/32_cnn_comparison.py --quick
  python experiments/32_cnn_comparison.py --model mlp --ckpt checkpoints/param_net.pt
"""

import sys, os, csv, time, argparse
import numpy as np
import matplotlib.pyplot as plt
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
    AdaptiveMatchedFilter, derive_finger_params,
    load_param_net)
from baselines.cnn_matched_filter import load_cnn_param_net

# ── NF-SSN repo ───────────────────────────────────────────────────────────────
_NFSSN_ROOT = os.path.join(_ROOT, 'AI-Subspace-Methods')
if _NFSSN_ROOT not in sys.path:
    sys.path.insert(1, _NFSSN_ROOT)
import torch
from src.system_model import SystemModel, SystemModelParams
from src.signal_creation import Samples
from src.methods_pack.music import MUSIC as NFSSN_MUSIC

CKPT_DIR = os.path.join(_ROOT, 'checkpoints')
FIG_DIR  = os.path.join(_ROOT, 'results', 'figures', 'cnn')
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

ADAPT = 'MF-Adaptive'
METHODS = ['MF-refined', 'MUSIC', 'NF-Subspace', ADAPT]
COLORS  = {'MF-refined': '#1d3557', 'MUSIC': '#e63946',
           'NF-Subspace': '#2a9d8f', ADAPT: '#9d4edd'}
MARKERS = {'MF-refined': 'o', 'MUSIC': 's', 'NF-Subspace': '^', ADAPT: 'D'}


def rmse_mm(p, t):
    return float(np.sqrt(np.mean(np.sum((p - t)**2, axis=1)))) * 1e3


# ── Shapes ────────────────────────────────────────────────────────────────────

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


# ── Extended-model methods ────────────────────────────────────────────────────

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


def draw_params(level, rng):
    eps_r = np.clip(EPS_R_NOM + rng.normal(0, level*EPS_SD_MAX), 6.0, 35.0)
    depth = np.clip(DEPTH_NOM + rng.normal(0, level*DEPTH_SD_MAX), 0.4e-3, 6e-3)
    return float(eps_r), float(depth), level * Z_JITTER_MAX


def perturbed_signal(xy, eps_r, depth, sigma_z, snr_db, seed):
    rng = np.random.default_rng(seed)
    beta, phi, sigf, _ = derive_finger_params(eps_r, d_finger=depth)
    traj = make_traj_3d(xy, z_f0)
    if sigma_z > 0:
        traj[:, 2] = np.clip(z_f0 + rng.normal(0, sigma_z, len(traj)), 1e-3, None)
    Y0, _, _ = simulate_extended(traj, array_pos, k0, sigf, a_x, a_y,
                                 beta, phi, C_mat, 0.0)
    P = np.mean(np.abs(Y0)**2)
    sn2 = P / (10 ** (snr_db / 10))
    noise = (rng.standard_normal(Y0.shape) +
             1j*rng.standard_normal(Y0.shape)) * np.sqrt(sn2/2)
    return Y0 + noise


# ── NF-Subspace ───────────────────────────────────────────────────────────────

def coord_to_theta_rho(p, z): return np.arctan2(p, z), np.sqrt(p**2+z**2)/LAM_M
def theta_rho_to_coord(th, r): return r*LAM_M*np.sin(th)

def build_nfssn_axis(N_ula, snr_db, T_snaps=100):
    params = SystemModelParams()
    for kk, vv in dict(N=N_ula, M=1, T=T_snaps, snr=snr_db, field_type='near',
                       signal_type='narrowband', signal_nature='non-coherent',
                       wavelength=1, doa_range=60, doa_resolution=0.5,
                       max_range_ratio_to_limit=0.9, range_resolution=0.5).items():
        params.set_parameter(kk, vv)
    sm  = SystemModel(params)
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

_NF = {}
def get_nf(snr):
    key = round(float(snr), 3)
    if key not in _NF:
        _NF[key] = (build_nfssn_axis(Sx, snr), build_nfssn_axis(Sy, snr))
    return _NF[key]

def estimate_axis(sam, mus, theta, rho, params):
    sam.set_labels(number_of_sources=1, angles=[float(np.degrees(theta))],
                   distances=[float(rho)])
    Y, _, _, _ = sam.samples_creation(source_number=1)
    cov = (Y @ Y.conj().T) / params.T
    res, _, _ = mus.forward(cov.unsqueeze(0).to(torch.complex128),
                            number_of_sources=1)
    return (float(res[0].squeeze().detach().cpu()),
            float(res[1].squeeze().detach().cpu()))

def run_nfssn(xy, sigma_z, snr_db, seed=0):
    (px, mx, sx), (py, my, sy) = get_nf(snr_db)
    n = len(xy); pred = np.zeros((n, 2))
    rng = np.random.default_rng(seed + 7000)
    zs = (np.clip(Z_NF_M + rng.normal(0, sigma_z, n), 1e-3, None)
          if sigma_z > 0 else np.full(n, Z_NF_M))
    for t in range(n):
        np.random.seed(t); torch.manual_seed(t)
        x_t, y_t = xy[t]; z_t = zs[t]
        thx, rhx = coord_to_theta_rho(x_t, z_t)
        try: a, b = estimate_axis(sx, mx, thx, rhx, px); pred[t, 0] = theta_rho_to_coord(a, b)
        except Exception: pred[t, 0] = 0.0
        thy, rhy = coord_to_theta_rho(y_t, z_t)
        try: a, b = estimate_axis(sy, my, thy, rhy, py); pred[t, 1] = theta_rho_to_coord(a, b)
        except Exception: pred[t, 1] = 0.0
    return pred


# ── Adaptive method (loaded from checkpoint) ──────────────────────────────────

def load_adaptive(model_kind, ckpt):
    if model_kind == 'cnn':
        net, cfg = load_cnn_param_net(ckpt)
    else:
        net, cfg = load_param_net(ckpt)
    amf = AdaptiveMatchedFilter(array_pos, k0, sigma_f_phys, a_x, a_y, C_mat,
                                net, grid_points=gp, Sx=Sx, Sy=Sy,
                                smooth_bp=15, refine=True)
    return amf, cfg


# ── Master eval ───────────────────────────────────────────────────────────────

def eval_point(amf, xy, level, snr_db, seed):
    eps_r, depth, sigma_z = draw_params(level, np.random.default_rng(seed))
    Y = perturbed_signal(xy, eps_r, depth, sigma_z, snr_db, seed)
    return {
        'MF-refined':  rmse_mm(run_mf(Y), xy),
        'MUSIC':       rmse_mm(run_music(Y), xy),
        ADAPT:         rmse_mm(amf.locate_trajectory(Y)[0], xy),
        'NF-Subspace': rmse_mm(run_nfssn(xy, sigma_z, snr_db, seed), xy),
    }

def eval_op(amf, paths, level, snr_db, seed0=0):
    acc = {m: [] for m in METHODS}
    for i, xy in enumerate(paths):
        r = eval_point(amf, xy, level, snr_db, seed0 + i*17 + 1)
        for m in METHODS: acc[m].append(r[m])
    return ({m: float(np.mean(acc[m])) for m in METHODS},
            {m: float(np.std(acc[m])) for m in METHODS})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--model', choices=['cnn', 'mlp'], default='cnn')
    ap.add_argument('--ckpt', type=str, default=None)
    args = ap.parse_args()

    ckpt = args.ckpt or os.path.join(
        CKPT_DIR, 'cnn_param_net.pt' if args.model == 'cnn' else 'param_net.pt')
    if not os.path.exists(ckpt):
        raise FileNotFoundError(
            f"Missing checkpoint {ckpt}. Train it first "
            f"(train_cnn_mf.py for cnn).")
    print(f"  Loading {args.model.upper()} adaptive model from {ckpt}")
    amf, cfg = load_adaptive(args.model, ckpt)
    print(f"  Adaptive model ready (config={cfg})")

    if args.quick:
        SNR_LIST = [0, 10, 20, 30, 40]; LEVELS = [0.0, 0.5, 1.0]
        N_PATHS, N_BAR = 3, 6
    else:
        SNR_LIST = [0, 5, 10, 15, 20, 25, 30, 35, 40]
        LEVELS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]; N_PATHS, N_BAR = 5, 12
    FIXED_LVL, FIXED_SNR = 0.5, 25

    paths = ([shape_linear(N), shape_sinusoidal(N)] +
             [shape_random(N, seed=s) for s in range(N_PATHS - 2)])

    print("=" * 66)
    print(f"  Experiment 32 — MF / MUSIC / NF-Subspace / {ADAPT} ({args.model})")
    print("=" * 66)
    t0 = time.time()

    print(f"\n  [A] RMSE vs SNR (level={FIXED_LVL})")
    A_m = {m: [] for m in METHODS}; A_s = {m: [] for m in METHODS}
    for snr in SNR_LIST:
        mean, std = eval_op(amf, paths, FIXED_LVL, snr, 100)
        for m in METHODS: A_m[m].append(mean[m]); A_s[m].append(std[m])
        print(f"    SNR={snr:>3}  " + "  ".join(
            f"{m.split('-')[0][:5]}={mean[m]:5.2f}" for m in METHODS))

    print(f"\n  [B] RMSE vs level (SNR={FIXED_SNR})")
    B_m = {m: [] for m in METHODS}; B_s = {m: [] for m in METHODS}
    for lv in LEVELS:
        mean, std = eval_op(amf, paths, lv, FIXED_SNR, 200)
        for m in METHODS: B_m[m].append(mean[m]); B_s[m].append(std[m])
        print(f"    level={lv:.2f}  " + "  ".join(
            f"{m.split('-')[0][:5]}={mean[m]:5.2f}" for m in METHODS))

    print(f"\n  [D] Realistic point (SNR={FIXED_SNR-5}, level={FIXED_LVL})")
    bar_paths = ([shape_linear(N), shape_sinusoidal(N)] +
                 [shape_random(N, seed=100+s) for s in range(N_BAR-2)])
    D = {m: [] for m in METHODS}
    for i, xy in enumerate(bar_paths):
        r = eval_point(amf, xy, FIXED_LVL, FIXED_SNR-5, 400 + i*13)
        for m in METHODS: D[m].append(r[m])

    print(f"\n  Compute: {time.time()-t0:.0f}s")

    # ── CSVs ───────────────────────────────────────────────────────────────
    def save_sweep(fname, xname, xs, m, s):
        with open(os.path.join(TAB_DIR, fname), 'w', newline='') as f:
            w = csv.writer(f); head = [xname]
            for me in METHODS: head += [f'{me}_mean', f'{me}_std']
            w.writerow(head)
            for i, xv in enumerate(xs):
                row = [xv]
                for me in METHODS: row += [f'{m[me][i]:.4f}', f'{s[me][i]:.4f}']
                w.writerow(row)
    save_sweep('exp32_snr_sweep.csv', 'SNR_dB', SNR_LIST, A_m, A_s)
    save_sweep('exp32_perturbation_sweep.csv', 'level', LEVELS, B_m, B_s)
    with open(os.path.join(TAB_DIR, 'exp32_realistic.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['method', 'mean_mm', 'std_mm', 'median_mm'])
        for me in METHODS:
            v = np.array(D[me])
            w.writerow([me, f'{v.mean():.4f}', f'{v.std():.4f}', f'{np.median(v):.4f}'])
    print(f"  Saved CSVs -> {TAB_DIR}")

    # ── Figures ──────────────────────────────────────────────────────────────
    def band(ax, x, m, s, logy=False):
        for me in METHODS:
            mu = np.array(m[me]); sd = np.array(s[me])
            (ax.semilogy if logy else ax.plot)(x, mu, color=COLORS[me],
                marker=MARKERS[me], lw=2, ms=6, label=me)
            ax.fill_between(x, np.clip(mu-sd, 1e-3, None), mu+sd,
                            color=COLORS[me], alpha=0.15)

    fig, ax = plt.subplots(figsize=(9, 5))
    band(ax, SNR_LIST, A_m, A_s)
    ax.set_xlabel('SNR [dB]'); ax.set_ylabel('RMSE [mm]')
    ax.set_title(f'RMSE vs SNR (level={FIXED_LVL})', fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3); fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'exp32_rmse_vs_snr.png'),
                dpi=150, bbox_inches='tight'); plt.close()

    fig, ax = plt.subplots(figsize=(9, 5))
    band(ax, LEVELS, B_m, B_s)
    ax.set_xlabel('Perturbation level'); ax.set_ylabel('RMSE [mm]')
    ax.set_title(f'RMSE vs perturbation (SNR={FIXED_SNR} dB)', fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3); fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'exp32_rmse_vs_perturbation.png'),
                dpi=150, bbox_inches='tight'); plt.close()

    fig, ax = plt.subplots(figsize=(8, 5))
    means = [np.mean(D[m]) for m in METHODS]; stds = [np.std(D[m]) for m in METHODS]
    bars = ax.bar(range(len(METHODS)), means, yerr=stds, capsize=5,
                  color=[COLORS[m] for m in METHODS], alpha=0.85)
    for b, mu in zip(bars, means):
        ax.text(b.get_x()+b.get_width()/2, b.get_height(), f'{mu:.2f}',
                ha='center', va='bottom', fontsize=9)
    ax.set_xticks(range(len(METHODS)))
    ax.set_xticklabels(METHODS, rotation=12, ha='right')
    ax.set_ylabel('RMSE [mm]')
    ax.set_title(f'Realistic point (SNR={FIXED_SNR-5} dB, level={FIXED_LVL})',
                 fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y'); fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'exp32_realistic_bars.png'),
                dpi=150, bbox_inches='tight'); plt.close()
    print("  Saved figures -> exp32_*.png")

    # ── Scorecard ──────────────────────────────────────────────────────────
    acc = {m: A_m[m][-1] for m in METHODS}
    nd  = {m: A_m[m][0]/max(A_m[m][-1], 1e-6) for m in METHODS}
    pd_ = {m: B_m[m][-1]/max(B_m[m][0], 1e-6) for m in METHODS}
    print(f"\n{'='*66}\n  ROBUSTNESS SCORECARD ({args.model})\n{'='*66}")
    print(f"  {'Method':<14}{'Accuracy':>11}{'NoiseDeg':>11}{'ParamDeg':>11}{'Realistic':>12}")
    print("  " + "-"*60)
    for m in METHODS:
        print(f"  {m:<14}{acc[m]:>9.2f}mm{nd[m]:>10.2f}x{pd_[m]:>10.2f}x"
              f"{np.mean(D[m]):>10.2f}mm")
    print("\nDone.")


if __name__ == '__main__':
    main()
