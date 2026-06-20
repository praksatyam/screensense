"""
experiments/30_realistic_robustness.py
========================================
Real-world robustness study extending experiment 29.

All three physical parameters are perturbed SIMULTANEOUSLY, the way they
would drift in a real device:

  - skin permittivity ε_r   : varies per user/session (constant per gesture)
  - skin depth d_finger     : varies per user/session (constant per gesture)
  - finger height z         : per-step Gaussian jitter (tremor / hover)

A single scalar PERTURBATION LEVEL ∈ [0, 1] scales the spread of all three.
Level 0 = nominal (matches templates); level 1 = heavy mismatch.

Two stressors are studied independently and jointly:
  • SNR              (noise robustness)
  • perturbation level (physical-parameter robustness)

All four methods are compared:
  MF-refined  : fixed nominal templates (extended model)
  MUSIC       : fixed nominal templates (extended model)
  MF-NN       : ParamNet-adaptive templates (extended model)
  NF-Subspace : point-source ULA, dual-axis (own ideal conditions;
                invariant to ε/depth, sees height jitter + SNR)

SNR convention: noise is scaled to each signal's own noiseless power, so
the dB value is a true per-signal SNR.

Outputs (results/figures/realistic/ and results/tables/):
  exp30_rmse_vs_snr.png            RMSE vs SNR (4 methods, ±std band)
  exp30_rmse_vs_perturbation.png   RMSE vs perturbation level (±std band)
  exp30_heatmap.png                2×2 RMSE heatmaps (SNR × level) per method
  exp30_realistic_bars.png         bar chart at a realistic operating point
  exp30_robustness_scores.png      accuracy + noise/param robustness scores
  exp30_summary.png                multi-panel overview
  exp30_*.csv                      raw numbers for each study

Usage:
  python experiments/30_realistic_robustness.py
  python experiments/30_realistic_robustness.py --quick
"""

import sys, os, csv, time, argparse, warnings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.ndimage import uniform_filter1d

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')

from config import EPSILON, RANDOM_SEED, TRAIN_SNR_DB
from core.array import build_array, build_coupling_matrix, screen_bounds
from core.finger import (
    simulate_extended, sigma_f_phys, a_x, a_y,
    beta_min, phi_max, k as k0, lam, de, N, dt, z_f0)
from baselines.matched_filter import ExtendedMatchedFilter
from baselines.music import ExtendedMUSIC
from baselines.mlp_matched_filter import (
    AdaptiveMatchedFilter, derive_finger_params, load_param_net)

# ── NF-SSN repo ───────────────────────────────────────────────────────────────
_NFSSN_ROOT = os.path.join(_ROOT, 'AI-Subspace-Methods')
if _NFSSN_ROOT not in sys.path:
    sys.path.insert(1, _NFSSN_ROOT)
import torch
from src.system_model import SystemModel, SystemModelParams
from src.signal_creation import Samples
from src.methods_pack.music import MUSIC as NFSSN_MUSIC

CKPT_DIR = os.path.join(_ROOT, 'checkpoints')
FIG_DIR  = os.path.join(_ROOT, 'results', 'figures', 'realistic')
TAB_DIR  = os.path.join(_ROOT, 'results', 'tables')
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

np.random.seed(RANDOM_SEED)

LAM_M  = 3e8 / 28e9
DE_M   = LAM_M / 2
Z_NF_M = 0.015        # NF-SSN's own height (trajectory_eval conditions)

plt.rcParams.update({'figure.dpi': 130, 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False})

METHODS = ['MF-refined', 'MUSIC', 'NF-Subspace', 'MF-NN']
COLORS  = {'MF-refined': '#1d3557', 'MUSIC': '#e63946',
           'NF-Subspace': '#2a9d8f', 'MF-NN': '#7b2cbf'}
MARKERS = {'MF-refined': 'o', 'MUSIC': 's', 'NF-Subspace': '^', 'MF-NN': 'D'}

# ── Perturbation spreads at level = 1 ─────────────────────────────────────────
EPS_SD_MAX   = 8.0       # permittivity std
DEPTH_SD_MAX = 1.5e-3    # skin-depth std [m]
Z_JITTER_MAX = 6.0e-3    # height-jitter std [m]
EPS_R_NOM    = 17.5
DEPTH_NOM    = 1.533e-3

Sx = 7
Sy = 7 # array dimensions default (also used for NF-SSN axis construction)
S = Sx * Sy

def rmse_mm(p, t):
    return float(np.sqrt(np.mean(np.sum((p - t)**2, axis=1)))) * 1e3


# ══════════════════════════════════════════════════════════════════════════════
# Trajectory shapes (shared x,y; z attached per method)
# ══════════════════════════════════════════════════════════════════════════════

def screen_bounds_m():
    return screen_bounds(Sx, Sy, DE_M)

def shape_linear(Np):
    xn, xx, yn, yx = screen_bounds_m()
    t = np.linspace(0, 1, Np)
    return np.stack([(xn*0.8)+(xx*0.8-xn*0.8)*t,
                     (yn*0.8)+(yx*0.8-yn*0.8)*t], axis=1)

def shape_sinusoidal(Np):
    xn, xx, yn, yx = screen_bounds_m()
    t = np.linspace(0, 2*np.pi, Np)
    return np.stack([(xx*0.8)*np.sin(t), (yx*0.8)*np.sin(2*t)], axis=1)

def shape_random(Np, seed=42):
    rng = np.random.default_rng(seed)
    xn, xx, yn, yx = screen_bounds_m()
    step = DE_M*0.3
    dx = uniform_filter1d(rng.normal(0, step, Np), size=10)
    dy = uniform_filter1d(rng.normal(0, step, Np), size=10)
    x = np.cumsum(dx); x -= x.mean(); y = np.cumsum(dy); y -= y.mean()
    sc = min((xx*0.8)/(np.abs(x).max()+1e-9), (yx*0.8)/(np.abs(y).max()+1e-9))
    return np.stack([np.clip(x*sc, xn, xx), np.clip(y*sc, yn, yx)], axis=1)

def make_traj_3d(xy, z):
    return np.concatenate([xy, np.full((len(xy), 1), z)], axis=1)


# ══════════════════════════════════════════════════════════════════════════════
# Extended-model methods (MF, MUSIC, MF-NN)
# ══════════════════════════════════════════════════════════════════════════════

array_pos = build_array(Sx, Sy, de)
C_mat     = build_coupling_matrix(array_pos, k0, EPSILON)

L_ap = (Sx - 1) * de
d_R  = z_f0 * lam / (2 * L_ap)
gp   = min(50, max(20, int(L_ap / max(d_R, 0.1e-3)) + 1))
W    = S // 2

mf = ExtendedMatchedFilter(array_pos, k0, sigma_f_phys, a_x, a_y,
                           beta_min, phi_max, C_mat, z_f0,
                           grid_points=gp, Sx=Sx, Sy=Sy)
music_ext = ExtendedMUSIC(array_pos, k0, sigma_f_phys, a_x, a_y,
                          beta_min, phi_max, C_mat, z_f0,
                          grid_points=gp, Sx=Sx, Sy=Sy, window=W, loading=0.05)

# MF-NN (load ParamNet from experiment 28)
PARAM_CKPT = os.path.join(CKPT_DIR, 'param_net.pt')
if not os.path.exists(PARAM_CKPT):
    raise FileNotFoundError(
        f"Missing ParamNet checkpoint {PARAM_CKPT}\n"
        "Run experiments/28_adaptive_mf_robustness.py first.")
print("  Loading MF-NN ParamNet ...")
_net, _cfg = load_param_net(PARAM_CKPT, S=S)
mf_nn = AdaptiveMatchedFilter(array_pos, k0, sigma_f_phys, a_x, a_y, C_mat,
                              _net, grid_points=gp, Sx=Sx, Sy=Sy,
                              smooth_bp=15, refine=True)
print(f"  MF-NN ready (config={_cfg})")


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
    """Draw per-gesture (ε_r, skin depth) and per-step jitter std."""
    eps_r = np.clip(EPS_R_NOM + rng.normal(0, level*EPS_SD_MAX), 6.0, 35.0)
    depth = np.clip(DEPTH_NOM + rng.normal(0, level*DEPTH_SD_MAX),
                    0.4e-3, 6.0e-3)
    sigma_z = level * Z_JITTER_MAX
    return float(eps_r), float(depth), float(sigma_z)


def perturbed_signal(xy, eps_r, depth, sigma_z, snr_db, seed):
    """
    Build the extended-model signal with perturbed params and per-step
    height jitter. Noise scaled to the noiseless signal power → true SNR.
    """
    rng = np.random.default_rng(seed)
    beta, phi, sigf, _ = derive_finger_params(eps_r, d_finger=depth)
    traj = make_traj_3d(xy, z_f0)
    if sigma_z > 0:
        traj[:, 2] = np.clip(z_f0 + rng.normal(0, sigma_z, len(traj)),
                             1e-3, None)
    Y0, _, _ = simulate_extended(traj, array_pos, k0, sigf, a_x, a_y,
                                 beta, phi, C_mat, 0.0)
    P = np.mean(np.abs(Y0)**2)
    sn2 = P / (10 ** (snr_db / 10))
    noise = (rng.standard_normal(Y0.shape) +
             1j * rng.standard_normal(Y0.shape)) * np.sqrt(sn2 / 2)
    return Y0 + noise


# ══════════════════════════════════════════════════════════════════════════════
# NF-Subspace (own conditions; cached per SNR)
# ══════════════════════════════════════════════════════════════════════════════

def coord_to_theta_rho(p, z):
    return np.arctan2(p, z), np.sqrt(p**2 + z**2) / LAM_M

def theta_rho_to_coord(th, rho):
    return rho * LAM_M * np.sin(th)


def build_nfssn_axis(N_ula, snr_db, T_snaps=100):
    params = SystemModelParams()
    for kk, vv in dict(
        N=N_ula, M=1, T=T_snaps, snr=snr_db, field_type='near',
        signal_type='narrowband', signal_nature='non-coherent',
        wavelength=1, doa_range=60, doa_resolution=0.5,
        max_range_ratio_to_limit=0.9, range_resolution=0.5,
    ).items():
        params.set_parameter(kk, vv)
    sm  = SystemModel(params)
    mus = NFSSN_MUSIC(sm, estimation_parameter='angle, range',
                      model_order_estimation='aic')
    sam = Samples(params)
    z_lam   = Z_NF_M / LAM_M
    x_max   = (Sx - 1) / 2 * DE_M
    rho_max = np.sqrt(x_max**2 + (Z_NF_M + Z_JITTER_MAX*3)**2) / LAM_M
    new_r = torch.arange(max(0.5, z_lam*0.5),
                         min(float(sm.fraunhofer*0.9), rho_max+5),
                         0.25, dtype=torch.float64)
    mus.ranges_dict = new_r
    mus.set_search_grid()
    mus.cell_size_range = max(1, int(new_r.shape[0]*0.15))
    if mus.cell_size_range % 2 == 0:
        mus.cell_size_range += 1
    return params, mus, sam


_NF_CACHE = {}
def get_nf_axes(snr_db):
    key = round(float(snr_db), 3)
    if key not in _NF_CACHE:
        _NF_CACHE[key] = (build_nfssn_axis(Sx, snr_db),
                          build_nfssn_axis(Sy, snr_db))
    return _NF_CACHE[key]


def estimate_axis(sam, mus, theta, rho_lam, params):
    sam.set_labels(number_of_sources=1,
                   angles=[float(np.degrees(theta))],
                   distances=[float(rho_lam)])
    Y, _, _, _ = sam.samples_creation(source_number=1)
    cov = (Y @ Y.conj().T) / params.T
    res, _, _ = mus.forward(cov.unsqueeze(0).to(torch.complex128),
                            number_of_sources=1)
    return (float(res[0].squeeze().detach().cpu()),
            float(res[1].squeeze().detach().cpu()))


def run_nfssn(xy, sigma_z, snr_db, seed=0):
    (px, mx, sx), (py, my, sy) = get_nf_axes(snr_db)
    n = len(xy); pred = np.zeros((n, 2))
    rng = np.random.default_rng(seed + 7000)
    zs = (np.clip(Z_NF_M + rng.normal(0, sigma_z, n), 1e-3, None)
          if sigma_z > 0 else np.full(n, Z_NF_M))
    for t in range(n):
        np.random.seed(t); torch.manual_seed(t)
        x_t, y_t = xy[t]; z_t = zs[t]
        thx, rhx = coord_to_theta_rho(x_t, z_t)
        try:
            a, b = estimate_axis(sx, mx, thx, rhx, px)
            pred[t, 0] = theta_rho_to_coord(a, b)
        except Exception:
            pred[t, 0] = 0.0
        thy, rhy = coord_to_theta_rho(y_t, z_t)
        try:
            a, b = estimate_axis(sy, my, thy, rhy, py)
            pred[t, 1] = theta_rho_to_coord(a, b)
        except Exception:
            pred[t, 1] = 0.0
    return pred


# ══════════════════════════════════════════════════════════════════════════════
# Master evaluator
# ══════════════════════════════════════════════════════════════════════════════

def eval_point(xy, level, snr_db, seed):
    """All four methods on one perturbed realization. Returns dict of RMSE."""
    eps_r, depth, sigma_z = draw_params(level, np.random.default_rng(seed))
    Y = perturbed_signal(xy, eps_r, depth, sigma_z, snr_db, seed)
    out = {}
    out['MF-refined']  = rmse_mm(run_mf(Y), xy)
    out['MUSIC']       = rmse_mm(run_music(Y), xy)
    out['MF-NN']       = rmse_mm(mf_nn.locate_trajectory(Y)[0], xy)
    out['NF-Subspace'] = rmse_mm(run_nfssn(xy, sigma_z, snr_db, seed), xy)
    return out


def eval_operating_point(paths, level, snr_db, seed0=0):
    """Mean and std over a set of test paths at one (level, SNR)."""
    acc = {m: [] for m in METHODS}
    for i, xy in enumerate(paths):
        r = eval_point(xy, level, snr_db, seed0 + i * 17 + 1)
        for m in METHODS:
            acc[m].append(r[m])
    return ({m: float(np.mean(acc[m])) for m in METHODS},
            {m: float(np.std(acc[m]))  for m in METHODS})


# ══════════════════════════════════════════════════════════════════════════════
# Run studies
# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    args = ap.parse_args()

    if args.quick:
        SNR_LIST   = [0, 10, 20, 30, 40]
        LEVELS     = [0.0, 0.5, 1.0]
        HM_SNR     = [0, 20, 40]
        HM_LEVELS  = [0.0, 0.5, 1.0]
        N_PATHS    = 3
        N_BAR      = 6
        FIXED_LVL  = 0.5
    else:
        SNR_LIST   = [0, 5, 10, 15, 20, 25, 30, 35, 40]
        LEVELS     = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        HM_SNR     = [0, 10, 20, 30, 40]
        HM_LEVELS  = [0.0, 0.25, 0.5, 0.75, 1.0]
        N_PATHS    = 5
        N_BAR      = 12
        FIXED_LVL  = 0.5

    FIXED_SNR = 25

    paths = ([shape_linear(N), shape_sinusoidal(N)] +
             [shape_random(N, seed=s) for s in range(N_PATHS - 2)])

    print("=" * 68)
    print("  Experiment 30 — Realistic Combined-Perturbation Robustness")
    print(f"  Perturbing ε_r, skin depth, and height together (level 0–1)")
    print(f"  Methods: {METHODS}")
    print("=" * 68)
    t_start = time.time()

    # ── Study A: RMSE vs SNR at fixed moderate perturbation ────────────────
    print(f"\n  [A] RMSE vs SNR  (perturbation level = {FIXED_LVL})")
    A_mean = {m: [] for m in METHODS}; A_std = {m: [] for m in METHODS}
    for snr in SNR_LIST:
        mean, std = eval_operating_point(paths, FIXED_LVL, snr, seed0=100)
        for m in METHODS:
            A_mean[m].append(mean[m]); A_std[m].append(std[m])
        print(f"    SNR={snr:>3} dB  " +
              "  ".join(f"{m.split('-')[0][:5]}={mean[m]:5.2f}" for m in METHODS))

    # ── Study B: RMSE vs perturbation level at fixed SNR ───────────────────
    print(f"\n  [B] RMSE vs perturbation level  (SNR = {FIXED_SNR} dB)")
    B_mean = {m: [] for m in METHODS}; B_std = {m: [] for m in METHODS}
    for lv in LEVELS:
        mean, std = eval_operating_point(paths, lv, FIXED_SNR, seed0=200)
        for m in METHODS:
            B_mean[m].append(mean[m]); B_std[m].append(std[m])
        print(f"    level={lv:.2f}  " +
              "  ".join(f"{m.split('-')[0][:5]}={mean[m]:5.2f}" for m in METHODS))

    # ── Study C: heatmap SNR × level ───────────────────────────────────────
    print(f"\n  [C] Heatmap  ({len(HM_SNR)} SNR × {len(HM_LEVELS)} levels)")
    HM = {m: np.zeros((len(HM_LEVELS), len(HM_SNR))) for m in METHODS}
    hm_paths = paths[:max(2, N_PATHS - 2)]
    for i, lv in enumerate(HM_LEVELS):
        for j, snr in enumerate(HM_SNR):
            mean, _ = eval_operating_point(hm_paths, lv, snr, seed0=300)
            for m in METHODS:
                HM[m][i, j] = mean[m]
        print(f"    level={lv:.2f} done")

    # ── Study D: realistic operating point (distribution) ──────────────────
    print(f"\n  [D] Realistic point  (SNR={FIXED_SNR-5}, level={FIXED_LVL}, "
          f"{N_BAR} draws)")
    bar_paths = ([shape_linear(N), shape_sinusoidal(N)] +
                 [shape_random(N, seed=100 + s) for s in range(N_BAR - 2)])
    D_vals = {m: [] for m in METHODS}
    for i, xy in enumerate(bar_paths):
        r = eval_point(xy, FIXED_LVL, FIXED_SNR - 5, 400 + i * 13)
        for m in METHODS:
            D_vals[m].append(r[m])

    print(f"\n  Total compute: {time.time()-t_start:.0f}s")

    # ══════════════════════════════════════════════════════════════════════
    # Save CSVs
    # ══════════════════════════════════════════════════════════════════════

    def save_sweep_csv(fname, xname, xvals, mean, std):
        with open(os.path.join(TAB_DIR, fname), 'w', newline='') as f:
            w = csv.writer(f)
            head = [xname]
            for m in METHODS:
                head += [f'{m}_mean', f'{m}_std']
            w.writerow(head)
            for i, xv in enumerate(xvals):
                row = [xv]
                for m in METHODS:
                    row += [f'{mean[m][i]:.4f}', f'{std[m][i]:.4f}']
                w.writerow(row)

    save_sweep_csv('exp30_snr_sweep.csv', 'SNR_dB', SNR_LIST, A_mean, A_std)
    save_sweep_csv('exp30_perturbation_sweep.csv', 'level', LEVELS, B_mean, B_std)

    with open(os.path.join(TAB_DIR, 'exp30_heatmap.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'level', 'SNR_dB', 'rmse_mm'])
        for m in METHODS:
            for i, lv in enumerate(HM_LEVELS):
                for j, snr in enumerate(HM_SNR):
                    w.writerow([m, lv, snr, f'{HM[m][i, j]:.4f}'])

    with open(os.path.join(TAB_DIR, 'exp30_realistic.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'mean_mm', 'std_mm', 'median_mm', 'p90_mm'])
        for m in METHODS:
            v = np.array(D_vals[m])
            w.writerow([m, f'{v.mean():.4f}', f'{v.std():.4f}',
                        f'{np.median(v):.4f}', f'{np.percentile(v,90):.4f}'])
    print(f"  Saved 4 CSVs → {TAB_DIR}")

    # ══════════════════════════════════════════════════════════════════════
    # Figures
    # ══════════════════════════════════════════════════════════════════════

    def line_with_band(ax, x, mean, std, logy=False):
        for m in METHODS:
            mu = np.array(mean[m]); sd = np.array(std[m])
            plot = ax.semilogy if logy else ax.plot
            plot(x, mu, color=COLORS[m], marker=MARKERS[m], lw=2, ms=6, label=m)
            ax.fill_between(x, np.clip(mu-sd, 1e-3, None), mu+sd,
                            color=COLORS[m], alpha=0.15)

    # Fig 1 — RMSE vs SNR
    fig, ax = plt.subplots(figsize=(9, 5))
    line_with_band(ax, SNR_LIST, A_mean, A_std)
    ax.set_xlabel('SNR [dB]'); ax.set_ylabel('RMSE [mm]')
    ax.set_title(f'RMSE vs SNR under combined perturbation '
                 f'(level={FIXED_LVL})', fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'exp30_rmse_vs_snr.png'),
                dpi=150, bbox_inches='tight'); plt.close()
    print("  Saved → exp30_rmse_vs_snr.png")

    # Fig 2 — RMSE vs perturbation level
    fig, ax = plt.subplots(figsize=(9, 5))
    line_with_band(ax, LEVELS, B_mean, B_std)
    ax.set_xlabel('Perturbation level'); ax.set_ylabel('RMSE [mm]')
    ax.set_title(f'RMSE vs physical-parameter perturbation '
                 f'(SNR={FIXED_SNR} dB)', fontweight='bold')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'exp30_rmse_vs_perturbation.png'),
                dpi=150, bbox_inches='tight'); plt.close()
    print("  Saved → exp30_rmse_vs_perturbation.png")

    # Fig 3 — heatmaps (2×2, one per method, shared color scale)
    vmax = np.percentile(np.concatenate([HM[m].ravel() for m in METHODS]), 95)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, m in zip(axes.ravel(), METHODS):
        im = ax.imshow(HM[m], origin='lower', aspect='auto', cmap='inferno',
                       vmin=0, vmax=vmax,
                       extent=[HM_SNR[0], HM_SNR[-1], HM_LEVELS[0], HM_LEVELS[-1]])
        ax.set_title(m, fontweight='bold', color=COLORS[m])
        ax.set_xlabel('SNR [dB]'); ax.set_ylabel('Perturbation level')
        for i, lv in enumerate(HM_LEVELS):
            for j, snr in enumerate(HM_SNR):
                ax.text(snr, lv, f'{HM[m][i,j]:.1f}', ha='center', va='center',
                        fontsize=7,
                        color='white' if HM[m][i,j] < vmax*0.6 else 'black')
        plt.colorbar(im, ax=ax, label='RMSE [mm]')
    fig.suptitle('Exp 30 — RMSE heatmap: SNR × perturbation level',
                 fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'exp30_heatmap.png'),
                dpi=150, bbox_inches='tight'); plt.close()
    print("  Saved → exp30_heatmap.png")

    # Fig 4 — realistic operating-point bar chart (mean ± std)
    fig, ax = plt.subplots(figsize=(8, 5))
    means = [np.mean(D_vals[m]) for m in METHODS]
    stds  = [np.std(D_vals[m])  for m in METHODS]
    bars = ax.bar(range(len(METHODS)), means, yerr=stds, capsize=5,
                  color=[COLORS[m] for m in METHODS], alpha=0.85)
    for b, mu in zip(bars, means):
        ax.text(b.get_x()+b.get_width()/2, b.get_height(),
                f'{mu:.2f}', ha='center', va='bottom', fontsize=9)
    ax.set_xticks(range(len(METHODS)))
    ax.set_xticklabels(METHODS, rotation=12, ha='right')
    ax.set_ylabel('RMSE [mm]')
    ax.set_title(f'Realistic operating point '
                 f'(SNR={FIXED_SNR-5} dB, level={FIXED_LVL})\n'
                 f'mean ± std over {N_BAR} random draws', fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'exp30_realistic_bars.png'),
                dpi=150, bbox_inches='tight'); plt.close()
    print("  Saved → exp30_realistic_bars.png")

    # Fig 5 — robustness scores
    # accuracy: RMSE at best (level 0, max SNR);
    # noise robustness: RMSE(min SNR)/RMSE(max SNR) at level FIXED_LVL;
    # param robustness: RMSE(level 1)/RMSE(level 0) at SNR FIXED_SNR.
    acc = {m: A_mean[m][-1] for m in METHODS}   # max SNR, level FIXED_LVL
    noise_rob = {m: A_mean[m][0] / max(A_mean[m][-1], 1e-6) for m in METHODS}
    param_rob = {m: B_mean[m][-1] / max(B_mean[m][0], 1e-6) for m in METHODS}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (data, ttl, ylab) in zip(axes, [
        (acc, 'Localization accuracy\n(RMSE at best conditions)', 'RMSE [mm]'),
        (noise_rob, 'Noise-degradation factor\nRMSE(0 dB)/RMSE(40 dB)', '× ratio'),
        (param_rob, 'Parameter-degradation factor\nRMSE(level 1)/RMSE(level 0)', '× ratio')]):
        vals = [data[m] for m in METHODS]
        bars = ax.bar(range(len(METHODS)), vals,
                      color=[COLORS[m] for m in METHODS], alpha=0.85)
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2, b.get_height(),
                    f'{v:.2f}', ha='center', va='bottom', fontsize=8)
        ax.set_xticks(range(len(METHODS)))
        ax.set_xticklabels([m.split('-')[0] for m in METHODS],
                           rotation=12, ha='right', fontsize=8)
        ax.set_ylabel(ylab); ax.set_title(ttl, fontweight='bold', fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        if 'ratio' in ylab:
            ax.axhline(1.0, color='black', lw=0.8, ls='--')
    fig.suptitle('Exp 30 — Accuracy & robustness scores '
                 '(lower = better everywhere)', fontsize=12, fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'exp30_robustness_scores.png'),
                dpi=150, bbox_inches='tight'); plt.close()
    print("  Saved → exp30_robustness_scores.png")

    # Fig 6 — summary multi-panel
    fig = plt.figure(figsize=(15, 10))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.26)

    ax = fig.add_subplot(gs[0, 0])
    line_with_band(ax, SNR_LIST, A_mean, A_std)
    ax.set_xlabel('SNR [dB]'); ax.set_ylabel('RMSE [mm]')
    ax.set_title(f'RMSE vs SNR (level={FIXED_LVL})', fontweight='bold')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    ax = fig.add_subplot(gs[0, 1])
    line_with_band(ax, LEVELS, B_mean, B_std)
    ax.set_xlabel('Perturbation level'); ax.set_ylabel('RMSE [mm]')
    ax.set_title(f'RMSE vs perturbation (SNR={FIXED_SNR} dB)', fontweight='bold')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    ax = fig.add_subplot(gs[1, 0])
    line_with_band(ax, SNR_LIST, A_mean, A_std, logy=True)
    ax.set_xlabel('SNR [dB]'); ax.set_ylabel('RMSE [mm] (log)')
    ax.set_title('RMSE vs SNR (log scale)', fontweight='bold')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3, which='both')

    ax = fig.add_subplot(gs[1, 1])
    means = [np.mean(D_vals[m]) for m in METHODS]
    stds  = [np.std(D_vals[m])  for m in METHODS]
    bars = ax.bar(range(len(METHODS)), means, yerr=stds, capsize=5,
                  color=[COLORS[m] for m in METHODS], alpha=0.85)
    ax.set_xticks(range(len(METHODS)))
    ax.set_xticklabels([m.split('-')[0] for m in METHODS],
                       rotation=12, ha='right', fontsize=8)
    ax.set_ylabel('RMSE [mm]')
    ax.set_title(f'Realistic point (SNR={FIXED_SNR-5}, level={FIXED_LVL})',
                 fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    fig.suptitle('Exp 30 — Combined-perturbation robustness overview',
                 fontsize=13, fontweight='bold')
    fig.savefig(os.path.join(FIG_DIR, 'exp30_summary.png'),
                dpi=150, bbox_inches='tight'); plt.close()
    print("  Saved → exp30_summary.png")

    # ── Console summary table ──────────────────────────────────────────────
    print(f"\n{'='*68}")
    print("  ROBUSTNESS SCORECARD")
    print(f"{'='*68}")
    print(f"  {'Method':<14}{'Accuracy':>11}{'NoiseDeg':>11}"
          f"{'ParamDeg':>11}{'Realistic':>12}")
    print("  " + "-"*60)
    for m in METHODS:
        print(f"  {m:<14}{acc[m]:>9.2f}mm{noise_rob[m]:>10.2f}×"
              f"{param_rob[m]:>10.2f}×{np.mean(D_vals[m]):>10.2f}mm")
    print(f"\n  Accuracy  = RMSE at best conditions (lower better)")
    print(f"  NoiseDeg  = RMSE(0dB)/RMSE(40dB)  (closer to 1 = more noise-robust)")
    print(f"  ParamDeg  = RMSE(level1)/RMSE(level0)  (closer to 1 = more param-robust)")
    print("\nDone.")


if __name__ == '__main__':
    main()
