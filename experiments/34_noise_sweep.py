"""
experiments/34_snr_sweep.py
============================
SNR sweep under combined realistic perturbation (all three physical
dimensions perturbed simultaneously at a fixed level), comparing:
  MF-refined, MUSIC, NF-Subspace, MF-CNN

Perturbation model matches experiment 30/32: eps_r, skin depth, and
per-step height jitter scaled by a single level in [0,1].
Noise is per-signal (noise variance set to achieve the stated dB SNR
relative to the noiseless signal power of each configuration).

Outputs:
  results/figures/snr/exp34_snr_sweep.png
  results/tables/exp34_snr_sweep.csv

Usage:
  python experiments/34_snr_sweep.py
  python experiments/34_snr_sweep.py --level 0.5 --model cnn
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

from config import SX, SY, EPSILON, RANDOM_SEED
from core.array import build_array, build_coupling_matrix
from core.finger import (
    simulate_extended, sigma_f_phys, a_x, a_y,
    beta_min, phi_max, k as k0, lam, de, N, z_f0)
from baselines.matched_filter import ExtendedMatchedFilter
from baselines.music import ExtendedMUSIC
from baselines.mlp_matched_filter import (
    AdaptiveMatchedFilter, derive_finger_params, load_param_net)
from baselines.cnn_matched_filter import load_cnn_param_net

_NF = os.path.join(_ROOT, 'AI-Subspace-Methods')
if _NF not in sys.path:
    sys.path.insert(1, _NF)
import torch
from src.system_model import SystemModel, SystemModelParams
from src.signal_creation import Samples
from src.methods_pack.music import MUSIC as NFSSN_MUSIC

CKPT = os.path.join(_ROOT, 'checkpoints')
FIG  = os.path.join(_ROOT, 'results', 'figures', 'snr')
TAB  = os.path.join(_ROOT, 'results', 'tables')
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
np.random.seed(RANDOM_SEED)

LAM_M  = 3e8 / 28e9
DE_M   = LAM_M / 2
Z_NF_M = 0.015
EPS_SD, DEPTH_SD, Z_JIT = 8.0, 1.5e-3, 6.0e-3
EPS_NOM, D_NOM = 17.5, 1.533e-3

METHODS = ['MF-refined', 'MUSIC', 'NF-Subspace', 'MF-CNN']
COLORS  = {'MF-refined': '#1d3557', 'MUSIC': '#e63946',
           'NF-Subspace': '#2a9d8f', 'MF-CNN': '#9d4edd'}
MARKERS = {'MF-refined': 'o', 'MUSIC': 's', 'NF-Subspace': '^', 'MF-CNN': 'D'}

plt.rcParams.update({'figure.dpi': 130, 'font.size': 12,
                     'axes.spines.top': False, 'axes.spines.right': False})

Sx = 7
Sy = 7
S = Sx * Sy

def rmse_mm(p, t):
    return float(np.sqrt(np.mean(np.sum((p - t)**2, axis=1)))) * 1e3


# ── test paths ────────────────────────────────────────────────────────────────
def screen_m():
    return (-(Sx-1)/2*DE_M, (Sx-1)/2*DE_M, -(Sy-1)/2*DE_M, (Sy-1)/2*DE_M)

def shape_linear(Np):
    xn, xx, yn, yx = screen_m(); t = np.linspace(0, 1, Np)
    return np.stack([(xn*.8)+(xx*.8-xn*.8)*t, (yn*.8)+(yx*.8-yn*.8)*t], 1)

def shape_sinusoidal(Np):
    xn, xx, yn, yx = screen_m(); t = np.linspace(0, 2*np.pi, Np)
    return np.stack([(xx*.8)*np.sin(t), (yx*.8)*np.sin(2*t)], 1)

def shape_random(Np, seed=0):
    rng = np.random.default_rng(seed); xn, xx, yn, yx = screen_m()
    dx = uniform_filter1d(rng.normal(0, DE_M*.3, Np), 10)
    dy = uniform_filter1d(rng.normal(0, DE_M*.3, Np), 10)
    x = np.cumsum(dx); x -= x.mean(); y = np.cumsum(dy); y -= y.mean()
    sc = min((xx*.8)/(np.abs(x).max()+1e-9), (yx*.8)/(np.abs(y).max()+1e-9))
    return np.stack([np.clip(x*sc, xn, xx), np.clip(y*sc, yn, yx)], 1)

def make3d(xy, z):
    return np.concatenate([xy, np.full((len(xy), 1), z)], axis=1)


# ── array setup ───────────────────────────────────────────────────────────────
array_pos = build_array(Sx, Sy, de)
C_mat     = build_coupling_matrix(array_pos, k0, EPSILON)
L_ap = (Sx-1)*de
gp   = min(50, max(20, int(L_ap / max(z_f0*lam/(2*L_ap), 0.1e-3)) + 1))
W    = S // 2

mf = ExtendedMatchedFilter(array_pos, k0, sigma_f_phys, a_x, a_y,
                           beta_min, phi_max, C_mat, z_f0,
                           grid_points=gp, Sx=Sx, Sy=Sy)
mu = ExtendedMUSIC(array_pos, k0, sigma_f_phys, a_x, a_y,
                   beta_min, phi_max, C_mat, z_f0,
                   grid_points=gp, Sx=Sx, Sy=Sy, window=W, loading=0.05)

def run_mf(Y):
    pred = np.zeros((len(Y), 2))
    for t in range(len(Y)):
        sc = np.abs(mf.T_n.conj() @ Y[t])**2
        b = np.argmax(sc); bi, bj = b//gp, b%gp
        Sm = sc.reshape(gp, gp); xi, yi = mf.gx[bj], mf.gy[bi]
        if 1 <= bi < gp-1 and 1 <= bj < gp-1:
            dxd = 2*(2*Sm[bi,bj]-Sm[bi,bj-1]-Sm[bi,bj+1])
            dyd = 2*(2*Sm[bi,bj]-Sm[bi-1,bj]-Sm[bi+1,bj])
            if abs(dxd)>1e-30:
                xi += np.clip((Sm[bi,bj+1]-Sm[bi,bj-1])/dxd,-.5,.5)*(mf.gx[1]-mf.gx[0])
            if abs(dyd)>1e-30:
                yi += np.clip((Sm[bi+1,bj]-Sm[bi-1,bj])/dyd,-.5,.5)*(mf.gy[1]-mf.gy[0])
        pred[t] = [xi, yi]
    return pred

def run_music(Y):
    mu.reset_buffer(); pred = np.zeros((len(Y), 2))
    for t in range(len(Y)): pred[t] = mu.estimate(Y[t])
    return pred


# ── signal generation ─────────────────────────────────────────────────────────
def perturbed_signal(xy, level, snr_db, seed):
    rng = np.random.default_rng(seed)
    eps  = np.clip(EPS_NOM + rng.normal(0, level*EPS_SD), 6., 35.)
    d    = np.clip(D_NOM   + rng.normal(0, level*DEPTH_SD), 0.4e-3, 6e-3)
    sz   = level * Z_JIT
    bt, ph, sf, _ = derive_finger_params(eps, d_finger=d)
    traj = make3d(xy, z_f0)
    if sz > 0:
        traj[:,2] = np.clip(z_f0 + rng.normal(0, sz, len(traj)), 1e-3, None)
    Y0,_,_ = simulate_extended(traj, array_pos, k0, sf, a_x, a_y,
                               bt, ph, C_mat, 0.)
    P = np.mean(np.abs(Y0)**2)
    sn2 = P / (10**(snr_db/10))
    noise = (rng.standard_normal(Y0.shape) +
             1j*rng.standard_normal(Y0.shape)) * np.sqrt(sn2/2)
    return Y0 + noise, sz


# ── NF-Subspace (cached per SNR) ─────────────────────────────────────────────
def coord_to_tr(p, z): return np.arctan2(p, z), np.sqrt(p**2+z**2)/LAM_M
def tr_to_coord(th, r): return r*LAM_M*np.sin(th)

def build_axis(N_ula, snr_db):
    params = SystemModelParams()
    for k, v in dict(N=N_ula, M=1, T=100, snr=snr_db, field_type='near',
                     signal_type='narrowband', signal_nature='non-coherent',
                     wavelength=1, doa_range=60, doa_resolution=0.5,
                     max_range_ratio_to_limit=0.9, range_resolution=0.5).items():
        params.set_parameter(k, v)
    sm  = SystemModel(params)
    mus = NFSSN_MUSIC(sm, estimation_parameter='angle, range',
                      model_order_estimation='aic')
    sam = Samples(params)
    z_lam = Z_NF_M/LAM_M; xm = (Sx-1)/2*DE_M
    rm = np.sqrt(xm**2+(Z_NF_M+Z_JIT*3)**2)/LAM_M
    nr = torch.arange(max(.5,z_lam*.5), min(float(sm.fraunhofer*.9),rm+5),
                      .25, dtype=torch.float64)
    mus.ranges_dict = nr; mus.set_search_grid()
    mus.cell_size_range = max(1, int(nr.shape[0]*.15))
    if mus.cell_size_range%2==0: mus.cell_size_range+=1
    return params, mus, sam

_NF_CACHE = {}
def get_nf(snr):
    k = round(float(snr), 3)
    if k not in _NF_CACHE:
        _NF_CACHE[k] = (build_axis(Sx, snr), build_axis(Sy, snr))
    return _NF_CACHE[k]

def est_axis(sam, mus, th, rho, params):
    sam.set_labels(number_of_sources=1, angles=[float(np.degrees(th))],
                   distances=[float(rho)])
    Y,_,_,_ = sam.samples_creation(source_number=1)
    cov = (Y@Y.conj().T)/params.T
    res,_,_ = mus.forward(cov.unsqueeze(0).to(torch.complex128),
                          number_of_sources=1)
    return (float(res[0].squeeze().detach().cpu()),
            float(res[1].squeeze().detach().cpu()))

def run_nf(xy, sz, snr, seed=0):
    (px,mx,sx),(py,my,sy) = get_nf(snr)
    n=len(xy); pred=np.zeros((n,2))
    rng=np.random.default_rng(seed+7000)
    zs=(np.clip(Z_NF_M+rng.normal(0,sz,n),1e-3,None) if sz>0 else np.full(n,Z_NF_M))
    for t in range(n):
        np.random.seed(t); torch.manual_seed(t)
        xt,yt=xy[t]; zt=zs[t]
        thx,rhx=coord_to_tr(xt,zt)
        try: a,b=est_axis(sx,mx,thx,rhx,px); pred[t,0]=tr_to_coord(a,b)
        except Exception: pred[t,0]=0.
        thy,rhy=coord_to_tr(yt,zt)
        try: a,b=est_axis(sy,my,thy,rhy,py); pred[t,1]=tr_to_coord(a,b)
        except Exception: pred[t,1]=0.
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--level', type=float, default=0.5)
    ap.add_argument('--model', choices=['cnn','mlp'], default='cnn')
    ap.add_argument('--ckpt',  type=str,   default=None)
    ap.add_argument('--snr_min', type=int, default=0)
    ap.add_argument('--snr_max', type=int, default=40)
    ap.add_argument('--snr_step',type=int, default=5)
    args = ap.parse_args()

    SNR_LIST = list(range(args.snr_min, args.snr_max+1, args.snr_step))
    LEVEL    = args.level

    ckpt = args.ckpt or os.path.join(
        CKPT, 'cnn_param_net.pt' if args.model=='cnn' else 'param_net.pt')
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    loader = load_cnn_param_net if args.model=='cnn' else load_param_net
    net, cfg = loader(ckpt)
    amf = AdaptiveMatchedFilter(array_pos, k0, sigma_f_phys, a_x, a_y, C_mat,
                                net, grid_points=gp, Sx=Sx, Sy=Sy,
                                smooth_bp=15, refine=True)
    print(f"  Model: {args.model}  level={LEVEL}  SNR {SNR_LIST[0]}–{SNR_LIST[-1]} dB")

    paths = [shape_linear(N), shape_sinusoidal(N), shape_random(N, seed=7)]

    print(f"\n{'SNR':>5}" + "".join(f"  {m[:10]:>10}" for m in METHODS))
    res = {m: [] for m in METHODS}

    for snr in SNR_LIST:
        row = {m: [] for m in METHODS}
        for i, xy in enumerate(paths):
            Y, sz = perturbed_signal(xy, LEVEL, snr, seed=100+i*17+snr)
            row['MF-refined'].append(rmse_mm(run_mf(Y), xy))
            row['MUSIC'].append(rmse_mm(run_music(Y), xy))
            row['MF-CNN'].append(rmse_mm(amf.locate_trajectory(Y)[0], xy))
            row['NF-Subspace'].append(rmse_mm(run_nf(xy, sz, snr, 100+i*17+snr), xy))
        means = {m: float(np.mean(row[m])) for m in METHODS}
        for m in METHODS: res[m].append(means[m])
        print(f"  {snr:>3} dB" + "".join(f"  {means[m]:>10.2f}" for m in METHODS))

    # ── figure ────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    for m in METHODS:
        ax.plot(SNR_LIST, res[m], color=COLORS[m], marker=MARKERS[m],
                lw=2.2, ms=7, label=m)
    ax.set_xlabel('SNR [dB]', fontsize=13)
    ax.set_ylabel('RMSE [mm]', fontsize=13)
    ax.set_title(f'RMSE vs SNR under combined perturbation '
                 f'(level = {LEVEL})', fontweight='bold', fontsize=13)
    ax.legend(fontsize=11); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_png = os.path.join(FIG, 'exp34_snr_sweep.png')
    fig.savefig(out_png, dpi=150, bbox_inches='tight'); plt.close()
    print(f"\n  Saved -> {out_png}")

    # log-scale version
    fig, ax = plt.subplots(figsize=(9, 5))
    for m in METHODS:
        ax.semilogy(SNR_LIST, res[m], color=COLORS[m], marker=MARKERS[m],
                    lw=2.2, ms=7, label=m)
    ax.set_xlabel('SNR [dB]', fontsize=13)
    ax.set_ylabel('RMSE [mm] (log scale)', fontsize=13)
    ax.set_title(f'RMSE vs SNR — log scale (level = {LEVEL})',
                 fontweight='bold', fontsize=13)
    ax.legend(fontsize=11); ax.grid(True, alpha=0.3, which='both')
    fig.tight_layout()
    out_log = os.path.join(FIG, 'exp34_snr_sweep_log.png')
    fig.savefig(out_log, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  Saved -> {out_log}")

    # ── CSV ───────────────────────────────────────────────────────────────────
    csv_path = os.path.join(TAB, 'exp34_snr_sweep.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['SNR_dB'] + METHODS)
        for i, snr in enumerate(SNR_LIST):
            w.writerow([snr] + [f'{res[m][i]:.4f}' for m in METHODS])
    print(f"  Saved -> {csv_path}")

    # ── quick summary ─────────────────────────────────────────────────────────
    print(f"\n  Summary at level={LEVEL}")
    print(f"  {'Method':<14} {'Low-SNR (0dB)':>14} {'High-SNR (40dB)':>16} {'Deg factor':>12}")
    print("  " + "-"*58)
    for m in METHODS:
        lo, hi = res[m][0], res[m][-1]
        print(f"  {m:<14} {lo:>14.2f}mm {hi:>16.2f}mm {lo/max(hi,1e-6):>12.2f}x")
    print("\nDone.")


if __name__ == '__main__':
    main()