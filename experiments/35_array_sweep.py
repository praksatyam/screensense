"""
experiments/35_array_sweep.py
==============================
Array-size sweep comparing MF-refined, MUSIC, NF-Subspace, and MF-CNN
under combined realistic perturbation (fixed level and SNR).

Square arrays: 5x5, 7x7, 10x10, 14x14, 27x27. Each method is rebuilt at
each size; the MF-CNN loads the matching per-size checkpoint trained by
train_cnn_arraysizes.py.

Notes
-----
* MUSIC needs W snapshots for its covariance; for large arrays S/2 exceeds
  the trajectory length, so the window is capped at min(S//2, N//2). This
  itself illustrates MUSIC's snapshot limitation at large apertures.
* The 27x27 case is the slowest (MF-CNN rebuilds its G^2 templates per
  snapshot at S=729). Use --paths 2 or --sizes to trim runtime.

Outputs:
  results/figures/array/exp35_array_sweep.png
  results/figures/array/exp35_array_sweep_log.png
  results/tables/exp35_array_sweep.csv

Usage:
  python experiments/35_array_sweep.py
  python experiments/35_array_sweep.py --level 0.5 --snr 25 --paths 2
  python experiments/35_array_sweep.py --sizes 5 7 10 14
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

from config import EPSILON, RANDOM_SEED
from core.array import build_array, build_coupling_matrix
from core.finger import (
    simulate_extended, sigma_f_phys, a_x, a_y,
    beta_min, phi_max, k as k0, lam, de, N, z_f0)
from baselines.matched_filter import ExtendedMatchedFilter
from baselines.music import ExtendedMUSIC
from baselines.mlp_matched_filter import (
    AdaptiveMatchedFilter, derive_finger_params)
from baselines.cnn_matched_filter import CNNParamNet

_NF = os.path.join(_ROOT, 'AI-Subspace-Methods')
if _NF not in sys.path:
    sys.path.insert(1, _NF)
import torch
from src.system_model import SystemModel, SystemModelParams
from src.signal_creation import Samples
from src.methods_pack.music import MUSIC as NFSSN_MUSIC

CKPT = os.path.join(_ROOT, 'checkpoints')
FIG  = os.path.join(_ROOT, 'results', 'figures', 'array')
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
ALL_SIZES = [5, 7, 10, 14]

plt.rcParams.update({'figure.dpi': 130, 'font.size': 12,
                     'axes.spines.top': False, 'axes.spines.right': False})


def rmse_mm(p, t):
    return float(np.sqrt(np.mean(np.sum((p - t)**2, axis=1)))) * 1e3


# ── shapes (depend on array size via screen bounds) ──────────────────────────
def bounds(Sx, Sy):
    return (-(Sx-1)/2*DE_M, (Sx-1)/2*DE_M, -(Sy-1)/2*DE_M, (Sy-1)/2*DE_M)

def shape_linear(Np, Sx, Sy):
    xn, xx, yn, yx = bounds(Sx, Sy); t = np.linspace(0, 1, Np)
    return np.stack([(xn*.8)+(xx*.8-xn*.8)*t, (yn*.8)+(yx*.8-yn*.8)*t], 1)

def shape_sinusoidal(Np, Sx, Sy):
    xn, xx, yn, yx = bounds(Sx, Sy); t = np.linspace(0, 2*np.pi, Np)
    return np.stack([(xx*.8)*np.sin(t), (yx*.8)*np.sin(2*t)], 1)

def shape_random(Np, Sx, Sy, seed=0):
    rng = np.random.default_rng(seed); xn, xx, yn, yx = bounds(Sx, Sy)
    dx = uniform_filter1d(rng.normal(0, DE_M*.3, Np), 10)
    dy = uniform_filter1d(rng.normal(0, DE_M*.3, Np), 10)
    x = np.cumsum(dx); x -= x.mean(); y = np.cumsum(dy); y -= y.mean()
    sc = min((xx*.8)/(np.abs(x).max()+1e-9), (yx*.8)/(np.abs(y).max()+1e-9))
    return np.stack([np.clip(x*sc, xn, xx), np.clip(y*sc, yn, yx)], 1)

def make3d(xy, z):
    return np.concatenate([xy, np.full((len(xy), 1), z)], axis=1)


# ── method runners (parametrised by the per-size objects) ─────────────────────
def run_mf(Y, mf, gp):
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

def run_music(Y, mu):
    mu.reset_buffer(); pred = np.zeros((len(Y), 2))
    for t in range(len(Y)): pred[t] = mu.estimate(Y[t])
    return pred


def perturbed_signal(xy, array_pos, C_mat, level, snr_db, seed):
    rng = np.random.default_rng(seed)
    eps = np.clip(EPS_NOM + rng.normal(0, level*EPS_SD), 6., 35.)
    d   = np.clip(D_NOM   + rng.normal(0, level*DEPTH_SD), 0.4e-3, 6e-3)
    sz  = level * Z_JIT
    bt, ph, sf, _ = derive_finger_params(eps, d_finger=d)
    traj = make3d(xy, z_f0)
    if sz > 0:
        traj[:, 2] = np.clip(z_f0 + rng.normal(0, sz, len(traj)), 1e-3, None)
    Y0, _, _ = simulate_extended(traj, array_pos, k0, sf, a_x, a_y,
                                 bt, ph, C_mat, 0.)
    P = np.mean(np.abs(Y0)**2)
    sn2 = P / (10**(snr_db/10))
    noise = (rng.standard_normal(Y0.shape) +
             1j*rng.standard_normal(Y0.shape)) * np.sqrt(sn2/2)
    return Y0 + noise, sz


# ── NF-Subspace (per size, square: x and y axes identical) ───────────────────
def coord_to_tr(p, z): return np.arctan2(p, z), np.sqrt(p**2+z**2)/LAM_M
def tr_to_coord(th, r): return r*LAM_M*np.sin(th)

def build_axis(N_ula, snr_db, Sx):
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

def est_axis(sam, mus, th, rho, params):
    sam.set_labels(number_of_sources=1, angles=[float(np.degrees(th))],
                   distances=[float(rho)])
    Y,_,_,_ = sam.samples_creation(source_number=1)
    cov = (Y@Y.conj().T)/params.T
    res,_,_ = mus.forward(cov.unsqueeze(0).to(torch.complex128),
                          number_of_sources=1)
    return (float(res[0].squeeze().detach().cpu()),
            float(res[1].squeeze().detach().cpu()))

def run_nf(xy, sz, snr, Sx, seed=0):
    params, mus, sam = build_axis(Sx, snr, Sx)
    n=len(xy); pred=np.zeros((n,2))
    rng=np.random.default_rng(seed+7000)
    zs=(np.clip(Z_NF_M+rng.normal(0,sz,n),1e-3,None) if sz>0 else np.full(n,Z_NF_M))
    for t in range(n):
        np.random.seed(t); torch.manual_seed(t)
        xt,yt=xy[t]; zt=zs[t]
        for ax, val in ((0, xt), (1, yt)):
            th, rho = coord_to_tr(val, zt)
            try: a,b=est_axis(sam, mus, th, rho, params); pred[t,ax]=tr_to_coord(a,b)
            except Exception: pred[t,ax]=0.
    return pred


def load_cnn(Sx, Sy):
    path = os.path.join(CKPT, f'cnn_param_net_{Sx}x{Sy}.pt')
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing {path}. Train with train_cnn_arraysizes.py first.")
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    cfg = ckpt['cfg']
    net = CNNParamNet(Sx=ckpt['Sx'], Sy=ckpt['Sy'],
                      conv_channels=cfg['conv_channels'],
                      fc_hidden=cfg['fc_hidden'],
                      dropout=cfg.get('dropout', 0.0),
                      pool=cfg.get('pool', 'avg'))
    net.load_state_dict(ckpt['state_dict']); net.eval()
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--level', type=float, default=0.5)
    ap.add_argument('--snr', type=int, default=25)
    ap.add_argument('--paths', type=int, default=3)
    ap.add_argument('--n_steps', type=int, default=N)
    ap.add_argument('--sizes', type=int, nargs='+', default=ALL_SIZES)
    args = ap.parse_args()

    LEVEL, SNR, Np = args.level, args.snr, args.n_steps
    print("=" * 66)
    print(f"  Experiment 35 — Array-size sweep "
          f"(level={LEVEL}, SNR={SNR} dB, {args.paths} paths, N={Np})")
    print(f"  Sizes: {args.sizes}")
    print("=" * 66)
    if 27 in args.sizes:
        print("  NOTE: 27x27 is the slow case (per-snapshot template rebuild).")

    res = {m: [] for m in METHODS}
    labels = []

    for sz in args.sizes:
        Sx = Sy = sz
        S = Sx * Sy
        t0 = time.time()
        labels.append(f"{Sx}x{Sy}")

        array_pos = build_array(Sx, Sy, de)
        C_mat = build_coupling_matrix(array_pos, k0, EPSILON)
        L_ap = (Sx-1)*de
        gp = min(50, max(20, int(L_ap / max(z_f0*lam/(2*L_ap), 0.1e-3)) + 1))
        W = min(S // 2, Np // 2)

        mf = ExtendedMatchedFilter(array_pos, k0, sigma_f_phys, a_x, a_y,
                                   beta_min, phi_max, C_mat, z_f0,
                                   grid_points=gp, Sx=Sx, Sy=Sy)
        mu = ExtendedMUSIC(array_pos, k0, sigma_f_phys, a_x, a_y,
                           beta_min, phi_max, C_mat, z_f0,
                           grid_points=gp, Sx=Sx, Sy=Sy,
                           window=W, loading=0.05)
        net = load_cnn(Sx, Sy)
        amf = AdaptiveMatchedFilter(array_pos, k0, sigma_f_phys, a_x, a_y,
                                    C_mat, net, grid_points=gp, Sx=Sx, Sy=Sy,
                                    smooth_bp=15, refine=True)

        paths = [shape_linear(Np, Sx, Sy), shape_sinusoidal(Np, Sx, Sy)]
        paths += [shape_random(Np, Sx, Sy, seed=7+i)
                  for i in range(max(0, args.paths - 2))]
        paths = paths[:args.paths]

        acc = {m: [] for m in METHODS}
        for i, xy in enumerate(paths):
            Y, sz_jit = perturbed_signal(xy, array_pos, C_mat, LEVEL, SNR,
                                         seed=100 + i*17 + sz)
            try: acc['MF-refined'].append(rmse_mm(run_mf(Y, mf, gp), xy))
            except Exception: acc['MF-refined'].append(np.nan)
            try: acc['MUSIC'].append(rmse_mm(run_music(Y, mu), xy))
            except Exception: acc['MUSIC'].append(np.nan)
            try: acc['MF-CNN'].append(rmse_mm(amf.locate_trajectory(Y)[0], xy))
            except Exception: acc['MF-CNN'].append(np.nan)
            try: acc['NF-Subspace'].append(rmse_mm(
                     run_nf(xy, sz_jit, SNR, Sx, seed=100+i*17+sz), xy))
            except Exception: acc['NF-Subspace'].append(np.nan)

        means = {m: float(np.nanmean(acc[m])) for m in METHODS}
        for m in METHODS: res[m].append(means[m])
        print(f"  {Sx}x{Sy} (S={S}, W={W}, G={gp})  " +
              "  ".join(f"{m.split('-')[0][:5]}={means[m]:6.2f}" for m in METHODS) +
              f"   [{time.time()-t0:.0f}s]")

    # ── figures ────────────────────────────────────────────────────────────
    xpos = np.arange(len(labels))
    for logy, suffix in [(False, ''), (True, '_log')]:
        fig, ax = plt.subplots(figsize=(9, 5))
        for m in METHODS:
            plot = ax.semilogy if logy else ax.plot
            plot(xpos, res[m], color=COLORS[m], marker=MARKERS[m],
                 lw=2.2, ms=8, label=m)
        ax.set_xticks(xpos); ax.set_xticklabels(labels)
        ax.set_xlabel('Array size', fontsize=13)
        ax.set_ylabel('RMSE [mm]' + (' (log scale)' if logy else ''), fontsize=13)
        ax.set_title(f'RMSE vs array size '
                     f'(level={LEVEL}, SNR={SNR} dB)', fontweight='bold')
        ax.legend(fontsize=11); ax.grid(True, alpha=0.3, which='both')
        fig.tight_layout()
        out = os.path.join(FIG, f'exp35_array_sweep{suffix}.png')
        fig.savefig(out, dpi=150, bbox_inches='tight'); plt.close()
        print(f"  Saved -> {out}")

    # ── CSV ──────────────────────────────────────────────────────────────────
    with open(os.path.join(TAB, 'exp35_array_sweep.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['array'] + METHODS)
        for i, lab in enumerate(labels):
            w.writerow([lab] + [f'{res[m][i]:.4f}' for m in METHODS])
    print(f"  Saved -> {os.path.join(TAB, 'exp35_array_sweep.csv')}\nDone.")


if __name__ == '__main__':
    main()
