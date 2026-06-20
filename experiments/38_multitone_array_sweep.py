"""
experiments/38_multitone_array_sweep.py
========================================
Array-size comparison (the fourth axis): MF, MUSIC, NF-Subspace, and MT-CNN
as the array grows (5x5, 7x7, 10x10, 14x14, 27x27).

Baselines run on the centre tone (28 GHz); the MT-CNN uses the full multi-tone
cube and a per-size checkpoint from train_multitone_arraysizes.py.

Outputs:
  results/figures/mtcomp/exp38_array.png
  results/tables/exp38_array.csv

Usage:
  python experiments/38_multitone_array_sweep.py
  python experiments/38_multitone_array_sweep.py --quick --sizes 5 7 10 14
"""

import sys, os, csv, time, argparse
import numpy as np
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')

from config import EPSILON, RANDOM_SEED
from core.array import build_array, build_coupling_matrix
from core.finger import (simulate_extended, sigma_f_phys, a_x, a_y,
                         beta_min, phi_max, lam, de, N, z_f0)
from baselines.matched_filter import ExtendedMatchedFilter
from baselines.music import ExtendedMUSIC
from baselines.mlp_matched_filter import derive_finger_params
from baselines.multitone_cnn import load_multitone_cnn, cube_features

_NF = os.path.join(_ROOT, 'AI-Subspace-Methods')
if _NF not in sys.path:
    sys.path.insert(1, _NF)
import torch
from src.system_model import SystemModel, SystemModelParams
from src.signal_creation import Samples
from src.methods_pack.music import MUSIC as NFSSN_MUSIC

CKPT = os.path.join(_ROOT, 'checkpoints')
FIG  = os.path.join(_ROOT, 'results', 'figures', 'mtcomp')
TAB  = os.path.join(_ROOT, 'results', 'tables')
for d in (FIG, TAB): os.makedirs(d, exist_ok=True)
np.random.seed(RANDOM_SEED)

c   = 3e8
f0  = c / lam
LAM_M, DE_M, Z_NF_M = c/28e9, (c/28e9)/2, 0.015
EPS_NOM, D_NOM = 17.5, 1.533e-3
Z_JIT = 6e-3
METHODS = ['MF', 'MUSIC', 'NF-Subspace', 'MT-CNN']
COLORS  = {'MF': '#1d3557', 'MUSIC': '#e63946',
           'NF-Subspace': '#2a9d8f', 'MT-CNN': '#9d4edd'}
MARK    = {'MF': 'o', 'MUSIC': 's', 'NF-Subspace': '^', 'MT-CNN': 'D'}
plt.rcParams.update({'figure.dpi': 130, 'font.size': 12,
                     'axes.spines.top': False, 'axes.spines.right': False})

def rmse_mm(p, t): return float(np.sqrt(np.mean(np.sum((p-t)**2, 1))))*1e3


def c2tr(p, z): return np.arctan2(p, z), np.sqrt(p**2+z**2)/LAM_M
def tr2c(th, r): return r*LAM_M*np.sin(th)

def build_axis(N_ula, Sx, snr_db):
    params = SystemModelParams()
    for kk, vv in dict(N=N_ula, M=1, T=100, snr=snr_db, field_type='near',
                       signal_type='narrowband', signal_nature='non-coherent',
                       wavelength=1, doa_range=60, doa_resolution=0.5,
                       max_range_ratio_to_limit=0.9, range_resolution=0.5).items():
        params.set_parameter(kk, vv)
    sm = SystemModel(params)
    mus = NFSSN_MUSIC(sm, estimation_parameter='angle, range', model_order_estimation='aic')
    sam = Samples(params)
    z_lam = Z_NF_M/LAM_M; xm = (Sx-1)/2*DE_M
    rm = np.sqrt(xm**2+(Z_NF_M+Z_JIT*3)**2)/LAM_M
    nr = torch.arange(max(.5, z_lam*.5), min(float(sm.fraunhofer*.9), rm+5), .25, dtype=torch.float64)
    mus.ranges_dict = nr; mus.set_search_grid()
    mus.cell_size_range = max(1, int(nr.shape[0]*.15))
    if mus.cell_size_range % 2 == 0: mus.cell_size_range += 1
    return params, mus, sam

def nf_est(sam, mus, th, rho, params):
    sam.set_labels(number_of_sources=1, angles=[float(np.degrees(th))], distances=[float(rho)])
    Y,_,_,_ = sam.samples_creation(source_number=1)
    cov = (Y@Y.conj().T)/params.T
    res,_,_ = mus.forward(cov.unsqueeze(0).to(torch.complex128), number_of_sources=1)
    return float(res[0].squeeze().detach().cpu()), float(res[1].squeeze().detach().cpu())

def run_nf(xy, Sx, Sy, sz, snr, seed=0):
    px, mx, sx = build_axis(Sx, Sx, snr)
    py, my, sy = build_axis(Sy, Sy, snr)
    n = len(xy); pred = np.zeros((n, 2)); rng = np.random.default_rng(seed+7000)
    zs = np.clip(Z_NF_M+rng.normal(0, sz, n), 1e-3, None) if sz > 0 else np.full(n, Z_NF_M)
    for t in range(n):
        np.random.seed(t); torch.manual_seed(t)
        for ax, (sam, mus, par, val) in enumerate([(sx, mx, px, xy[t,0]), (sy, my, py, xy[t,1])]):
            th, rho = c2tr(val, zs[t])
            try: a, b = nf_est(sam, mus, th, rho, par); pred[t, ax] = tr2c(a, b)
            except Exception: pred[t, ax] = 0.
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--sizes', type=int, nargs='+', default=[5, 7, 10, 14, 27])
    args = ap.parse_args()
    LEVEL, SNR_EVAL = 0.5, 25
    Np = N if not args.quick else 60

    def traj_linear(n):
        t = np.linspace(0, 1, n); return t
    res = {m: [] for m in METHODS}
    sizes_done = []

    for Sx in args.sizes:
        Sy = Sx; S = Sx*Sy
        path = os.path.join(CKPT, f'multitone_cnn_{Sx}x{Sy}.pt')
        if not os.path.exists(path):
            print(f"  [{Sx}x{Sy}] no checkpoint ({os.path.basename(path)}) — "
                  f"run train_multitone_arraysizes.py; skipping.")
            continue
        t0 = time.time()
        array_pos = build_array(Sx, Sy, de)
        L_ap = (Sx-1)*de
        gp = min(50, max(20, int(L_ap/max(z_f0*lam/(2*L_ap), 0.1e-3))+1))
        XM = (Sx-1)/2*de; YM = (Sy-1)/2*de
        W = S//2

        mtcnn, ck = load_multitone_cnn(path, Sx, Sy, XM, YM)
        FREQS = np.asarray(ck['freqs']); N_TONES = int(ck['n_tones']); CTR = N_TONES//2
        CMATS = [build_coupling_matrix(array_pos, 2*np.pi*f/c, EPSILON) for f in FREQS]

        mf = ExtendedMatchedFilter(array_pos, 2*np.pi*FREQS[CTR]/c, sigma_f_phys, a_x, a_y,
                                   beta_min, phi_max, CMATS[CTR], z_f0,
                                   grid_points=gp, Sx=Sx, Sy=Sy)
        music = ExtendedMUSIC(array_pos, 2*np.pi*FREQS[CTR]/c, sigma_f_phys, a_x, a_y,
                              beta_min, phi_max, CMATS[CTR], z_f0,
                              grid_points=gp, Sx=Sx, Sy=Sy, window=W, loading=0.05)

        # linear trajectory scaled to this array
        t = np.linspace(0, 1, Np)
        xy = np.stack([-0.8*XM+1.6*XM*t, -0.8*YM+1.6*YM*t], 1)
        traj = np.concatenate([xy, np.full((Np, 1), z_f0)], 1)
        rng = np.random.default_rng(900)
        eps = np.clip(EPS_NOM+rng.normal(0, LEVEL*8.), 6., 35.)
        dd  = np.clip(D_NOM+rng.normal(0, LEVEL*1.5e-3), 0.4e-3, 6e-3)
        sz  = LEVEL*Z_JIT
        traj[:, 2] = np.clip(z_f0+rng.normal(0, sz, Np), 1e-3, None)
        gt = traj[:, :2]

        bt0, ph0, sf, _ = derive_finger_params(eps, d_finger=dd)
        Ys = []
        for j, f in enumerate(FREQS):
            s = f/f0
            Y0,_,_ = simulate_extended(traj, array_pos, 2*np.pi*f/c, sf, a_x, a_y,
                                       bt0**s, ph0*s, CMATS[j], 0.0)
            P = np.mean(np.abs(Y0)**2); sn2 = P/(10**(SNR_EVAL/10))
            noise = (rng.standard_normal(Y0.shape)+1j*rng.standard_normal(Y0.shape))*np.sqrt(sn2/2)
            Ys.append(Y0+noise)

        # MF
        Yc = Ys[CTR]; pmf = np.zeros((Np, 2))
        for tt in range(Np):
            sc = np.abs(mf.T_n.conj() @ Yc[tt])**2
            b = np.argmax(sc); bi, bj = b//gp, b%gp
            Sm = sc.reshape(gp, gp); xi, yi = mf.gx[bj], mf.gy[bi]
            if 1 <= bi < gp-1 and 1 <= bj < gp-1:
                dxd = 2*(2*Sm[bi,bj]-Sm[bi,bj-1]-Sm[bi,bj+1])
                dyd = 2*(2*Sm[bi,bj]-Sm[bi-1,bj]-Sm[bi+1,bj])
                if abs(dxd)>1e-30: xi += np.clip((Sm[bi,bj+1]-Sm[bi,bj-1])/dxd,-.5,.5)*(mf.gx[1]-mf.gx[0])
                if abs(dyd)>1e-30: yi += np.clip((Sm[bi+1,bj]-Sm[bi-1,bj])/dyd,-.5,.5)*(mf.gy[1]-mf.gy[0])
            pmf[tt] = [xi, yi]
        res['MF'].append(rmse_mm(pmf, gt))

        # MUSIC
        music.reset_buffer(); pmu = np.zeros((Np, 2))
        for tt in range(Np): pmu[tt] = music.estimate(Yc[tt])
        res['MUSIC'].append(rmse_mm(pmu, gt))

        # MT-CNN
        cubes = np.stack([cube_features(np.stack([Ys[j][tt] for j in range(N_TONES)]), Sx, Sy)
                          for tt in range(Np)])
        with torch.no_grad():
            pcnn = mtcnn(torch.from_numpy(cubes)).numpy()
        res['MT-CNN'].append(rmse_mm(pcnn, gt))

        # NF-Subspace
        res['NF-Subspace'].append(rmse_mm(run_nf(gt, Sx, Sy, sz, SNR_EVAL, 900), gt))

        sizes_done.append(Sx)
        print(f"  [{Sx}x{Sy}] " + "  ".join(f"{m[:5]}={res[m][-1]:5.2f}" for m in METHODS)
              + f"  ({time.time()-t0:.0f}s)")

    if not sizes_done:
        print("No checkpoints found. Train them first."); return

    # figure
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for m in METHODS:
        ax.plot(sizes_done, res[m], color=COLORS[m], marker=MARK[m], lw=2.2, ms=8, label=m)
    ax.set_xlabel('array side (Sx = Sy)'); ax.set_ylabel('RMSE [mm]')
    ax.set_xticks(sizes_done)
    ax.set_title(f'RMSE vs array size (level={LEVEL}, SNR={SNR_EVAL} dB)', fontweight='bold')
    ax.legend(fontsize=10); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'exp38_array.png'), dpi=150, bbox_inches='tight'); plt.close()
    print(f"\n  Saved -> {os.path.join(FIG, 'exp38_array.png')}")

    with open(os.path.join(TAB, 'exp38_array.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['array_side']+METHODS)
        for i, s in enumerate(sizes_done):
            w.writerow([s]+[f'{res[m][i]:.4f}' for m in METHODS])
    print(f"  Saved -> {os.path.join(TAB, 'exp38_array.csv')}\nDone.")


if __name__ == '__main__':
    main()
