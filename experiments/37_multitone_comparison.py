"""
experiments/37_multitone_comparison.py
=======================================
Comprehensive comparison of the multi-tone CNN (MT-CNN, the new technique)
against the single-tone baselines MF, MUSIC, and NF-Subspace.

The baselines operate on the CENTRE tone (28 GHz) — i.e. the original
single-frequency signal — while the MT-CNN uses the full multi-tone cube.
This contrasts the original single-frequency methods with the new
multi-tone learned localiser.

Studies:
  A  SNR sweep                (combined perturbation, level 0.5)
  B  per-dimension sweeps     (permittivity, skin depth, hover height)
  C  trajectory comparison    (linear, sinusoidal, random; realistic perturbation)

Requires the multi-tone CNN trained by 36_multitone_cnn.py
(checkpoints/multitone_cnn.pt).

Outputs (results/figures/mtcomp/ and results/tables/):
  exp37_snr.png, exp37_dimensions.png, exp37_trajectories.png,
  exp37_*.csv

Usage:
  python experiments/37_multitone_comparison.py
  python experiments/37_multitone_comparison.py --quick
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

from config import EPSILON, RANDOM_SEED
from core.array import build_array, build_coupling_matrix
from core.trajectory import screen_bounds
from core.finger import (
    simulate_extended, sigma_f_phys, a_x, a_y,
    beta_min, phi_max, k as k0, lam, de, N, z_f0)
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
Sx = Sy = 7
S  = Sx * Sy
array_pos = build_array(Sx, Sy, de)
L_ap = (Sx - 1) * de
gp = min(50, max(20, int(L_ap / max(z_f0*lam/(2*L_ap), 0.1e-3)) + 1))
W  = S // 2
XM = (Sx - 1) / 2 * de
YM = (Sy - 1) / 2 * de

LAM_M, DE_M, Z_NF_M = c/28e9, (c/28e9)/2, 0.015
EPS_NOM, D_NOM = 17.5, 1.533e-3
Z_JIT = 6e-3

METHODS = ['MF', 'MUSIC', 'MT-CNN']
COLORS  = {'MF': '#1d3557', 'MUSIC': '#e63946', 'MT-CNN': '#9d4edd'}
MARK    = {'MF': 'o', 'MUSIC': 's', 'MT-CNN': 'D'}

plt.rcParams.update({'figure.dpi': 130, 'font.size': 12,
                     'axes.spines.top': False, 'axes.spines.right': False})


def rmse_mm(p, t): return float(np.sqrt(np.mean(np.sum((p-t)**2, 1))))*1e3


# ── load multi-tone CNN + its tone configuration ─────────────────────────────
MT_PATH = os.path.join(CKPT, 'multitone_cnn.pt')
if not os.path.exists(MT_PATH):
    raise FileNotFoundError("Train it first: experiments/36_multitone_cnn.py")
mtcnn, ck = load_multitone_cnn(MT_PATH, Sx, Sy, XM, YM)
FREQS   = np.asarray(ck['freqs'])
N_TONES = int(ck['n_tones'])
CENTER  = N_TONES // 2
print(f"  MT-CNN: {N_TONES} tones {', '.join(f'{f/1e9:.2f}' for f in FREQS)} GHz "
      f"(centre {FREQS[CENTER]/1e9:.2f} GHz)")

CMATS = [build_coupling_matrix(array_pos, 2*np.pi*f/c, EPSILON) for f in FREQS]

# ── centre-tone baselines (the original single-frequency methods) ────────────
mf = ExtendedMatchedFilter(array_pos, k0, sigma_f_phys, a_x, a_y,
                           beta_min, phi_max, CMATS[CENTER], z_f0,
                           grid_points=gp, Sx=Sx, Sy=Sy)
music = ExtendedMUSIC(array_pos, k0, sigma_f_phys, a_x, a_y,
                      beta_min, phi_max, CMATS[CENTER], z_f0,
                      grid_points=gp, Sx=Sx, Sy=Sy, window=W, loading=0.05)


def run_mf(Yc):
    pred = np.zeros((len(Yc), 2))
    for t in range(len(Yc)):
        sc = np.abs(mf.T_n.conj() @ Yc[t])**2
        b = np.argmax(sc); bi, bj = b//gp, b%gp
        Sm = sc.reshape(gp, gp); xi, yi = mf.gx[bj], mf.gy[bi]
        if 1 <= bi < gp-1 and 1 <= bj < gp-1:
            dxd = 2*(2*Sm[bi,bj]-Sm[bi,bj-1]-Sm[bi,bj+1])
            dyd = 2*(2*Sm[bi,bj]-Sm[bi-1,bj]-Sm[bi+1,bj])
            if abs(dxd)>1e-30: xi += np.clip((Sm[bi,bj+1]-Sm[bi,bj-1])/dxd,-.5,.5)*(mf.gx[1]-mf.gx[0])
            if abs(dyd)>1e-30: yi += np.clip((Sm[bi+1,bj]-Sm[bi-1,bj])/dyd,-.5,.5)*(mf.gy[1]-mf.gy[0])
        pred[t] = [xi, yi]
    return pred

def run_music(Yc):
    music.reset_buffer(); pred = np.zeros((len(Yc), 2))
    for t in range(len(Yc)): pred[t] = music.estimate(Yc[t])
    return pred

def run_mtcnn(Ys):
    Np = len(Ys[0])
    cubes = np.stack([cube_features(np.stack([Ys[j][t] for j in range(N_TONES)]), Sx, Sy)
                      for t in range(Np)])
    with torch.no_grad():
        return mtcnn(torch.from_numpy(cubes)).numpy()


# ── multi-tone signal generation ─────────────────────────────────────────────
def sim_cube(traj, eps, d, snr_db, seed):
    rng = np.random.default_rng(seed)
    bt0, ph0, sf, _ = derive_finger_params(eps, d_finger=d)
    Ys = []
    for j, f in enumerate(FREQS):
        s = f/f0
        Y0,_,_ = simulate_extended(traj, array_pos, 2*np.pi*f/c, sf, a_x, a_y,
                                   bt0**s, ph0*s, CMATS[j], 0.0)
        P = np.mean(np.abs(Y0)**2); sn2 = P/(10**(snr_db/10))
        noise = (rng.standard_normal(Y0.shape)+1j*rng.standard_normal(Y0.shape))*np.sqrt(sn2/2)
        Ys.append(Y0+noise)
    return Ys

def run_all(Ys, xy, sz, snr, seed):
    return {'MF':          rmse_mm(run_mf(Ys[CENTER]), xy),
            'MUSIC':       rmse_mm(run_music(Ys[CENTER]), xy),
            'MT-CNN':      rmse_mm(run_mtcnn(Ys), xy)}


# ── trajectories ──────────────────────────────────────────────────────────────
def t_linear(Np):
    t=np.linspace(0,1,Np); xy=np.stack([-0.8*XM+1.6*XM*t,-0.8*YM+1.6*YM*t],1)
    return np.concatenate([xy,np.full((Np,1),z_f0)],1)
def t_sin(Np):
    t=np.linspace(0,2*np.pi,Np); xy=np.stack([0.8*XM*np.sin(t),0.8*YM*np.sin(2*t)],1)
    return np.concatenate([xy,np.full((Np,1),z_f0)],1)
def t_random(Np, seed=0):
    rng=np.random.default_rng(seed)
    dx=uniform_filter1d(rng.normal(0,DE_M*.3,Np),10); dy=uniform_filter1d(rng.normal(0,DE_M*.3,Np),10)
    x=np.cumsum(dx); x-=x.mean(); y=np.cumsum(dy); y-=y.mean()
    sc=min((0.8*XM)/(np.abs(x).max()+1e-9),(0.8*YM)/(np.abs(y).max()+1e-9))
    xy=np.stack([np.clip(x*sc,-XM,XM),np.clip(y*sc,-YM,YM)],1)
    return np.concatenate([xy,np.full((Np,1),z_f0)],1)


def draw_pert(level, rng):
    eps = np.clip(EPS_NOM + rng.normal(0, level*8.0), 6., 35.)
    d   = np.clip(D_NOM   + rng.normal(0, level*1.5e-3), 0.4e-3, 6e-3)
    return float(eps), float(d), level*Z_JIT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    args = ap.parse_args()
    npts = 6 if args.quick else 9
    LEVEL = 0.5

    # ════════════════════════════════════════════════════════════════════════
    # A. SNR sweep
    # ════════════════════════════════════════════════════════════════════════
    SNRS = [-5,0,5,10,15,20,25,30] if not args.quick else [-5,5,15,25]
    A_paths = [t_linear(N), t_sin(N)]
    print("\n  [A] SNR sweep (level=0.5)")
    A = {m: [] for m in METHODS}
    for snr in SNRS:
        acc = {m: [] for m in METHODS}
        for pi, traj in enumerate(A_paths):
            rng = np.random.default_rng(300+pi)
            eps,d,sz = draw_pert(LEVEL, rng)
            tj = traj.copy(); tj[:,2] = np.clip(z_f0+rng.normal(0,sz,len(tj)),1e-3,None)
            Ys = sim_cube(tj, eps, d, snr, seed=300+pi)
            r = run_all(Ys, tj[:,:2], sz, snr, 300+pi)
            for m in METHODS: acc[m].append(r[m])
        for m in METHODS: A[m].append(float(np.mean(acc[m])))
        print(f"    {snr:>3} dB  " + "  ".join(f"{m[:5]}={A[m][-1]:5.2f}" for m in METHODS))

    # ════════════════════════════════════════════════════════════════════════
    # B. per-dimension sweeps
    # ════════════════════════════════════════════════════════════════════════
    print("\n  [B] per-dimension sweeps")
    EPS_V = np.linspace(8, 33, npts)
    D_V   = np.linspace(0.5e-3, 5e-3, npts)
    Z_V   = np.linspace(5e-3, 20e-3, npts)
    SNR_B = 25
    dims = {
        'permittivity': (EPS_V, EPS_V, r'$\varepsilon_r$',
                         lambda v: (v, D_NOM, z_f0)),
        'skin depth':   (D_V, D_V*1e3, 'skin depth [mm]',
                         lambda v: (EPS_NOM, v, z_f0)),
        'hover height': (Z_V, Z_V*1e3, 'hover height [mm]',
                         lambda v: (EPS_NOM, D_NOM, v)),
    }
    B = {name: {m: [] for m in METHODS} for name in dims}
    bpaths = [t_linear(N), t_sin(N)]
    for name, (raw, xs, xlab, mk) in dims.items():
        for v in raw:
            eps, d, z = mk(v)
            acc = {m: [] for m in METHODS}
            for pi, traj in enumerate(bpaths):
                tj = traj.copy(); tj[:,2] = z
                Ys = sim_cube(tj, eps, d, SNR_B, seed=500+pi)
                r = run_all(Ys, tj[:,:2], 0.0, SNR_B, 500+pi)
                for m in METHODS: acc[m].append(r[m])
            for m in METHODS: B[name][m].append(float(np.mean(acc[m])))
        print(f"    {name} done")

    # ════════════════════════════════════════════════════════════════════════
    # C. trajectory comparison (realistic perturbation)
    # ════════════════════════════════════════════════════════════════════════
    print("\n  [C] trajectory comparison (level=0.5, SNR=25)")
    TRAJ = {'linear': t_linear(N), 'sinusoidal': t_sin(N), 'random': t_random(N, 0)}
    C = {tn: {} for tn in TRAJ}
    Cpred = {}
    for tn, traj in TRAJ.items():
        rng = np.random.default_rng(900)
        eps,d,sz = draw_pert(LEVEL, rng)
        tj = traj.copy(); tj[:,2] = np.clip(z_f0+rng.normal(0,sz,len(tj)),1e-3,None)
        gt = tj[:,:2]
        Ys = sim_cube(tj, eps, d, 25, seed=900)
        preds = {'MF': run_mf(Ys[CENTER]), 'MUSIC': run_music(Ys[CENTER]),
                 'MT-CNN': run_mtcnn(Ys)}
        Cpred[tn] = {'gt': gt, 'preds': preds}
        for m in METHODS: C[tn][m] = rmse_mm(preds[m], gt)
        print(f"    {tn:<11s} " + "  ".join(f"{m[:5]}={C[tn][m]:5.2f}" for m in METHODS))

    # ════════════════════════════════════════════════════════════════════════
    # Figures
    # ════════════════════════════════════════════════════════════════════════
    # A
    fig, ax = plt.subplots(figsize=(8.5,5))
    for m in METHODS:
        ax.semilogy(SNRS, A[m], color=COLORS[m], marker=MARK[m], lw=2.2, ms=7, label=m)
    ax.set_xlabel('SNR [dB]'); ax.set_ylabel('RMSE [mm] (log)')
    ax.set_title(f'RMSE vs SNR (level={LEVEL})', fontweight='bold')
    ax.legend(fontsize=10); ax.grid(alpha=0.3, which='both'); fig.tight_layout()
    fig.savefig(os.path.join(FIG,'exp37_snr.png'), dpi=150, bbox_inches='tight'); plt.close()

    # B
    fig, axes = plt.subplots(1, 3, figsize=(15,4.5))
    for ax,(name,(raw,xs,xlab,mk)) in zip(axes, dims.items()):
        for m in METHODS:
            ax.plot(xs, B[name][m], color=COLORS[m], marker=MARK[m], lw=2, ms=5, label=m)
        ax.set_xlabel(xlab); ax.set_title(name.capitalize(), fontweight='bold'); ax.grid(alpha=0.3)
        if name=='permittivity': ax.set_ylabel('RMSE [mm]'); ax.legend(fontsize=9)
    fig.suptitle(f'Per-dimension robustness (SNR={SNR_B} dB)', fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG,'exp37_dimensions.png'), dpi=150, bbox_inches='tight'); plt.close()

    # C
    bx = [v*1000 for v in screen_bounds(Sx, Sy, de)]
    fig = plt.figure(figsize=(15,9)); gs = gridspec.GridSpec(2,3,figure=fig,hspace=0.3,wspace=0.28)
    for col, tn in enumerate(TRAJ):
        d_=Cpred[tn]; gt=d_['gt']*1000; n=len(gt); tax=np.arange(n)
        ax0=fig.add_subplot(gs[0,col])
        ax0.add_patch(plt.Rectangle((bx[0],bx[2]),bx[1]-bx[0],bx[3]-bx[2],fill=True,
                      facecolor='#f5f5f5',edgecolor='#999',lw=1,ls='--',zorder=0))
        ax0.plot(gt[:,0],gt[:,1],'-',color='black',lw=2.2,label='Ground truth',zorder=4)
        for m in METHODS:
            p=d_['preds'][m]*1000
            ax0.plot(p[:,0],p[:,1],'--',color=COLORS[m],lw=1.3,label=m,alpha=0.8,zorder=3)
        ax0.set_xlim(bx[0]*1.15,bx[1]*1.15); ax0.set_ylim(bx[2]*1.15,bx[3]*1.15)
        ax0.set_aspect('equal'); ax0.set_xlabel('x [mm]'); ax0.set_title(tn.capitalize(),fontweight='bold')
        if col==0: ax0.set_ylabel('y [mm]'); ax0.legend(fontsize=7,loc='upper left')
        ax0.grid(alpha=0.25)
        ax1=fig.add_subplot(gs[1,col])
        for m in METHODS:
            p=d_['preds'][m]*1000; err=np.sqrt(np.sum((p-gt)**2,1))
            ax1.plot(tax,err,'-',color=COLORS[m],lw=1.3,label=f'{m} ({np.mean(err):.1f})',alpha=0.85)
        ax1.set_xlabel('Time step')
        if col==0: ax1.set_ylabel('2D error [mm]')
        ax1.legend(fontsize=7); ax1.grid(alpha=0.25)
    fig.suptitle('Trajectory tracking under realistic perturbation (level=0.5, SNR=25 dB)',
                 fontsize=13, fontweight='bold')
    fig.savefig(os.path.join(FIG,'exp37_trajectories.png'), dpi=150, bbox_inches='tight'); plt.close()
    print("\n  Saved figures -> exp37_snr.png, exp37_dimensions.png, exp37_trajectories.png")

    # CSVs
    with open(os.path.join(TAB,'exp37_snr.csv'),'w',newline='') as f:
        w=csv.writer(f); w.writerow(['SNR_dB']+METHODS)
        for i,s in enumerate(SNRS): w.writerow([s]+[f'{A[m][i]:.4f}' for m in METHODS])
    with open(os.path.join(TAB,'exp37_dimensions.csv'),'w',newline='') as f:
        w=csv.writer(f); w.writerow(['dimension','value']+METHODS)
        for name,(raw,xs,xlab,mk) in dims.items():
            for i,xv in enumerate(xs): w.writerow([name,f'{xv:.3f}']+[f'{B[name][m][i]:.4f}' for m in METHODS])
    with open(os.path.join(TAB,'exp37_trajectories.csv'),'w',newline='') as f:
        w=csv.writer(f); w.writerow(['trajectory']+METHODS)
        for tn in TRAJ: w.writerow([tn]+[f'{C[tn][m]:.4f}' for m in METHODS])
    print(f"  Saved CSVs -> {TAB}\nDone.")


if __name__ == '__main__':
    main()
