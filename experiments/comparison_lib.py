"""
experiments/comparison_lib.py
=============================
Shared setup and method runners for the five-method comparison
(MF, MF-CNN, MUSIC, MT-CNN, NF-Subspace). Imported by the three
experiment scripts (SNR sweep, array-size sweep, dimension sweep).

MF, MUSIC, MT-CNN, NF-Subspace reuse the proven exp 37/38 code.

MF-CNN follows exp 35: CNNParamNet is loaded directly from the checkpoint
(array size read from the saved file), wrapped in AdaptiveMatchedFilter, and
locate_trajectory(Y)[0] performs predict -> rebuild -> localise. It is skipped
(run_mfcnn returns None) if its checkpoint is missing or fails to load.
"""

import os, sys
from unittest import loader
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')

from config import EPSILON, RANDOM_SEED
from core.array import build_array, build_coupling_matrix
from core.finger import (simulate_extended, sigma_f_phys, a_x, a_y,
                         beta_min, phi_max, k as K0, lam, de, N, z_f0)
from baselines.matched_filter import ExtendedMatchedFilter
from baselines.music import ExtendedMUSIC
from baselines.mlp_matched_filter import derive_finger_params
from baselines.multitone_cnn import load_multitone_cnn, cube_features

import torch

# ---- MF-CNN: AdaptiveMatchedFilter wrapping a CNN parameter net (guarded) ---
# Loads CNNParamNet directly from the checkpoint (exp 35 pattern) so the array
# size comes from the saved file, not from config (which may be None after the
# array-size refactor -- that is what makes load_cnn_param_net raise None*None).
try:
    from baselines.mlp_matched_filter import AdaptiveMatchedFilter
    from baselines.cnn_matched_filter import CNNParamNet
    _HAVE_MFCNN = True
except Exception:
    _HAVE_MFCNN = False


def _load_cnn_net(path):
    ck  = torch.load(path, map_location='cpu', weights_only=False)
    cfg = ck['cfg']
    net = CNNParamNet(Sx=ck['Sx'], Sy=ck['Sy'],
                      conv_channels=cfg['conv_channels'],
                      fc_hidden=cfg['fc_hidden'],
                      dropout=cfg.get('dropout', 0.0),
                      pool=cfg.get('pool', 'avg'))
    net.load_state_dict(ck['state_dict']); net.eval()
    return net

# ---- NF-Subspace (external) -------------------------------------------------
_NF = os.path.join(_ROOT, 'AI-Subspace-Methods')
if _NF not in sys.path:
    sys.path.insert(1, _NF)
try:
    from src.system_model import SystemModel, SystemModelParams
    from src.signal_creation import Samples
    from src.methods_pack.music import MUSIC as NFSSN_MUSIC
    _HAVE_NF = True
except Exception:
    _HAVE_NF = False

c = 3e8
f0 = c / lam
LAM_M, DE_M, Z_NF_M = c/28e9, (c/28e9)/2, 0.015
EPS_NOM, D_NOM, Z_JIT = 17.5, 1.533e-3, 6e-3
CKPT = os.path.join(_ROOT, 'checkpoints')

METHODS = ['MF', 'MF-CNN', 'MUSIC', 'MT-CNN', 'NF-Subspace']
COLORS  = {'MF': '#1d3557', 'MF-CNN': '#f4a261', 'MUSIC': '#e63946',
           'MT-CNN': '#9d4edd', 'NF-Subspace': '#2a9d8f'}
MARK    = {'MF': 'o', 'MF-CNN': 'v', 'MUSIC': 's', 'MT-CNN': 'D', 'NF-Subspace': '^'}


def rmse_mm(p, t):
    return float(np.sqrt(np.mean(np.sum((p - t)**2, 1)))) * 1e3

def _refine(score, gp, gx, gy):
    b = int(np.argmax(score)); bi, bj = b//gp, b % gp
    Sm = score.reshape(gp, gp); xi, yi = gx[bj], gy[bi]
    if 1 <= bi < gp-1 and 1 <= bj < gp-1:
        dxd = 2*(2*Sm[bi,bj]-Sm[bi,bj-1]-Sm[bi,bj+1])
        dyd = 2*(2*Sm[bi,bj]-Sm[bi-1,bj]-Sm[bi+1,bj])
        if abs(dxd) > 1e-30: xi += np.clip((Sm[bi,bj+1]-Sm[bi,bj-1])/dxd,-.5,.5)*(gx[1]-gx[0])
        if abs(dyd) > 1e-30: yi += np.clip((Sm[bi+1,bj]-Sm[bi-1,bj])/dyd,-.5,.5)*(gy[1]-gy[0])
    return xi, yi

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

# ── setup ─────────────────────────────────────────────────────────────────────
def build_setup(Sx, Sy, freqs, mtcnn_path, mfcnn_path=None, with_nf=True):
    S = Sx*Sy
    array_pos = build_array(Sx, Sy, de)
    C_mat     = build_coupling_matrix(array_pos, K0, EPSILON)
    L_ap = (Sx-1)*de
    gp = min(50, max(20, int(L_ap/max(z_f0*lam/(2*L_ap), 0.1e-3))+1))
    XM, YM = (Sx-1)/2*de, (Sy-1)/2*de
    W = S//2
    freqs = np.asarray(freqs); ctr = len(freqs)//2
    f_center = float(freqs[ctr])
    ks = [K0*(fq/f_center) for fq in freqs]      # centre tone uses the exact global k
    cmats = [build_coupling_matrix(array_pos, kk, EPSILON) for kk in ks]
    k0 = ks[ctr]

    mf = ExtendedMatchedFilter(array_pos, k0, sigma_f_phys, a_x, a_y,
                               beta_min, phi_max, cmats[ctr], z_f0,
                               grid_points=gp, Sx=Sx, Sy=Sy)
    music = ExtendedMUSIC(array_pos, k0, sigma_f_phys, a_x, a_y,
                          beta_min, phi_max, cmats[ctr], z_f0,
                          grid_points=gp, Sx=Sx, Sy=Sy, window=W, loading=0.05)

    mtcnn, ck = load_multitone_cnn(mtcnn_path, Sx, Sy, XM, YM)
    n_tones = int(ck['n_tones'])
    net = load_cnn(Sx, Sy)
    # MF-CNN: AdaptiveMatchedFilter wrapping a CNN parameter net (optional)
    mfcnn = AdaptiveMatchedFilter(array_pos, K0, sigma_f_phys, a_x, a_y, C_mat,
                                net, grid_points=gp, Sx=Sx, Sy=Sy,
                                smooth_bp=15, refine=True)
    # if mfcnn_path and os.path.exists(mfcnn_path) and _HAVE_MFCNN:
    #     try:
    #         net = _load_cnn_net(mfcnn_path)
    #         mfcnn = AdaptiveMatchedFilter(array_pos, k0, sigma_f_phys, a_x, a_y,
    #                                       cmats[ctr], net, grid_points=gp,
    #                                       Sx=Sx, Sy=Sy, smooth_bp=15, refine=True)
    #     except Exception:
    #         import traceback
    #         print(f"  [MF-CNN] could not load {os.path.basename(mfcnn_path)}:")
    #         traceback.print_exc()

    return dict(Sx=Sx, Sy=Sy, S=S, gp=gp, XM=XM, YM=YM, W=W,
                array_pos=array_pos, freqs=freqs, ctr=ctr, cmats=cmats, ks=ks,
                f_center=f_center, k0=k0, mf=mf, music=music, mtcnn=mtcnn,
                n_tones=n_tones, mfcnn=mfcnn, nf_stride=4,
                with_nf=with_nf and _HAVE_NF)


def sim_cube(st, traj, eps, d, snr_db, seed):
    rng = np.random.default_rng(seed)
    bt0, ph0, sf, _ = derive_finger_params(eps, d_finger=d)
    Ys = []
    for j, fq in enumerate(st['freqs']):
        s = fq/st['f_center']
        Y0,_,_ = simulate_extended(traj, st['array_pos'], st['ks'][j], sf, a_x, a_y,
                                   bt0**s, ph0*s, st['cmats'][j], 0.0)
        P = np.mean(np.abs(Y0)**2); sn2 = P/(10**(snr_db/10))
        noise = (rng.standard_normal(Y0.shape)+1j*rng.standard_normal(Y0.shape))*np.sqrt(sn2/2)
        Ys.append(Y0+noise)
    return Ys


# ── method runners ────────────────────────────────────────────────────────────
def run_mf(st, Yc):
    mf, gp = st['mf'], st['gp']
    return np.array([_refine(np.abs(mf.T_n.conj() @ Yc[t])**2, gp, mf.gx, mf.gy)
                     for t in range(len(Yc))])

def run_music(st, Yc):
    st['music'].reset_buffer()
    return np.array([st['music'].estimate(Yc[t]) for t in range(len(Yc))])

def run_mtcnn(st, Ys):
    nt, Sx, Sy = st['n_tones'], st['Sx'], st['Sy']
    cubes = np.stack([cube_features(np.stack([Ys[j][t] for j in range(nt)]), Sx, Sy)
                      for t in range(len(Ys[0]))])
    with torch.no_grad():
        return st['mtcnn'](torch.from_numpy(cubes)).numpy()

def run_mfcnn(st, Yc):
    """MF-CNN: AdaptiveMatchedFilter predicts (beta, phi, z), rebuilds the
    template, and localises (with smoothing/refinement internally).
    Returns None if no model is loaded."""
    amf = st['mfcnn']
    if amf is None:
        return None
    return amf.locate_trajectory(Yc)[0]


# ── NF-Subspace (external, per-axis, own conditions) ─────────────────────────
_NFC = {}
def _c2tr(p, z): return np.arctan2(p, z), np.sqrt(p**2+z**2)/LAM_M
def _tr2c(th, r): return r*LAM_M*np.sin(th)

def _build_axis(N_ula, Sx, snr_db):
    params = SystemModelParams()
    for kk, vv in dict(N=N_ula, M=1, T=100, snr=snr_db, field_type='near',
                       signal_type='narrowband', signal_nature='non-coherent',
                       wavelength=1, doa_range=60, doa_resolution=0.5,
                       max_range_ratio_to_limit=0.9, range_resolution=0.5).items():
        params.set_parameter(kk, vv)
    sm = SystemModel(params)
    mus = NFSSN_MUSIC(sm, estimation_parameter='angle, range', model_order_estimation='aic')
    sam = Samples(params)
    xm = (Sx-1)/2*DE_M
    rm = np.sqrt(xm**2+(Z_NF_M+0.02)**2)/LAM_M
    nr = torch.arange(max(.5, (Z_NF_M/LAM_M)*.5), min(float(sm.fraunhofer*.9), rm+5),
                      .25, dtype=torch.float64)
    mus.ranges_dict = nr; mus.set_search_grid()
    mus.cell_size_range = max(1, int(nr.shape[0]*.15))
    if mus.cell_size_range % 2 == 0: mus.cell_size_range += 1
    return params, mus, sam

def _est(sam, mus, th, rho, params):
    sam.set_labels(number_of_sources=1, angles=[float(np.degrees(th))], distances=[float(rho)])
    Y,_,_,_ = sam.samples_creation(source_number=1)
    cov = (Y@Y.conj().T)/params.T
    res,_,_ = mus.forward(cov.unsqueeze(0).to(torch.complex128), number_of_sources=1)
    return float(res[0].squeeze().detach().cpu()), float(res[1].squeeze().detach().cpu())

def run_nf(st, xy, sz, snr, seed=0):
    if not st['with_nf']:
        return None
    Sx, Sy = st['Sx'], st['Sy']
    key = (Sx, round(float(snr), 3))
    if key not in _NFC:
        _NFC[key] = (_build_axis(Sx, Sx, snr), _build_axis(Sy, Sy, snr))
    (px, mx, sx), (py, my, sy) = _NFC[key]
    n = len(xy); pred = np.zeros((n, 2)); rng = np.random.default_rng(seed+7000)
    zs = (np.clip(Z_NF_M+rng.normal(0, sz, n), 1e-3, None) if sz > 0 else np.full(n, Z_NF_M))
    for t in range(n):
        np.random.seed(t); torch.manual_seed(t)
        for ax, (sam, mus, par, val) in enumerate([(sx, mx, px, xy[t,0]), (sy, my, py, xy[t,1])]):
            th, rho = _c2tr(val, zs[t])
            try: a, b = _est(sam, mus, th, rho, par); pred[t, ax] = _tr2c(a, b)
            except Exception: pred[t, ax] = 0.
    return pred


# ── trajectories + perturbation ──────────────────────────────────────────────
def traj_linear(st, n):
    t = np.linspace(0, 1, n)
    xy = np.stack([-0.8*st['XM']+1.6*st['XM']*t, -0.8*st['YM']+1.6*st['YM']*t], 1)
    return np.concatenate([xy, np.full((n, 1), z_f0)], 1)

def traj_sin(st, n):
    t = np.linspace(0, 2*np.pi, n)
    xy = np.stack([0.8*st['XM']*np.sin(t), 0.8*st['YM']*np.sin(2*t)], 1)
    return np.concatenate([xy, np.full((n, 1), z_f0)], 1)

def traj_random(st, n, seed=0):
    from scipy.ndimage import uniform_filter1d
    rng = np.random.default_rng(seed)
    x = np.cumsum(uniform_filter1d(rng.normal(0, de*.3, n), 10)); x -= x.mean()
    y = np.cumsum(uniform_filter1d(rng.normal(0, de*.3, n), 10)); y -= y.mean()
    sc = min((0.8*st['XM'])/(np.abs(x).max()+1e-9), (0.8*st['YM'])/(np.abs(y).max()+1e-9))
    xy = np.stack([np.clip(x*sc, -st['XM'], st['XM']), np.clip(y*sc, -st['YM'], st['YM'])], 1)
    return np.concatenate([xy, np.full((n, 1), z_f0)], 1)

def draw_pert(level, rng):
    eps = float(np.clip(EPS_NOM + rng.normal(0, level*8.0), 6., 35.))
    d   = float(np.clip(D_NOM + rng.normal(0, level*1.5e-3), 0.4e-3, 6e-3))
    return eps, d, level*Z_JIT

def run_all(st, Ys, gt, sz, snr, seed):
    """Return {method: RMSE} for every available method on one cube."""
    out = {'MF':    rmse_mm(run_mf(st, Ys[st['ctr']]), gt),
           'MUSIC': rmse_mm(run_music(st, Ys[st['ctr']]), gt),
           'MT-CNN': rmse_mm(run_mtcnn(st, Ys), gt)}
    pm = run_mfcnn(st, Ys[st['ctr']])
    if pm is not None: out['MF-CNN'] = rmse_mm(pm, gt)
    stride = st.get('nf_stride', 1)
    pn = run_nf(st, gt[::stride], sz, snr, seed)
    if pn is not None: out['NF-Subspace'] = rmse_mm(pn, gt[::stride])
    return out
