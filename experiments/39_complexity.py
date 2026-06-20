"""
experiments/39_complexity.py
============================
Per-snapshot cost of each localiser: analytical MAC counts (evaluated at the
real configuration) and measured wall-clock inference time.

MAC convention: one complex multiply-accumulate = 4 real MACs, so the
signal-processing methods (complex arithmetic) and the CNN (real arithmetic)
are reported in the same unit. Eigendecomposition is included via its standard
O(S^3) term; at this grid size it is subdominant to the spectrum search.

Prints a summary and the ready-to-paste LaTeX table rows.

Usage:
  python experiments/39_complexity.py
"""

import sys, os, time
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')

from config import EPSILON, RANDOM_SEED
from core.array import build_array, build_coupling_matrix
from core.finger import (simulate_extended, sigma_f_phys, a_x, a_y,
                         beta_min, phi_max, k as k0, lam, de, z_f0)
from baselines.matched_filter import ExtendedMatchedFilter
from baselines.music import ExtendedMUSIC
from baselines.multitone_cnn import load_multitone_cnn, cube_features

_NF = os.path.join(_ROOT, 'AI-Subspace-Methods')
if _NF not in sys.path:
    sys.path.insert(1, _NF)
import torch
import torch.nn as nn
from src.system_model import SystemModel, SystemModelParams
from src.signal_creation import Samples
from src.methods_pack.music import MUSIC as NFSSN_MUSIC

CKPT = os.path.join(_ROOT, 'checkpoints')
np.random.seed(RANDOM_SEED)

c = 3e8; f0 = c/lam
Sx = Sy = 7; S = Sx*Sy
array_pos = build_array(Sx, Sy, de)
L_ap = (Sx-1)*de
gp = min(50, max(20, int(L_ap/max(z_f0*lam/(2*L_ap), 0.1e-3))+1))
W = S//2
XM = (Sx-1)/2*de; YM = (Sy-1)/2*de
LAM_M, DE_M, Z_NF_M = c/28e9, (c/28e9)/2, 0.015
M = 1


# ── build the four methods ───────────────────────────────────────────────────
mt_path = os.path.join(CKPT, 'multitone_cnn.pt')
mtcnn, ck = load_multitone_cnn(mt_path, Sx, Sy, XM, YM)
FREQS = np.asarray(ck['freqs']); N_TONES = int(ck['n_tones']); CTR = N_TONES//2
CMATS = [build_coupling_matrix(array_pos, 2*np.pi*f/c, EPSILON) for f in FREQS]

mf = ExtendedMatchedFilter(array_pos, k0, sigma_f_phys, a_x, a_y,
                           beta_min, phi_max, CMATS[CTR], z_f0,
                           grid_points=gp, Sx=Sx, Sy=Sy)
music = ExtendedMUSIC(array_pos, k0, sigma_f_phys, a_x, a_y,
                      beta_min, phi_max, CMATS[CTR], z_f0,
                      grid_points=gp, Sx=Sx, Sy=Sy, window=W, loading=0.05)


def build_nf_axis(N_ula):
    params = SystemModelParams()
    for kk, vv in dict(N=N_ula, M=1, T=100, snr=25, field_type='near',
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

nf_params, nf_mus, nf_sam = build_nf_axis(Sx)


# ── analytical MACs (real MACs; complex MAC = 4 real) ────────────────────────
CX = 4
def macs_mf():    return CX * gp*gp * S
def macs_music(): return CX * (gp*gp*S*(S-M) + W*S*S + S**3)
def macs_cnn():
    total = 0
    for m in mtcnn.modules():
        if isinstance(m, nn.Conv2d):
            total += S * m.out_channels * m.in_channels * m.kernel_size[0]*m.kernel_size[1]
        elif isinstance(m, nn.Linear):
            total += m.in_features * m.out_features
    return total
def macs_nf():
    n_range = len(nf_mus.ranges_dict)
    n_angle = None
    for attr in ('angels_dict', 'angles_dict', 'doa_dict'):
        v = getattr(nf_mus, attr, None)
        if v is not None:
            try: n_angle = len(v)
            except TypeError: pass
            break
    if n_angle is None:
        n_angle = int(2*nf_params.doa_range/nf_params.doa_resolution)
    per_axis = n_angle*n_range*Sx*(Sx-M) + Sx**3
    return CX * 2 * per_axis, n_angle, n_range


# ── timing ────────────────────────────────────────────────────────────────────
def fmt_macs(n):
    if n >= 1e6: return f"{n/1e6:.1f}\\,M"
    if n >= 1e3: return f"{n/1e3:.0f}\\,K"
    return f"{n:.0f}"

def timeit(fn, warmup=10, min_reps=50, max_reps=5000, budget=0.6):
    for _ in range(warmup): fn()
    t0 = time.perf_counter(); reps = 0
    while True:
        fn(); reps += 1
        el = time.perf_counter() - t0
        if reps >= min_reps and (el >= budget or reps >= max_reps): break
    return (time.perf_counter() - t0) / reps * 1e6   # microseconds/step

# sample signals
pos = np.array([[0.0, 0.0, z_f0]])
Yc = simulate_extended(pos, array_pos, k0, sigma_f_phys, a_x, a_y,
                       beta_min, phi_max, CMATS[CTR], 1e-6)[0][0]
cube = []
for j, f in enumerate(FREQS):
    s = f/f0
    Yj = simulate_extended(pos, array_pos, 2*np.pi*f/c, sigma_f_phys, a_x, a_y,
                           beta_min**s, phi_max*s, CMATS[j], 1e-6)[0][0]
    cube.append(Yj)
cube_t = torch.from_numpy(cube_features(np.stack(cube), Sx, Sy))[None]


def step_mf():
    sc = np.abs(mf.T_n.conj() @ Yc)**2
    b = np.argmax(sc); bi, bj = b//gp, b%gp
    Sm = sc.reshape(gp, gp); xi, yi = mf.gx[bj], mf.gy[bi]
    if 1 <= bi < gp-1 and 1 <= bj < gp-1:
        dxd = 2*(2*Sm[bi,bj]-Sm[bi,bj-1]-Sm[bi,bj+1])
        if abs(dxd) > 1e-30: xi += np.clip((Sm[bi,bj+1]-Sm[bi,bj-1])/dxd, -.5, .5)*(mf.gx[1]-mf.gx[0])
    return xi, yi

def step_music(): return music.estimate(Yc)

def step_cnn():
    with torch.no_grad(): return mtcnn(cube_t)

def step_nf():
    th, rho = np.arctan2(0.0, Z_NF_M), np.sqrt(Z_NF_M**2)/LAM_M
    np.random.seed(0); torch.manual_seed(0)
    nf_sam.set_labels(number_of_sources=1, angles=[0.0], distances=[float(rho)])
    Y,_,_,_ = nf_sam.samples_creation(source_number=1)
    cov = (Y@Y.conj().T)/nf_params.T
    nf_mus.forward(cov.unsqueeze(0).to(torch.complex128), number_of_sources=1)


# prime MUSIC buffer
music.reset_buffer()
for _ in range(W): music.estimate(Yc)

mac_nf, n_ang, n_rng = macs_nf()
rows = [
    ('Matched Filter', 'none',     '$G^2 S$',        '$\\mathcal{O}(G^2 S)$',
     macs_mf(),    timeit(step_mf)),
    ('MUSIC',          'none',     '$G^2 S{+}S^2$',  '$\\mathcal{O}(S^3{+}G^2 S^2)$',
     macs_music(), timeit(step_music)),
    ('NF-Subspace',    'none',     'small',          '$\\mathcal{O}(N^3{+}G_{ar}N^2)$/axis',
     mac_nf,       timeit(step_nf, min_reps=20, max_reps=500)),
    ('MT-CNN',         'one-time', 'net',            'forward pass',
     macs_cnn(),   timeit(step_cnn)),
]

print(f"\n  config: S={S}, G^2={gp*gp}, W={W}, N={Sx}, "
      f"NF grid angle×range = {n_ang}×{n_rng}\n")
print(f"  {'Method':<16}{'MACs':>12}{'Time [us]':>14}")
for name, _, _, _, mac, t in rows:
    print(f"  {name:<16}{mac:>12,d}{t:>14.2f}")

print("\n  ---- LaTeX rows ----")
for name, tr, mem, rt, mac, t in rows:
    print(f"        {name} & {tr} & {mem} & {rt} & {fmt_macs(mac)} & "
          f"{t:.1f}\\,\\textmu s \\\\")
print("\nDone.")
