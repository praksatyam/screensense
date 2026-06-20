"""
experiments/36_multitone_cnn.py
================================
A new localization technique: a DIRECT multi-tone CNN regressor.

Instead of estimating physical parameters and rebuilding a matched-filter
template, this network reads the multi-tone snapshot cube
(2 * n_tones channels of S_y x S_x: real/imag per tone) and predicts the
finger position (x, y) end-to-end.

Two design choices target low-SNR robustness:
  1. Multi-tone input  -- several independent frequency looks per snapshot
     (discrete tones across a small band), so the network can average noise
     internally rather than relying on a single noisy snapshot.
  2. SNR augmentation   -- training examples are drawn across a RANGE of SNRs
     (including low), plus random tissue/height perturbation, so the network
     learns noise- and mismatch-robust features instead of overfitting clean,
     fixed-SNR signals (the weakness of the fixed-25 dB MF-CNN training).

Compared against single-tone MF and multi-tone (incoherent) MF on an SNR sweep.

Outputs:
  results/figures/multitone/exp36_snr.png
  results/tables/exp36_snr.csv
  checkpoints/multitone_cnn.pt

Usage:
  python experiments/36_multitone_cnn.py
  python experiments/36_multitone_cnn.py --quick
  python experiments/36_multitone_cnn.py --tones 3 --band 2e9
"""

import sys, os, csv, time, argparse
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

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
from baselines.mlp_matched_filter import derive_finger_params

CKPT = os.path.join(_ROOT, 'checkpoints')
FIG  = os.path.join(_ROOT, 'results', 'figures', 'multitone')
TAB  = os.path.join(_ROOT, 'results', 'tables')
for d in (CKPT, FIG, TAB): os.makedirs(d, exist_ok=True)
np.random.seed(RANDOM_SEED); torch.manual_seed(RANDOM_SEED)

c  = 3e8
f0 = c / lam
Sx = Sy = 7
S  = Sx * Sy
array_pos = build_array(Sx, Sy, de)
L_ap = (Sx - 1) * de
gp = min(50, max(20, int(L_ap / max(z_f0*lam/(2*L_ap), 0.1e-3)) + 1))
XM = (Sx - 1) / 2 * de
YM = (Sy - 1) / 2 * de

# perturbation + SNR augmentation ranges (training)
EPS_NOM, D_NOM = 17.5, 1.533e-3
SNR_LO, SNR_HI = -5.0, 30.0       # <-- key: train across SNRs
LEVEL_MAX      = 0.6              # random perturbation strength per example


# ── frequency setup ───────────────────────────────────────────────────────────
def setup_tones(n_tones, band):
    freqs = np.linspace(f0 - band/2, f0 + band/2, n_tones)
    cmats, mfs = [], []
    for f in freqs:
        k_f = 2*np.pi*f/c; s = f/f0
        bt, ph = beta_min ** s, phi_max * s
        C_f = build_coupling_matrix(array_pos, k_f, EPSILON)
        cmats.append(C_f)
        mfs.append(ExtendedMatchedFilter(array_pos, k_f, sigma_f_phys, a_x, a_y,
                                         bt, ph, C_f, z_f0,
                                         grid_points=gp, Sx=Sx, Sy=Sy))
    return freqs, cmats, mfs


def cube_features(cube_t):
    """cube_t: (n_tones, S) complex -> (2*n_tones, Sy, Sx) float, per-tone unit-norm."""
    chans = []
    for Y in cube_t:
        v = np.concatenate([Y.real, Y.imag])
        v = v / (np.linalg.norm(v) + 1e-12)
        chans.append(v[:S].reshape(Sy, Sx))
        chans.append(v[S:].reshape(Sy, Sx))
    return np.stack(chans).astype(np.float32)       # (2*n_tones, Sy, Sx)


def sim_snapshot(pos3, eps, d, snr_db, freqs, cmats, rng):
    """One position -> (n_tones, S) complex cube with per-tone noise."""
    bt0, ph0, sf, _ = derive_finger_params(eps, d_finger=d)
    traj = np.array([pos3])
    cube = np.empty((len(freqs), S), dtype=complex)
    for j, f in enumerate(freqs):
        k_f = 2*np.pi*f/c; s = f/f0
        Y0, _, _ = simulate_extended(traj, array_pos, k_f, sf, a_x, a_y,
                                     bt0**s, ph0*s, cmats[j], 0.0)
        P = np.mean(np.abs(Y0)**2); sn2 = P/(10**(snr_db/10))
        noise = (rng.standard_normal(Y0.shape) +
                 1j*rng.standard_normal(Y0.shape)) * np.sqrt(sn2/2)
        cube[j] = (Y0 + noise)[0]
    return cube


def sim_traj_cube(traj, eps, d, snr_db, freqs, cmats, rng):
    """Trajectory -> list of (N, S) per tone (per-tone noise)."""
    bt0, ph0, sf, _ = derive_finger_params(eps, d_finger=d)
    Ys = []
    for j, f in enumerate(freqs):
        k_f = 2*np.pi*f/c; s = f/f0
        Y0, _, _ = simulate_extended(traj, array_pos, k_f, sf, a_x, a_y,
                                     bt0**s, ph0*s, cmats[j], 0.0)
        P = np.mean(np.abs(Y0)**2); sn2 = P/(10**(snr_db/10))
        noise = (rng.standard_normal(Y0.shape) +
                 1j*rng.standard_normal(Y0.shape)) * np.sqrt(sn2/2)
        Ys.append(Y0 + noise)
    return Ys


# ── the new technique: direct multi-tone position CNN ─────────────────────────
class MultiToneCNN(nn.Module):
    def __init__(self, n_tones, conv=(32, 64), fc=128, dropout=0.1):
        super().__init__()
        layers, ch = [], 2 * n_tones
        for c_ in conv:
            layers += [nn.Conv2d(ch, c_, 3, padding=1), nn.ReLU()]
            ch = c_
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(ch * S, fc), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(fc, 2))
        self.register_buffer('lo', torch.tensor([-XM, -YM]))
        self.register_buffer('hi', torch.tensor([XM, YM]))

    def forward(self, x):
        raw = torch.sigmoid(self.head(self.conv(x)))
        return self.lo + raw * (self.hi - self.lo)


# ── dataset (SNR + perturbation augmented) ───────────────────────────────────
def make_dataset(n, n_tones, freqs, cmats, seed):
    rng = np.random.default_rng(seed)
    X = np.empty((n, 2*n_tones, Sy, Sx), dtype=np.float32)
    Y = np.empty((n, 2), dtype=np.float32)
    for i in range(n):
        x = rng.uniform(-0.85*XM, 0.85*XM)
        y = rng.uniform(-0.85*YM, 0.85*YM)
        lvl = rng.uniform(0.0, LEVEL_MAX)
        eps = np.clip(EPS_NOM + rng.normal(0, lvl*8.0), 6., 35.)
        dd  = np.clip(D_NOM   + rng.normal(0, lvl*1.5e-3), 0.4e-3, 6e-3)
        z   = np.clip(z_f0 + rng.normal(0, lvl*6e-3), 2e-3, 24e-3)
        snr = rng.uniform(SNR_LO, SNR_HI)
        cube = sim_snapshot([x, y, z], eps, dd, snr, freqs, cmats, rng)
        X[i] = cube_features(cube); Y[i] = [x, y]
    return X, Y


def train(net, Xtr, Ytr, Xva, Yva, lr=1e-3, epochs=300, batch=128,
          patience=30, wd=1e-5):
    lo, hi = net.lo.numpy(), net.hi.numpy()
    def norm(P): return (P - lo) / (hi - lo)
    Xt = torch.from_numpy(Xtr); Yt = torch.from_numpy(norm(Ytr).astype(np.float32))
    Xv = torch.from_numpy(Xva); Yv = torch.from_numpy(norm(Yva).astype(np.float32))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.MSELoss(); best, best_state, bad = np.inf, None, 0
    n = len(Xt)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i+batch]; opt.zero_grad()
            pred = net(Xt[idx]); pn = (pred - net.lo) / (net.hi - net.lo)
            loss = lossf(pn, Yt[idx]); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            pv = net(Xv); pvn = (pv - net.lo)/(net.hi - net.lo)
            vl = lossf(pvn, Yv).item()
        if vl < best - 1e-7:
            best = vl; best_state = {k: v.clone() for k, v in net.state_dict().items()}; bad = 0
        else:
            bad += 1
            if bad >= patience: break
        if ep % 25 == 0:
            print(f"      ep {ep:3d}  val {vl:.5f}")
    if best_state: net.load_state_dict(best_state)
    return net, best


# ── MF baselines (for the comparison) ─────────────────────────────────────────
def refine_argmax(score, mf):
    b = int(np.argmax(score)); bi, bj = b//gp, b%gp
    Sm = score.reshape(gp, gp); xi, yi = mf.gx[bj], mf.gy[bi]
    if 1 <= bi < gp-1 and 1 <= bj < gp-1:
        dxd = 2*(2*Sm[bi,bj]-Sm[bi,bj-1]-Sm[bi,bj+1])
        dyd = 2*(2*Sm[bi,bj]-Sm[bi-1,bj]-Sm[bi+1,bj])
        if abs(dxd)>1e-30: xi += np.clip((Sm[bi,bj+1]-Sm[bi,bj-1])/dxd,-.5,.5)*(mf.gx[1]-mf.gx[0])
        if abs(dyd)>1e-30: yi += np.clip((Sm[bi+1,bj]-Sm[bi-1,bj])/dyd,-.5,.5)*(mf.gy[1]-mf.gy[0])
    return xi, yi

def locate_single_mf(Ys, mfs):
    mid = len(mfs)//2; mf, Y = mfs[mid], Ys[mid]
    return np.array([refine_argmax(np.abs(mf.T_n.conj() @ Y[t])**2, mf) for t in range(len(Y))])

def locate_multi_mf(Ys, mfs):
    Np = len(Ys[0]); pred = np.zeros((Np, 2))
    for t in range(Np):
        score = np.zeros(gp*gp)
        for mf_f, Y_f in zip(mfs, Ys):
            score += np.abs(mf_f.T_n.conj() @ Y_f[t])**2
        pred[t] = refine_argmax(score, mfs[0])
    return pred

def locate_cnn(Ys, net, n_tones):
    Np = len(Ys[0])
    cubes = np.stack([cube_features(np.stack([Ys[j][t] for j in range(n_tones)]))
                      for t in range(Np)])
    with torch.no_grad():
        return net(torch.from_numpy(cubes)).numpy()

def rmse_mm(p, t): return float(np.sqrt(np.mean(np.sum((p-t)**2, 1))))*1e3

def traj_linear(Np):
    t = np.linspace(0, 1, Np)
    xy = np.stack([-0.8*XM + 1.6*XM*t, -0.8*YM + 1.6*YM*t], 1)
    return np.concatenate([xy, np.full((Np, 1), z_f0)], 1)

def traj_sin(Np):
    t = np.linspace(0, 2*np.pi, Np)
    xy = np.stack([0.8*XM*np.sin(t), 0.8*YM*np.sin(2*t)], 1)
    return np.concatenate([xy, np.full((Np, 1), z_f0)], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--tones', type=int, default=3)
    ap.add_argument('--band', type=float, default=2e9)
    args = ap.parse_args()

    n_tones, band = args.tones, args.band
    freqs, cmats, mfs = setup_tones(n_tones, band)
    print(f"  tones={n_tones} over {band/1e9:.1f} GHz: "
          f"{', '.join(f'{f/1e9:.2f}' for f in freqs)} GHz")

    n_tr, n_va = (4000, 1000) if not args.quick else (1200, 300)
    epochs = 250 if not args.quick else 120

    print(f"\n  Generating SNR-augmented dataset "
          f"(train {n_tr}, val {n_va}, SNR {SNR_LO:.0f}..{SNR_HI:.0f} dB) ...")
    t0 = time.time()
    Xtr, Ytr = make_dataset(n_tr, n_tones, freqs, cmats, seed=1)
    Xva, Yva = make_dataset(n_va, n_tones, freqs, cmats, seed=2)
    print(f"  done ({time.time()-t0:.1f}s), input shape {Xtr.shape[1:]}")

    net = MultiToneCNN(n_tones)
    print("\n  Training multi-tone CNN ...")
    net, val = train(net, Xtr, Ytr, Xva, Yva, epochs=epochs)
    torch.save({'state_dict': net.state_dict(), 'n_tones': n_tones,
                'band': band, 'freqs': freqs}, os.path.join(CKPT, 'multitone_cnn.pt'))
    print(f"  saved -> checkpoints/multitone_cnn.pt (val {val:.5f})")

    # ── SNR sweep comparison ────────────────────────────────────────────────
    SNRS = [-5, 0, 5, 10, 15, 20, 25, 30]
    EVAL_LEVEL = 0.5
    paths = [traj_linear(N), traj_sin(N)]
    print(f"\n  SNR sweep (eval perturbation level={EVAL_LEVEL})")
    print(f"  {'SNR':>5}{'single-MF':>11}{'multi-MF':>10}{'MT-CNN':>9}")
    res = {'single-MF': [], 'multi-MF': [], 'MT-CNN': []}
    for snr in SNRS:
        a = {k: [] for k in res}
        for pi, traj in enumerate(paths):
            rng = np.random.default_rng(900 + pi)
            eps = np.clip(EPS_NOM + rng.normal(0, EVAL_LEVEL*8.0), 6., 35.)
            dd  = np.clip(D_NOM   + rng.normal(0, EVAL_LEVEL*1.5e-3), 0.4e-3, 6e-3)
            tj = traj.copy()
            tj[:, 2] = np.clip(z_f0 + rng.normal(0, EVAL_LEVEL*6e-3, len(tj)), 1e-3, None)
            gt = tj[:, :2]
            Ys = sim_traj_cube(tj, eps, dd, snr, freqs, cmats, rng)
            a['single-MF'].append(rmse_mm(locate_single_mf(Ys, mfs), gt))
            a['multi-MF'].append(rmse_mm(locate_multi_mf(Ys, mfs), gt))
            a['MT-CNN'].append(rmse_mm(locate_cnn(Ys, net, n_tones), gt))
        for k in res: res[k].append(float(np.mean(a[k])))
        print(f"  {snr:>4} dB{res['single-MF'][-1]:>11.2f}"
              f"{res['multi-MF'][-1]:>10.2f}{res['MT-CNN'][-1]:>9.2f}")

    # figure
    fig, ax = plt.subplots(figsize=(8.5, 5))
    styles = {'single-MF': ('#1d3557', 'o'), 'multi-MF': ('#2a9d8f', 's'),
              'MT-CNN': ('#9d4edd', 'D')}
    for k, (col, mk) in styles.items():
        ax.semilogy(SNRS, res[k], marker=mk, color=col, lw=2.2, ms=7, label=k)
    ax.set_xlabel('per-tone SNR [dB]'); ax.set_ylabel('RMSE [mm] (log)')
    ax.set_title(f'Multi-tone CNN vs matched filters '
                 f'({n_tones} tones, level={EVAL_LEVEL})', fontweight='bold')
    ax.legend(fontsize=11); ax.grid(alpha=0.3, which='both')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'exp36_snr.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Saved -> {os.path.join(FIG, 'exp36_snr.png')}")

    with open(os.path.join(TAB, 'exp36_snr.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['SNR_dB', 'single_MF', 'multi_MF', 'MT_CNN'])
        for i, snr in enumerate(SNRS):
            w.writerow([snr, f"{res['single-MF'][i]:.4f}",
                        f"{res['multi-MF'][i]:.4f}", f"{res['MT-CNN'][i]:.4f}"])
    print(f"  Saved -> {os.path.join(TAB, 'exp36_snr.csv')}\nDone.")


if __name__ == '__main__':
    main()
