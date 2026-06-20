"""
experiments/train_multitone_arraysizes.py
==========================================
Train one multi-tone CNN per array size (the MT-CNN's input dimension depends
on Sx*Sy, so each size needs its own model). Same recipe as
36_multitone_cnn.py: SNR augmentation + perturbation augmentation.

Saves checkpoints/multitone_cnn_{Sx}x{Sy}.pt for the array sweep (exp 38).

Usage:
  python experiments/train_multitone_arraysizes.py
  python experiments/train_multitone_arraysizes.py --quick
  python experiments/train_multitone_arraysizes.py --sizes 5 7 10 14
  python experiments/train_multitone_arraysizes.py --sizes 5 7 10 14 27   # 27 is slow
"""

import sys, os, time, argparse
import numpy as np
import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')

from config import EPSILON, RANDOM_SEED
from core.array import build_array, build_coupling_matrix
from core.finger import (simulate_extended, sigma_f_phys, a_x, a_y,
                         beta_min, phi_max, lam, de, z_f0)
from baselines.mlp_matched_filter import derive_finger_params
from baselines.multitone_cnn import MultiToneCNN, cube_features

CKPT = os.path.join(_ROOT, 'checkpoints')
os.makedirs(CKPT, exist_ok=True)
np.random.seed(RANDOM_SEED); torch.manual_seed(RANDOM_SEED)

c   = 3e8
f0  = c / lam
EPS_NOM, D_NOM = 17.5, 1.533e-3
SNR_LO, SNR_HI = -5.0, 30.0
LEVEL_MAX      = 0.6
Z_JIT          = 6e-3


def setup_size(Sx, Sy, freqs):
    array_pos = build_array(Sx, Sy, de)
    cmats = [build_coupling_matrix(array_pos, 2*np.pi*f/c, EPSILON) for f in freqs]
    return array_pos, cmats, (Sx-1)/2*de, (Sy-1)/2*de


def sim_snapshot(pos3, eps, d, snr, array_pos, freqs, cmats, S, rng):
    bt0, ph0, sf, _ = derive_finger_params(eps, d_finger=d)
    traj = np.array([pos3]); cube = np.empty((len(freqs), S), dtype=complex)
    for j, f in enumerate(freqs):
        s = f/f0
        Y0, _, _ = simulate_extended(traj, array_pos, 2*np.pi*f/c, sf, a_x, a_y,
                                     bt0**s, ph0*s, cmats[j], 0.0)
        P = np.mean(np.abs(Y0)**2); sn2 = P/(10**(snr/10))
        noise = (rng.standard_normal(Y0.shape) +
                 1j*rng.standard_normal(Y0.shape)) * np.sqrt(sn2/2)
        cube[j] = (Y0 + noise)[0]
    return cube


def make_dataset(n, Sx, Sy, array_pos, freqs, cmats, XM, YM, seed):
    S = Sx*Sy; rng = np.random.default_rng(seed)
    X = np.empty((n, 2*len(freqs), Sy, Sx), dtype=np.float32)
    Y = np.empty((n, 2), dtype=np.float32)
    for i in range(n):
        x = rng.uniform(-0.85*XM, 0.85*XM); y = rng.uniform(-0.85*YM, 0.85*YM)
        lvl = rng.uniform(0.0, LEVEL_MAX)
        eps = np.clip(EPS_NOM + rng.normal(0, lvl*8.0), 6., 35.)
        dd  = np.clip(D_NOM   + rng.normal(0, lvl*1.5e-3), 0.4e-3, 6e-3)
        z   = np.clip(z_f0 + rng.normal(0, lvl*Z_JIT), 2e-3, 24e-3)
        snr = rng.uniform(SNR_LO, SNR_HI)
        cube = sim_snapshot([x, y, z], eps, dd, snr, array_pos, freqs, cmats, S, rng)
        X[i] = cube_features(cube, Sx, Sy); Y[i] = [x, y]
    return X, Y


def train(net, Xtr, Ytr, Xva, Yva, lr=1e-3, epochs=250, batch=128, patience=30, wd=1e-5):
    lo, hi = net.lo.numpy(), net.hi.numpy()
    norm = lambda P: (P - lo) / (hi - lo)
    Xt = torch.from_numpy(Xtr); Yt = torch.from_numpy(norm(Ytr).astype(np.float32))
    Xv = torch.from_numpy(Xva); Yv = torch.from_numpy(norm(Yva).astype(np.float32))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.MSELoss(); best, best_state, bad = np.inf, None, 0
    nn_ = len(Xt)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(nn_)
        for i in range(0, nn_, batch):
            idx = perm[i:i+batch]; opt.zero_grad()
            pn = (net(Xt[idx]) - net.lo) / (net.hi - net.lo)
            loss = lossf(pn, Yt[idx]); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = lossf((net(Xv)-net.lo)/(net.hi-net.lo), Yv).item()
        if vl < best - 1e-7:
            best = vl; best_state = {k: v.clone() for k, v in net.state_dict().items()}; bad = 0
        else:
            bad += 1
            if bad >= patience: break
    if best_state: net.load_state_dict(best_state)
    return net, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--sizes', type=int, nargs='+', default=[5, 7, 10, 14, 27])
    ap.add_argument('--tones', type=int, default=3)
    ap.add_argument('--band', type=float, default=2e9)
    args = ap.parse_args()

    freqs = np.linspace(f0 - args.band/2, f0 + args.band/2, args.tones)
    n_tr, n_va = (4000, 1000) if not args.quick else (1200, 300)
    epochs = 250 if not args.quick else 120
    print(f"  tones={args.tones} over {args.band/1e9:.1f} GHz; sizes={args.sizes}")

    for Sx in args.sizes:
        Sy = Sx; S = Sx*Sy
        t0 = time.time()
        array_pos, cmats, XM, YM = setup_size(Sx, Sy, freqs)
        print(f"\n  [{Sx}x{Sy}] generating data (S={S}) ...", flush=True)
        Xtr, Ytr = make_dataset(n_tr, Sx, Sy, array_pos, freqs, cmats, XM, YM, seed=10+Sx)
        Xva, Yva = make_dataset(n_va, Sx, Sy, array_pos, freqs, cmats, XM, YM, seed=20+Sx)
        net = MultiToneCNN(args.tones, Sx, Sy, XM, YM)
        net, val = train(net, Xtr, Ytr, Xva, Yva, epochs=epochs)
        path = os.path.join(CKPT, f'multitone_cnn_{Sx}x{Sy}.pt')
        torch.save({'state_dict': net.state_dict(), 'n_tones': args.tones,
                    'band': args.band, 'freqs': freqs, 'Sx': Sx, 'Sy': Sy}, path)
        print(f"  [{Sx}x{Sy}] val {val:.5f}  ({time.time()-t0:.0f}s)  -> {os.path.basename(path)}")
    print("\nDone.")


if __name__ == '__main__':
    main()
