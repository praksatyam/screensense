"""
experiments/train_cnn_arraysizes.py
====================================
Trains and saves a CNN parameter network for each array size, since the
MF-CNN reshapes the snapshot into an S_y x S_x image and therefore needs
a model whose `forward` reshape matches the array.

Array sizes trained: 5x5, 7x7, 10x10, 14x14, 27x27 (square).

Each checkpoint stores Sx, Sy alongside the weights so it can be rebuilt
correctly at evaluation time. (Thanks to global average pooling, the
weight shapes are identical across sizes; only the reshape differs.)
Saved as: checkpoints/cnn_param_net_{Sx}x{Sy}.pt

Usage:
  python experiments/train_cnn_arraysizes.py
  python experiments/train_cnn_arraysizes.py --quick
  python experiments/train_cnn_arraysizes.py --sizes 5 7 10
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

from config import EPSILON, RANDOM_SEED, TRAIN_SNR_DB
from core.array import build_array, build_coupling_matrix
from core.finger import (
    simulate_extended, sigma_f_phys, a_x, a_y, k as k0, de)
from baselines.mlp_matched_filter import (
    derive_finger_params, snapshot_features, normalize_params,
    PARAM_RANGES, PARAM_KEYS)
from baselines.cnn_matched_filter import CNNParamNet

CKPT = os.path.join(_ROOT, 'checkpoints')
os.makedirs(CKPT, exist_ok=True)
np.random.seed(RANDOM_SEED)

# Fixed architecture (the config selected for 7x7); reused for all sizes
CONV, FC, DROPOUT, POOL, LR = (32, 64), (128,), 0.1, 'avg', 1e-3

ALL_SIZES = [5, 7, 10, 14, 27]

# Parameter sampling ranges for training examples
EPS_LO, EPS_HI   = 8.0, 33.0
D_LO,  D_HI      = 0.5e-3, 5.0e-3
Z_LO,  Z_HI      = 3.0e-3, 22.0e-3


def make_dataset(array_pos, C_mat, Sx, Sy, n, snr_db, seed):
    """Self-contained (signal -> parameters) generator for one array size.
    Each example: random tissue/height/position -> one noisy snapshot ->
    flat normalized features, labelled with (beta_min, phi_max, z)."""
    rng = np.random.default_rng(seed)
    xm = (Sx - 1) / 2 * de
    ym = (Sy - 1) / 2 * de
    X = np.empty((n, 2 * Sx * Sy), dtype=np.float32)
    P = np.empty((n, 3), dtype=np.float32)
    for i in range(n):
        eps = rng.uniform(EPS_LO, EPS_HI)
        d   = rng.uniform(D_LO, D_HI)
        z   = rng.uniform(Z_LO, Z_HI)
        x   = rng.uniform(-xm, xm)
        y   = rng.uniform(-ym, ym)
        bt, ph, sf, _ = derive_finger_params(eps, d_finger=d)
        traj = np.array([[x, y, z]])
        Y0, _, _ = simulate_extended(traj, array_pos, k0, sf, a_x, a_y,
                                     bt, ph, C_mat, 0.0)
        Pw = float(np.mean(np.abs(Y0) ** 2))
        sn2 = Pw / (10 ** (snr_db / 10))
        noise = (rng.standard_normal(Y0.shape) +
                 1j * rng.standard_normal(Y0.shape)) * np.sqrt(sn2 / 2)
        X[i] = snapshot_features(Y0 + noise)[0]
        P[i] = [bt, ph, z]
    return X, P


def train_one(net, X_tr, P_tr, X_va, P_va, lr, epochs, batch, patience,
              wd=1e-5, seed=0):
    torch.manual_seed(seed)
    Xtr = torch.from_numpy(X_tr)
    Ptr = torch.from_numpy(normalize_params(P_tr).astype(np.float32))
    Xva = torch.from_numpy(X_va)
    Pva = torch.from_numpy(normalize_params(P_va).astype(np.float32))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.MSELoss()
    best, best_state, bad = np.inf, None, 0
    n = len(Xtr)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            pred = net(Xtr[idx])
            pn = (pred - net.lo) / (net.hi - net.lo)
            loss = loss_fn(pn, Ptr[idx])
            loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            pv = net(Xva)
            pvn = (pv - net.lo) / (net.hi - net.lo)
            vl = loss_fn(pvn, Pva).item()
        if vl < best - 1e-6:
            best = vl
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, best


def save_ckpt(net, cfg, Sx, Sy, path):
    torch.save({'state_dict': net.state_dict(), 'cfg': cfg,
                'Sx': Sx, 'Sy': Sy, 'kind': 'cnn',
                'param_ranges': PARAM_RANGES}, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--sizes', type=int, nargs='+', default=ALL_SIZES)
    args = ap.parse_args()

    n_tr, n_va = (2500, 600) if not args.quick else (900, 250)
    epochs, patience = (200, 25) if not args.quick else (120, 20)

    cfg = {'conv_channels': CONV, 'fc_hidden': FC,
           'lr': LR, 'dropout': DROPOUT, 'pool': POOL}

    print("=" * 64)
    print("  Training CNN parameter networks per array size")
    print(f"  Sizes: {args.sizes}   (train {n_tr}, val {n_va})")
    print("=" * 64)

    for sz in args.sizes:
        Sx = Sy = sz
        t0 = time.time()
        print(f"\n  --- {Sx}x{Sy}  (S={Sx*Sy}) ---")
        array_pos = build_array(Sx, Sy, de)
        C_mat = build_coupling_matrix(array_pos, k0, EPSILON)

        X_tr, P_tr = make_dataset(array_pos, C_mat, Sx, Sy, n_tr,
                                  TRAIN_SNR_DB, seed=1)
        X_va, P_va = make_dataset(array_pos, C_mat, Sx, Sy, n_va,
                                  TRAIN_SNR_DB, seed=2)
        print(f"      dataset built ({time.time()-t0:.1f}s), "
              f"feature dim={X_tr.shape[1]}")

        net = CNNParamNet(Sx=Sx, Sy=Sy, conv_channels=CONV, fc_hidden=FC,
                          dropout=DROPOUT, pool=POOL)
        net, val = train_one(net, X_tr, P_tr, X_va, P_va,
                             lr=LR, epochs=epochs, batch=128,
                             patience=patience)

        path = os.path.join(CKPT, f'cnn_param_net_{Sx}x{Sy}.pt')
        save_ckpt(net, cfg, Sx, Sy, path)

        with torch.no_grad():
            Pp = net(torch.from_numpy(X_va)).numpy()
        mae = np.mean(np.abs(Pp - P_va), axis=0)
        print(f"      val MSE {val:.5f} | MAE beta={mae[0]:.4f}, "
              f"phi={mae[1]:.3f} rad, z={mae[2]*1e3:.2f} mm")
        print(f"      saved -> {os.path.basename(path)}  "
              f"({time.time()-t0:.1f}s total)")

    print("\nDone.")


if __name__ == '__main__':
    main()
