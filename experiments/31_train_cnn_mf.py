"""
experiments/train_cnn_mf.py
============================
Trains the CNN parameter network for the adaptive matched filter and
saves it to checkpoints/cnn_param_net.pt.

Reuses the same simulated (signal -> parameters) dataset generator as the
MLP variant, so the only difference is the network architecture.

Usage:
    python experiments/train_cnn_mf.py            # full HP search
    python experiments/train_cnn_mf.py --quick    # single config, fast
"""

import sys, os, time, argparse
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')

import torch
from config import SX, SY, EPSILON, RANDOM_SEED, TRAIN_SNR_DB
from core.array import build_array, build_coupling_matrix
from core.finger import (
    simulate_extended, sigma_f_phys, a_x, a_y,
    beta_min, phi_max, k as k0, de, N, z_f0)
from baselines.mlp_matched_filter import make_param_dataset
from baselines.cnn_matched_filter import (
    train_cnn_param_net, hyperparameter_search_cnn,
    save_cnn_param_net, default_cnn_search_space)

CKPT_DIR = os.path.join(_ROOT, 'checkpoints')
os.makedirs(CKPT_DIR, exist_ok=True)
np.random.seed(RANDOM_SEED)

Sx = 7
Sy = 7
S = Sx * Sy

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--out', type=str,
                    default=os.path.join(CKPT_DIR, 'cnn_param_net.pt'))
    args = ap.parse_args()

    print("=" * 60)
    print("  Training CNN parameter network (adaptive MF)")
    print("=" * 60)

    array_pos = build_array(Sx, Sy, de)
    C_mat     = build_coupling_matrix(array_pos, k0, EPSILON)

    # Noise level at training SNR (matches other experiments)
    trajx = np.stack([np.linspace(-0.01, 0.01, N),
                      np.linspace(-0.01, 0.01, N),
                      np.full(N, z_f0)], axis=1)
    Y0, _, _ = simulate_extended(trajx, array_pos, k0, sigma_f_phys,
                                 a_x, a_y, beta_min, phi_max, C_mat, 0.0)
    P_signal = float(np.mean(np.abs(Y0)**2))
    sn2 = P_signal / (10 ** (TRAIN_SNR_DB / 10))
    print(f"  P_signal={P_signal:.3e}, sn2={sn2:.3e} @ {TRAIN_SNR_DB} dB")

    n_tr, n_va = (4000, 1000) if not args.quick else (1500, 400)
    print(f"\n  Generating dataset (train {n_tr}, val {n_va}) ...")
    t0 = time.time()
    X_tr, P_tr = make_param_dataset(array_pos, C_mat, n_tr, sn2, seed=1, Sx=Sx, Sy=Sy)
    X_va, P_va = make_param_dataset(array_pos, C_mat, n_va, sn2, seed=2, Sx=Sx, Sy=Sy)
    print(f"  Done ({time.time()-t0:.1f}s). Feature dim = {X_tr.shape[1]}")

    if args.quick:
        print("\n  [quick] training single CNN config ...")
        net, _, val = train_cnn_param_net(
            X_tr, P_tr, X_va, P_va,
            conv_channels=(32, 64), fc_hidden=(128,),
            dropout=0.1, pool='avg', lr=1e-3,
            epochs=200, patience=25, verbose=True)
        cfg = {'conv_channels': (32, 64), 'fc_hidden': (128,),
               'lr': 1e-3, 'dropout': 0.1, 'pool': 'avg'}
        print(f"  val MSE {val:.5f}")
    else:
        print("\n  CNN hyperparameter search ...")
        net, cfg, _ = hyperparameter_search_cnn(
            X_tr, P_tr, X_va, P_va,
            search_space=default_cnn_search_space(),
            epochs=200, patience=25, verbose=True)

    save_cnn_param_net(net, cfg, args.out)
    print(f"\n  Saved CNN ParamNet -> {args.out}")

    # Validation MAE per parameter
    with torch.no_grad():
        Pp = net(torch.from_numpy(X_va.astype(np.float32))).numpy()
    mae = np.mean(np.abs(Pp - P_va), axis=0)
    print(f"  Val MAE: beta={mae[0]:.4f}, phi={mae[1]:.3f} rad, "
          f"z={mae[2]*1e3:.2f} mm")
    print(f"  (config: {cfg})")
    print("\nDone.")


if __name__ == '__main__':
    main()
