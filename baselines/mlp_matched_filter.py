"""
baselines/mlp_matched_filter.py
================================
Option 1 — amortized parameter estimation + analytic adaptive template.

A small MLP predicts the three physical parameters that the fixed
matched filter gets wrong under model mismatch:

    (β_min, φ_max, z)

from a single received snapshot. The AdaptiveMatchedFilter then rebuilds
the extended-finger template grid at the PREDICTED parameters and runs the
usual MF correlation + sub-pixel refinement. σ_f is omitted because the MF
normalises templates to unit norm, so any global RCS scale cancels.

Pipeline:
    Y[t]  →  ParamNet  →  (β̂, φ̂, ẑ)  →  rebuild template grid  →  MF locate

Public API:
    ParamNet                  - configurable MLP (depth/width)
    AdaptiveMatchedFilter     - wraps a trained ParamNet
    derive_finger_params      - permittivity/skin-depth → (β, φ, σ_f)
    make_param_dataset        - generate (snapshot → params) training data
    train_param_net           - train one ParamNet with early stopping
    hyperparameter_search     - grid search over depth/width/lr
"""

import sys, os, time, itertools
import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import uniform_filter1d

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import F0
from core.array import screen_bounds
from core.finger import (
    de, k as K0, a_x as A_X, a_y as A_Y,
    finger_footprint, complex_transmission,
    extended_steering_vector, extended_signal, z_f0)

torch.set_default_dtype(torch.float32)

# ── Physical constants for the parameter derivation ───────────────────────────
C_LIGHT = 3e8
EPS0    = 8.854e-12
OMEGA   = 2 * np.pi * F0

# ── Parameter ranges (cover the experiment-27 sweeps with margin) ─────────────
PARAM_RANGES = {
    'beta': (0.001, 0.55),     # β_min
    'phi':  (0.30, 10.0),      # φ_max [rad]
    'z':    (0.002, 0.025),    # finger height [m]
}
PARAM_KEYS = ['beta', 'phi', 'z']


def derive_finger_params(eps_r, sigma_t=15.0, d_finger=None):
    """
    Recompute (beta_min, phi_max, sigma_f, skin_depth) from skin
    permittivity and conductivity (same formulas as core/finger.py).
    If d_finger is None, the skin depth is used as the interaction depth.
    """
    eps_tilde = eps_r - 1j * sigma_t / (OMEGA * EPS0)
    n_tilde   = np.sqrt(eps_tilde)
    skin_depth = C_LIGHT / (OMEGA * abs(n_tilde.imag))
    d = skin_depth if d_finger is None else d_finger
    beta = np.exp(-2 * K0 * abs(n_tilde.imag) * d)
    phi  = K0 * (n_tilde.real - 1) * d
    sigf = abs((eps_tilde - 1) / (eps_tilde + 2)) ** 2
    return float(beta), float(phi), float(sigf), float(skin_depth)


# ══════════════════════════════════════════════════════════════════════════════
# Vectorised template-grid builder
# ══════════════════════════════════════════════════════════════════════════════

def build_template_grid(array_pos, grid_xy, k, sigma_f, a_x, a_y,
                        beta_min, phi_max, C, z):
    """
    Vectorised construction of the normalised extended-template matrix
    for every grid point at a given (beta_min, phi_max, z).

    array_pos : (S, 3)
    grid_xy   : (G, 2)  candidate (x, y) positions
    Returns   : (G, S) complex, unit-norm rows
    """
    G = len(grid_xy)
    Sn = len(array_pos)
    grid3 = np.concatenate([grid_xy, np.full((G, 1), z)], axis=1)   # (G,3)

    dx  = array_pos[None, :, 0] - grid3[:, None, 0]                 # (G,S)
    dy  = array_pos[None, :, 1] - grid3[:, None, 1]
    rho = np.exp(-dx**2 / (2*a_x**2) - dy**2 / (2*a_y**2))          # (G,S)

    beta  = 1.0 - rho * (1.0 - beta_min)
    phi   = rho * phi_max
    gamma = beta * np.exp(1j * phi)                                 # (G,S)

    diff = array_pos[None, :, :] - grid3[:, None, :]                # (G,S,3)
    r    = np.sqrt(np.sum(diff**2, axis=2))                         # (G,S)
    a    = sigma_f * rho * np.exp(-1j * 2 * k * r) / (r**2)         # (G,S)

    a_blocked = gamma * a                                           # (G,S)
    T = a_blocked @ C.T                                             # (G,S) = C @ row
    norms = np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    return T / norms


# ══════════════════════════════════════════════════════════════════════════════
# ParamNet — configurable MLP
# ══════════════════════════════════════════════════════════════════════════════

class ParamNet(nn.Module):
    """
    MLP mapping a (normalised) snapshot feature vector [Re(Y), Im(Y)]
    of dimension 2S → (β_min, φ_max, z).

    Output is a sigmoid scaled into PARAM_RANGES, guaranteeing physically
    valid predictions.

    Args:
        n_in        : input dim (= 2*S)
        hidden_dims : list of hidden layer widths, e.g. [128, 64]
        dropout     : dropout probability between hidden layers
        activation  : 'relu' | 'gelu' | 'tanh'
    """

    def __init__(self, n_in, hidden_dims=(128, 64), dropout=0.0,
                 activation='relu'):
        super().__init__()
        act = {'relu': nn.ReLU, 'gelu': nn.GELU, 'tanh': nn.Tanh}[activation]
        dims = [n_in] + list(hidden_dims)
        layers = []
        for i in range(len(dims) - 1):
            layers += [nn.Linear(dims[i], dims[i+1]), act()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(dims[-1], 3))
        self.net = nn.Sequential(*layers)

        lo = torch.tensor([PARAM_RANGES[k][0] for k in PARAM_KEYS])
        hi = torch.tensor([PARAM_RANGES[k][1] for k in PARAM_KEYS])
        self.register_buffer('lo', lo)
        self.register_buffer('hi', hi)

    def forward(self, x):
        raw = torch.sigmoid(self.net(x))            # (B, 3) in (0,1)
        return self.lo + raw * (self.hi - self.lo)  # scaled to ranges


# ── Feature extraction ────────────────────────────────────────────────────────

def snapshot_features(Y):
    """
    (N, S) or (S,) complex → real features, per-snapshot unit-norm
    (scale-invariant so σ_f scale is ignored).
    """
    Y = np.atleast_2d(Y)
    feat = np.concatenate([Y.real, Y.imag], axis=1)        # (N, 2S)
    norm = np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12
    return feat / norm


def normalize_params(P):
    """Physical params (N,3) → [0,1] for loss balancing."""
    lo = np.array([PARAM_RANGES[k][0] for k in PARAM_KEYS])
    hi = np.array([PARAM_RANGES[k][1] for k in PARAM_KEYS])
    return (P - lo) / (hi - lo)


# ══════════════════════════════════════════════════════════════════════════════
# AdaptiveMatchedFilter
# ══════════════════════════════════════════════════════════════════════════════

class AdaptiveMatchedFilter:
    """
    Matched filter that rebuilds templates at parameters predicted by a
    trained ParamNet, instead of using fixed nominal templates.

    Args:
        array_pos   : (S, 3)
        k           : wavenumber
        sigma_f     : RCS scale (cancels under normalisation; any value ok)
        a_x, a_y    : finger half-widths
        C           : coupling matrix
        param_net   : trained ParamNet
        grid_points : MF grid resolution
        Sx, Sy      : array dims
        smooth_bp   : temporal smoothing window for β,φ (0 = off).
                      z is left unsmoothed so per-step height jitter is tracked.
        refine      : parabolic sub-pixel refinement on/off
    """

    def __init__(self, array_pos, k, sigma_f, a_x, a_y, C, param_net,
                 grid_points=20, Sx=None, Sy=None, smooth_bp=15, refine=True):
        self.array_pos = array_pos
        self.k         = k
        self.sigma_f   = sigma_f
        self.a_x, self.a_y = a_x, a_y
        self.C         = C
        self.param_net = param_net.eval()
        self.gp        = grid_points
        self.smooth_bp = smooth_bp
        self.refine    = refine

        x_min, x_max, y_min, y_max = screen_bounds(Sx, Sy, de)
        gx = np.linspace(x_min, x_max, grid_points)
        gy = np.linspace(y_min, y_max, grid_points)
        XX, YY = np.meshgrid(gx, gy)
        self.grid_xy = np.stack([XX.ravel(), YY.ravel()], axis=1)   # (G,2)
        self.gx, self.gy = gx, gy

    # ── parameter prediction ──────────────────────────────────────────────
    def predict_params(self, Y):
        feats = snapshot_features(Y).astype(np.float32)
        with torch.no_grad():
            P = self.param_net(torch.from_numpy(feats)).cpu().numpy()  # (N,3)
        if self.smooth_bp and len(P) >= self.smooth_bp:
            P[:, 0] = uniform_filter1d(P[:, 0], size=self.smooth_bp)
            P[:, 1] = uniform_filter1d(P[:, 1], size=self.smooth_bp)
        return P

    # ── localisation ──────────────────────────────────────────────────────
    def _locate_one(self, y, beta, phi, z):
        Tn = build_template_grid(self.array_pos, self.grid_xy, self.k,
                                 self.sigma_f, self.a_x, self.a_y,
                                 beta, phi, self.C, z)
        sc = np.abs(Tn.conj() @ y) ** 2
        b  = int(np.argmax(sc))
        gp = self.gp
        bi, bj = b // gp, b % gp
        xi, yi = self.gx[bj], self.gy[bi]
        if self.refine and 1 <= bi < gp-1 and 1 <= bj < gp-1:
            Sm = sc.reshape(gp, gp)
            dxd = 2*(2*Sm[bi,bj]-Sm[bi,bj-1]-Sm[bi,bj+1])
            dyd = 2*(2*Sm[bi,bj]-Sm[bi-1,bj]-Sm[bi+1,bj])
            if abs(dxd) > 1e-30:
                xi += np.clip((Sm[bi,bj+1]-Sm[bi,bj-1])/dxd, -0.5, 0.5)*(self.gx[1]-self.gx[0])
            if abs(dyd) > 1e-30:
                yi += np.clip((Sm[bi+1,bj]-Sm[bi-1,bj])/dyd, -0.5, 0.5)*(self.gy[1]-self.gy[0])
        return np.array([xi, yi])

    def _locate_with_params(self, Y, P):
        """Localize each snapshot using the per-snapshot params in P (N,3)."""
        pred = np.zeros((len(Y), 2))
        for t in range(len(Y)):
            beta, phi, z = P[t]
            pred[t] = self._locate_one(Y[t], beta, phi, z)
        return pred

    def locate_trajectory(self, Y):
        """Localize using ParamNet-predicted params. Returns (pred, P_pred)."""
        P = self.predict_params(Y)
        return self._locate_with_params(Y, P), P

    def locate_trajectory_oracle(self, Y, P_true):
        """
        Oracle ceiling: localize using the KNOWN true params instead of the
        network's predictions. P_true is (N,3) or (3,) (broadcast over time).
        Isolates the upper bound of the adaptive approach from estimator error.
        """
        P_true = np.atleast_2d(np.asarray(P_true, dtype=float))
        if len(P_true) == 1:
            P_true = np.repeat(P_true, len(Y), axis=0)
        return self._locate_with_params(Y, P_true)


# ══════════════════════════════════════════════════════════════════════════════
# Training-data generation
# ══════════════════════════════════════════════════════════════════════════════

def make_param_dataset(array_pos, C, n_samples, sn2, seed=0,
                       eps_r_range=(8.0, 33.0),
                       depth_range_mm=(0.5, 5.0),
                       z_range_mm=(3.0, 22.0), Sx=None, Sy=None):
    """
    Generate (snapshot → params) supervised data.

    For each sample: random skin permittivity, skin depth, finger height,
    and finger (x, y) position; derive (β, φ, σ_f); simulate one noisy
    snapshot. Label = (β, φ, z).
    """
    rng = np.random.default_rng(seed)
    x_min, x_max, y_min, y_max = screen_bounds(Sx, Sy, de)

    X = np.zeros((n_samples, 2 * S), dtype=np.float32)
    P = np.zeros((n_samples, 3), dtype=np.float32)

    for i in range(n_samples):
        eps_r = rng.uniform(*eps_r_range)
        d     = rng.uniform(*depth_range_mm) * 1e-3
        z     = rng.uniform(*z_range_mm) * 1e-3
        beta, phi, sigf, _ = derive_finger_params(eps_r, d_finger=d)

        x = rng.uniform(x_min * 0.85, x_max * 0.85)
        y = rng.uniform(y_min * 0.85, y_max * 0.85)
        pos = np.array([x, y, z])

        y_sig, _, _, _ = extended_signal(array_pos, pos, K0, sigf,
                                         A_X, A_Y, beta, phi, C, sn2)
        X[i] = snapshot_features(y_sig)[0]
        P[i] = [beta, phi, z]

    return X, P


# ══════════════════════════════════════════════════════════════════════════════
# Training
# ══════════════════════════════════════════════════════════════════════════════

def train_param_net(X_tr, P_tr, X_val, P_val,
                    hidden_dims=(128, 64), lr=1e-3, dropout=0.0,
                    activation='relu', epochs=300, batch=128,
                    weight_decay=1e-5, patience=30, verbose=False,
                    seed=0):
    """
    Train a ParamNet. Loss is MSE on NORMALISED params (so β, φ, z are
    balanced). Early stopping on validation loss. Returns (net, history).
    """
    torch.manual_seed(seed); np.random.seed(seed)

    Xtr = torch.from_numpy(X_tr.astype(np.float32))
    Ptr = torch.from_numpy(normalize_params(P_tr).astype(np.float32))
    Xva = torch.from_numpy(X_val.astype(np.float32))
    Pva = torch.from_numpy(normalize_params(P_val).astype(np.float32))

    net = ParamNet(X_tr.shape[1], hidden_dims=hidden_dims,
                   dropout=dropout, activation=activation)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    lo = net.lo.numpy(); hi = net.hi.numpy()

    def norm_out(P_phys):
        return (P_phys - lo) / (hi - lo)

    best_val = np.inf; best_state = None; bad = 0
    hist = {'train': [], 'val': []}
    n = len(Xtr)

    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i+batch]
            opt.zero_grad()
            pred = net(Xtr[idx])
            pred_norm = (pred - net.lo) / (net.hi - net.lo)
            loss = loss_fn(pred_norm, Ptr[idx])
            loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        tr = tot / n

        net.eval()
        with torch.no_grad():
            pv = net(Xva)
            pv_norm = (pv - net.lo) / (net.hi - net.lo)
            vl = loss_fn(pv_norm, Pva).item()
        hist['train'].append(tr); hist['val'].append(vl)

        if vl < best_val - 1e-6:
            best_val = vl
            best_state = {kk: v.clone() for kk, v in net.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
        if verbose and ep % 25 == 0:
            print(f"      ep {ep:3d}  train {tr:.5f}  val {vl:.5f}")

    if best_state is not None:
        net.load_state_dict(best_state)
    return net, hist, best_val


# ══════════════════════════════════════════════════════════════════════════════
# Hyperparameter search
# ══════════════════════════════════════════════════════════════════════════════

def default_search_space():
    return {
        'hidden_dims': [(64,), (128, 64), (256, 128), (256, 128, 64)],
        'lr':          [3e-3, 1e-3, 3e-4],
        'dropout':     [0.0, 0.1],
        'activation':  ['relu'],
    }


def hyperparameter_search(X_tr, P_tr, X_val, P_val,
                          search_space=None, epochs=200, batch=128,
                          patience=25, verbose=True, seed=0):
    """
    Grid search over network depth/width/lr/dropout. Selects the config
    with lowest validation MSE on normalised params.

    Returns (best_net, best_cfg, all_results) where all_results is a list
    of (cfg, val_mse) sorted ascending.
    """
    if search_space is None:
        search_space = default_search_space()

    keys = list(search_space.keys())
    combos = list(itertools.product(*[search_space[k] for k in keys]))

    print(f"  [HP search] {len(combos)} configurations")
    results = []
    best_net, best_cfg, best_val = None, None, np.inf

    for i, combo in enumerate(combos):
        cfg = dict(zip(keys, combo))
        t0 = time.time()
        net, _, val = train_param_net(
            X_tr, P_tr, X_val, P_val,
            hidden_dims=cfg['hidden_dims'], lr=cfg['lr'],
            dropout=cfg['dropout'], activation=cfg['activation'],
            epochs=epochs, batch=batch, patience=patience,
            verbose=False, seed=seed)
        results.append((cfg, val))
        flag = ''
        if val < best_val:
            best_val, best_net, best_cfg = val, net, cfg
            flag = '  <-- best'
        if verbose:
            print(f"    [{i+1:2d}/{len(combos)}] {str(cfg):<70s} "
                  f"val={val:.5f}  ({time.time()-t0:.1f}s){flag}")

    results.sort(key=lambda r: r[1])
    print(f"\n  Best config: {best_cfg}  (val MSE {best_val:.5f})")
    return best_net, best_cfg, results


def save_param_net(net, cfg, path):
    torch.save({'state_dict': net.state_dict(), 'cfg': cfg,
                'param_ranges': PARAM_RANGES}, path)


def load_param_net(path, n_in=2, S=49):
    n_in = n_in * S
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    cfg = ckpt['cfg']
    net = ParamNet(n_in, hidden_dims=cfg['hidden_dims'],
                   dropout=cfg.get('dropout', 0.0),
                   activation=cfg.get('activation', 'relu'))
    net.load_state_dict(ckpt['state_dict'])
    net.eval()
    return net, cfg
