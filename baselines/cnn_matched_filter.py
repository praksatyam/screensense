"""
baselines/cnn_matched_filter.py
================================
CNN variant of the adaptive matched filter's parameter network.

Instead of flattening the snapshot into a vector (as the MLP does), this
network reshapes it back into a 2-channel image — real and imaginary
parts laid out on the physical S_y x S_x array grid — and processes it
with 2D convolutions. This preserves the spatial correlation between
neighbouring elements: the blockage "dip" under the finger, and the way
the pattern spreads and weakens as the finger rises, are local spatial
features a convolution can read directly.

Design:
  - Input is the SAME flat feature vector [Re y ; Im y] / ||y|| produced
    by snapshot_features(), so this net is a drop-in replacement for the
    MLP inside AdaptiveMatchedFilter. It reshapes internally to
    (2, S_y, S_x); nothing is "flattened" before the convolutions.
  - A few 3x3 conv layers extract spatial features, followed by global
    pooling (the predicted parameters are independent of WHERE the finger
    is, so position is pooled away) and a small fully-connected head.
  - Output is sigmoid-scaled into the physical parameter ranges, exactly
    as the MLP, predicting (beta_min, phi_max, z).

Public API mirrors mlp_matched_filter.py:
    CNNParamNet, train_cnn_param_net, hyperparameter_search_cnn,
    save_cnn_param_net, load_cnn_param_net, default_cnn_search_space
The AdaptiveMatchedFilter class is reused unchanged.
"""

import sys, os, time, itertools
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


from baselines.mlp_matched_filter import (
    PARAM_RANGES, PARAM_KEYS, normalize_params,
    AdaptiveMatchedFilter)  # reused

torch.set_default_dtype(torch.float32)


# ══════════════════════════════════════════════════════════════════════════════
# CNN parameter network
# ══════════════════════════════════════════════════════════════════════════════

class CNNParamNet(nn.Module):
    """
    Maps the flat feature vector [Re y ; Im y] (dim 2S) to the three
    physical parameters, by reshaping internally to a (2, S_y, S_x) image
    and applying 2D convolutions.

    Args:
        Sx, Sy        : array dimensions (image is S_y x S_x)
        conv_channels : tuple of conv output channels, e.g. (32, 64)
        fc_hidden     : tuple of fully-connected widths after pooling
        kernel        : conv kernel size (odd; padded to keep size)
        dropout       : dropout in the FC head
        activation    : 'relu' | 'gelu'
        pool          : 'avg' | 'max' | 'flatten'  (spatial aggregation)
    """

    def __init__(self, Sx=None, Sy=None, conv_channels=(32, 64),
                 fc_hidden=(128,), kernel=3, dropout=0.1,
                 activation='relu', pool='avg'):
        super().__init__()
        self.Sx, self.Sy = Sx, Sy
        self.S = Sx * Sy
        act = {'relu': nn.ReLU, 'gelu': nn.GELU}[activation]

        conv = []
        in_ch = 2
        for ch in conv_channels:
            conv += [nn.Conv2d(in_ch, ch, kernel, padding=kernel // 2), act()]
            in_ch = ch
        self.conv = nn.Sequential(*conv)

        self.pool_mode = pool
        if pool == 'avg':
            self.pool = nn.AdaptiveAvgPool2d(1); feat_dim = in_ch
        elif pool == 'max':
            self.pool = nn.AdaptiveMaxPool2d(1); feat_dim = in_ch
        else:  # flatten — keeps spatial detail at the cost of more weights
            self.pool = None;                    feat_dim = in_ch * self.S

        fc = []
        d = feat_dim
        for h in fc_hidden:
            fc += [nn.Linear(d, h), act()]
            if dropout > 0:
                fc.append(nn.Dropout(dropout))
            d = h
        fc.append(nn.Linear(d, 3))
        self.fc = nn.Sequential(*fc)

        lo = torch.tensor([PARAM_RANGES[k][0] for k in PARAM_KEYS])
        hi = torch.tensor([PARAM_RANGES[k][1] for k in PARAM_KEYS])
        self.register_buffer('lo', lo)
        self.register_buffer('hi', hi)

    def forward(self, x):                       # x: (B, 2S) flat features
        B = x.shape[0]
        real = x[:, :self.S].reshape(B, 1, self.Sy, self.Sx)
        imag = x[:, self.S:].reshape(B, 1, self.Sy, self.Sx)
        img  = torch.cat([real, imag], dim=1)   # (B, 2, S_y, S_x)
        h = self.conv(img)
        h = self.pool(h).flatten(1) if self.pool is not None else h.flatten(1)
        raw = torch.sigmoid(self.fc(h))          # (B, 3) in (0,1)
        return self.lo + raw * (self.hi - self.lo)


# ══════════════════════════════════════════════════════════════════════════════
# Training
# ══════════════════════════════════════════════════════════════════════════════

def train_cnn_param_net(X_tr, P_tr, X_val, P_val,
                        conv_channels=(32, 64), fc_hidden=(128,),
                        kernel=3, dropout=0.1, pool='avg',
                        activation='relu', lr=1e-3, epochs=300, batch=128,
                        weight_decay=1e-5, patience=30, verbose=False,
                        seed=0):
    """Train one CNNParamNet. MSE on normalised params, Adam, early stop."""
    torch.manual_seed(seed); np.random.seed(seed)

    Xtr = torch.from_numpy(X_tr.astype(np.float32))
    Ptr = torch.from_numpy(normalize_params(P_tr).astype(np.float32))
    Xva = torch.from_numpy(X_val.astype(np.float32))
    Pva = torch.from_numpy(normalize_params(P_val).astype(np.float32))

    net = CNNParamNet(conv_channels=conv_channels, fc_hidden=fc_hidden,
                      kernel=kernel, dropout=dropout, pool=pool,
                      activation=activation)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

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
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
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

def default_cnn_search_space():
    return {
        'conv_channels': [(16, 32), (32, 64), (32, 64, 128)],
        'fc_hidden':     [(128,), (256, 128)],
        'lr':            [1e-3, 3e-4],
        'dropout':       [0.0, 0.1],
        'pool':          ['avg'],
    }


def hyperparameter_search_cnn(X_tr, P_tr, X_val, P_val,
                              search_space=None, epochs=200, batch=128,
                              patience=25, verbose=True, seed=0):
    """Grid search over CNN architecture; pick lowest validation MSE."""
    if search_space is None:
        search_space = default_cnn_search_space()
    keys = list(search_space.keys())
    combos = list(itertools.product(*[search_space[k] for k in keys]))

    print(f"  [CNN HP search] {len(combos)} configurations")
    results = []
    best_net, best_cfg, best_val = None, None, np.inf

    for i, combo in enumerate(combos):
        cfg = dict(zip(keys, combo))
        t0 = time.time()
        net, _, val = train_cnn_param_net(
            X_tr, P_tr, X_val, P_val,
            conv_channels=cfg['conv_channels'], fc_hidden=cfg['fc_hidden'],
            lr=cfg['lr'], dropout=cfg['dropout'], pool=cfg['pool'],
            epochs=epochs, batch=batch, patience=patience,
            verbose=False, seed=seed)
        results.append((cfg, val))
        flag = ''
        if val < best_val:
            best_val, best_net, best_cfg = val, net, cfg
            flag = '  <-- best'
        if verbose:
            print(f"    [{i+1:2d}/{len(combos)}] {str(cfg):<74s} "
                  f"val={val:.5f}  ({time.time()-t0:.1f}s){flag}")

    results.sort(key=lambda r: r[1])
    print(f"\n  Best CNN config: {best_cfg}  (val MSE {best_val:.5f})")
    return best_net, best_cfg, results


# ══════════════════════════════════════════════════════════════════════════════
# Persistence
# ══════════════════════════════════════════════════════════════════════════════

def save_cnn_param_net(net, cfg, path):
    torch.save({'state_dict': net.state_dict(), 'cfg': cfg,
                'kind': 'cnn', 'param_ranges': PARAM_RANGES}, path)


def load_cnn_param_net(path):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    cfg = ckpt['cfg']
    net = CNNParamNet(conv_channels=cfg['conv_channels'],
                      fc_hidden=cfg['fc_hidden'],
                      dropout=cfg.get('dropout', 0.0),
                      pool=cfg.get('pool', 'avg'))
    net.load_state_dict(ckpt['state_dict'])
    net.eval()
    return net, cfg
