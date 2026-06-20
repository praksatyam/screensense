"""
baselines/multitone_cnn.py
==========================
Direct multi-tone CNN position regressor (the new localization technique).

Reads the multi-tone snapshot cube (2*n_tones channels of S_y x S_x:
real/imag per tone, per-tone unit-normalised) and predicts (x, y) directly.
Architecture matches the trainer in experiments/36_multitone_cnn.py, so its
saved checkpoint loads here for use in the comparison experiments.
"""

import numpy as np
import torch
import torch.nn as nn


class MultiToneCNN(nn.Module):
    def __init__(self, n_tones, Sx, Sy, x_max, y_max,
                 conv=(32, 64), fc=128, dropout=0.1):
        super().__init__()
        self.Sx, self.Sy, self.S = Sx, Sy, Sx * Sy
        layers, ch = [], 2 * n_tones
        for c_ in conv:
            layers += [nn.Conv2d(ch, c_, 3, padding=1), nn.ReLU()]
            ch = c_
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(ch * self.S, fc), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(fc, 2))
        self.register_buffer('lo', torch.tensor([-x_max, -y_max]))
        self.register_buffer('hi', torch.tensor([x_max, y_max]))

    def forward(self, x):
        raw = torch.sigmoid(self.head(self.conv(x)))
        return self.lo + raw * (self.hi - self.lo)


def cube_features(cube_t, Sx, Sy):
    """cube_t: (n_tones, S) complex -> (2*n_tones, Sy, Sx) float32, per-tone unit-norm."""
    S = Sx * Sy
    chans = []
    for Y in cube_t:
        v = np.concatenate([Y.real, Y.imag])
        v = v / (np.linalg.norm(v) + 1e-12)
        chans.append(v[:S].reshape(Sy, Sx))
        chans.append(v[S:].reshape(Sy, Sx))
    return np.stack(chans).astype(np.float32)


def load_multitone_cnn(path, Sx, Sy, x_max, y_max):
    """Load a checkpoint saved by 36_multitone_cnn.py (or its array-size variant)."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    net = MultiToneCNN(ck['n_tones'], Sx, Sy, x_max, y_max)
    net.load_state_dict(ck['state_dict'])
    net.eval()
    return net, ck
