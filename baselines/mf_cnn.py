"""
baselines/mf_cnn.py  (v3 — observation residual correction)
=============================================================
Hybrid localiser: MF first estimate + CNN correction from observation residual.

ROOT CAUSE ANALYSIS OF V1/V2 FAILURES
──────────────────────────────────────
V1: Raw score map → CNN predicts absolute position.
    CNN learned to find the peak (= replicate MF argmax). Worse than MF.

V2: Local score window + template correlations → CNN predicts δp.
    CNN learned to predict δp ≈ 0 (zero-collapse). Training distribution
    was ~90% nominal data where δp ≈ 0, so MSE-optimal is zero always.
    Score map shape doesn't visually change under mismatch — peak just shifts.

THE ACTUAL MISMATCH SIGNAL
───────────────────────────
Under height mismatch (z_true=18mm vs nominal z_nom=10mm), the phase
difference per element is Δφ_s = 2k·Δz·cos(θ_s) ≈ 9.4 rad at centre.
The raw observation y(t) is almost orthogonal to the nominal template t_nom(p̂_MF).

The mismatch signal lives in the OBSERVATION RESIDUAL:
    e(t) = y(t) - [t_nom(p̂_MF)^H y(t)] · t_norm(p̂_MF)

This is y minus its projection onto the best-match template.
Under nominal conditions: e(t) ≈ n(t) (just noise).
Under mismatch: e(t) contains the systematic difference between the
  true physics and the nominal model — it is large (~9 rad phase error)
  and predictably structured.

ARCHITECTURE V3
────────────────
Features fed to the correction network:

  1. MF prediction p̂_MF (2 values)            → position to correct
  2. Peak correlation magnitude |t^H y|         → how well the model fits
  3. Observation residual e = y - proj_y        → what the model gets wrong
     Projected onto top-K templates: e^H t_k    → (K,) complex = (2K,) real
  4. Per-element amplitude ratios |y_s|/|t_s|   → where the model is wrong
  5. Per-element phase residuals arg(y_s/t_s)   → phase mismatch pattern

Network: MLP on these (~100 features) → δp correction.
NO CNN — the spatial structure is already encoded in element-indexed features.

WHY THIS FIXES THE ZERO-COLLAPSE PROBLEM
──────────────────────────────────────────
Training with BALANCED mismatch sampling:
  Each batch contains equal numbers of nominal and mismatch samples.
  Nominal samples: δp ≈ 0, residual e ≈ n (small, random)
  Mismatch samples: δp ≠ 0, residual e is large and systematic
  The network sees a CORRELATION: large residual → large δp.
  MSE-optimal is no longer zero.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import os, sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core.trajectory import screen_bounds
from core.finger import de


# ── Observation residual MLP ──────────────────────────────────

class ResidualMLP(nn.Module):
    """
    Predicts correction δp from observation residual features.

    Input features (~100 real values):
      - Peak correlation: |t_nom(p̂)^H y| / ||y||   (1 value: model fit quality)
      - Residual projected onto K nearest templates: Re,Im  (2K values)
      - Per-element amplitude ratio: |y_s|/|t_s(p̂)|   (S values)
      - Per-element phase residual: arg(y_s * t_s(p̂)*)  (S values)

    Output: δp = (δx, δy) in metres
    """
    def __init__(self, S: int, K: int = 16, dropout: float = 0.2):
        super().__init__()
        in_dim = 1 + 2*K + S + S   # fit + residual_proj + amp_ratio + phase_resid
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.ReLU(),
            nn.Linear(256, 256),    nn.LayerNorm(256), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),    nn.ReLU(),
            nn.Linear(128, 2),
        )
        # Near-zero init on output — corrections start small
        nn.init.normal_(self.net[-1].weight, std=1e-4)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── Full localiser ────────────────────────────────────────────

class MFCNNLocaliser:
    """
    MF + Residual-MLP hybrid localiser.

    Step 1: MF-refined gives p̂_MF (physics-optimal under nominal model)
    Step 2: Extract observation residual features from y and t_nom(p̂_MF)
    Step 3: MLP predicts correction δp from those features
    Step 4: p̂ = p̂_MF + δp
    """

    def __init__(self, array_pos, C, k_wave, sigma_f, a_x, a_y,
                 beta_min, phi_max, z_f, Sx, Sy,
                 grid_points=20, K=16, lr=3e-4, seed=42,
                 # Legacy kwargs ignored silently
                 Gw=None, mode=None):
        from core.finger import (finger_footprint, complex_transmission,
                                  extended_steering_vector)
        self.S = len(array_pos)
        self.gp = grid_points
        self.K  = K
        self.array_pos = array_pos; self.C = C
        self.k_wave = k_wave; self.sigma_f = sigma_f
        self.a_x = a_x; self.a_y = a_y
        self.beta_min = beta_min; self.phi_max = phi_max
        self.z_f = z_f

        torch.manual_seed(seed); np.random.seed(seed)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Build template bank
        from config import SX as SX_, SY as SY_
        Sx_ = Sx or SX_; Sy_ = Sy or SY_
        self.xmn, self.xmx, self.ymn, self.ymx = screen_bounds(Sx_, Sy_, de)
        self.gx = np.linspace(self.xmn, self.xmx, grid_points)
        self.gy = np.linspace(self.ymn, self.ymx, grid_points)
        GX, GY  = np.meshgrid(self.gx, self.gy)
        self.grid = np.stack([GX.ravel(), GY.ravel(),
                               np.full(grid_points**2, z_f)], axis=1)

        print(f"  [MF-CNN] Building {grid_points}² templates...")
        G = len(self.grid)
        T = np.zeros((G, self.S), dtype=complex)
        for g, q in enumerate(self.grid):
            rho = finger_footprint(array_pos, q, a_x, a_y)
            gam = complex_transmission(rho, beta_min, phi_max)
            a   = extended_steering_vector(array_pos, q, k_wave, sigma_f, a_x, a_y)
            T[g] = C @ (gam * a)
        norms    = np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
        self.T_n = T / norms       # (G, S) normalised
        # Also store unnormalised for amplitude ratio feature
        self.T_raw = T             # (G, S) unnormalised

        in_dim = 1 + 2*K + self.S + self.S
        self.net   = ResidualMLP(self.S, K=K).to(self.device)
        self.optim = optim.Adam(self.net.parameters(), lr=lr, weight_decay=1e-5)
        self.sched = optim.lr_scheduler.CosineAnnealingLR(
                        self.optim, T_max=300, eta_min=lr*0.01)

        n_params = sum(p.numel() for p in self.net.parameters())
        print(f"  [MF-CNN] Residual-MLP  K={K}  "
              f"in_dim={in_dim}  params={n_params:,}  device={self.device}")

    # ── MF step ───────────────────────────────────────────────

    def _mf_predict(self, y):
        """MF argmax + parabolic refinement. Returns p̂_MF, best_idx, scores."""
        sc     = np.abs(self.T_n.conj() @ y)**2
        b      = np.argmax(sc)
        bi, bj = b // self.gp, b % self.gp
        Sm     = sc.reshape(self.gp, self.gp)
        xi, yi = self.gx[bj], self.gy[bi]
        if 1 <= bi < self.gp-1 and 1 <= bj < self.gp-1:
            dx_d = 2*(2*Sm[bi,bj]-Sm[bi,bj-1]-Sm[bi,bj+1])
            dy_d = 2*(2*Sm[bi,bj]-Sm[bi-1,bj]-Sm[bi+1,bj])
            if abs(dx_d) > 1e-30:
                xi += np.clip((Sm[bi,bj+1]-Sm[bi,bj-1])/dx_d,
                               -0.5, 0.5) * (self.gx[1]-self.gx[0])
            if abs(dy_d) > 1e-30:
                yi += np.clip((Sm[bi+1,bj]-Sm[bi-1,bj])/dy_d,
                               -0.5, 0.5) * (self.gy[1]-self.gy[0])
        return np.array([xi, yi]), b, sc

    # ── Feature extraction ────────────────────────────────────

    def _features(self, y, best_idx, scores):
        """
        Extract observation residual features.

        Returns float32 vector of length 1 + 2K + S + S.
        """
        t_best = self.T_n[best_idx]        # (S,) unit-norm template at p̂_MF

        # 1. Model fit quality: how well does the best template match y?
        y_norm = y / (np.linalg.norm(y) + 1e-12)
        fit    = np.abs(np.dot(t_best.conj(), y_norm))**2   # scalar ∈ [0,1]

        # 2. Observation residual: remove the MF projection from y
        proj   = np.dot(t_best.conj(), y) * t_best           # projection of y onto t
        resid  = y - proj                                     # (S,) residual
        # Project residual onto K nearest templates to get compact representation
        dists  = np.sum((self.grid[:,:2] - self.grid[best_idx,:2])**2, axis=1)
        k_idx  = np.argpartition(dists, self.K)[:self.K]
        resid_proj = self.T_n[k_idx].conj() @ resid           # (K,) complex
        resid_feat = np.concatenate([resid_proj.real,
                                      resid_proj.imag]).astype(np.float32)  # (2K,)

        # 3. Per-element amplitude ratio: |y_s| / |t_raw_s(p̂_MF)|
        t_raw_best = self.T_raw[best_idx]                     # unnormalised template
        amp_ratio  = (np.abs(y) / (np.abs(t_raw_best) + 1e-12)).astype(np.float32)  # (S,)
        # Normalise by median to remove overall scale
        amp_ratio  = amp_ratio / (np.median(amp_ratio) + 1e-8)

        # 4. Per-element phase residual: arg(y_s * conj(t_raw_s))
        phase_resid = np.angle(y * t_raw_best.conj()).astype(np.float32)  # (S,) ∈ [-π,π]
        # Convert to sin/cos for periodicity... actually just use as-is,
        # the network can learn from the raw phase values
        phase_resid = phase_resid / np.pi   # normalise to [-1, 1]

        return np.concatenate([[fit], resid_feat, amp_ratio, phase_resid])

    def _features_batch(self, Y):
        """Extract features for N snapshots. Returns (N, feat_dim) float32."""
        p_mf_all = np.zeros((N_ := len(Y), 2))
        feats    = []
        for i, y in enumerate(Y):
            p_mf, b, sc = self._mf_predict(y)
            p_mf_all[i] = p_mf
            feats.append(self._features(y, b, sc))
        return p_mf_all, np.array(feats, dtype=np.float32)

    # ── Inference ─────────────────────────────────────────────

    def locate_snapshot(self, y):
        p_mf, b, sc = self._mf_predict(y)
        feat = self._features(y, b, sc)
        x    = torch.from_numpy(feat).unsqueeze(0).to(self.device)
        self.net.eval()
        with torch.no_grad():
            delta = self.net(x)[0].cpu().numpy()
        return p_mf + delta

    def locate_trajectory(self, Y):
        N    = len(Y)
        pred = np.zeros((N, 2))
        BS   = 256
        for i in range(0, N, BS):
            Yb = Y[i:i+BS]
            p_mf_b, feats_b = self._features_batch(Yb)
            x_t = torch.from_numpy(feats_b).to(self.device)
            self.net.eval()
            with torch.no_grad():
                delta = self.net(x_t).cpu().numpy()
            pred[i:i+len(Yb)] = p_mf_b + delta
        return pred

    # ── Training ──────────────────────────────────────────────

    def train(self, Y_tr, T_tr, Y_mis=None, T_mis=None,
              epochs=300, batch=64, verbose=True):
        """
        Train with BALANCED sampling: equal nominal and mismatch per batch.

        Y_mis, T_mis: mismatch-only data (if None, mismatch is assumed
                      to be the non-nominal portion of Y_tr/T_tr).

        The key fix: rather than pooling all data and hoping the network
        sees enough mismatch, we explicitly oversample mismatch data so
        each batch is 50% nominal, 50% mismatch. This prevents zero-collapse.
        """
        # Pre-extract all features
        print(f"  [MF-CNN] Extracting features for {len(Y_tr)} train snapshots...")
        p_mf_tr, feats_tr = self._features_batch(Y_tr)
        delta_tr = (T_tr[:,:2] - p_mf_tr).astype(np.float32)

        # Clip large corrections (trajectory boundary artifacts)
        dx   = self.gx[1]-self.gx[0]
        clip = 4*dx
        n_clipped = np.sum(np.any(np.abs(delta_tr) > clip, axis=1))
        delta_tr  = np.clip(delta_tr, -clip, clip)

        # Separate nominal (small correction) from mismatch (large correction)
        correction_mag = np.linalg.norm(delta_tr, axis=1)
        nom_threshold  = np.percentile(correction_mag, 40)  # bottom 40% = nominal
        nom_idx = np.where(correction_mag <= nom_threshold)[0]
        mis_idx = np.where(correction_mag >  nom_threshold)[0]

        print(f"  [MF-CNN] Correction stats: "
              f"mean={correction_mag.mean()*1e3:.2f}mm  "
              f"max={correction_mag.max()*1e3:.2f}mm  "
              f"clipped={n_clipped}  "
              f"nominal={len(nom_idx)}  mismatch={len(mis_idx)}")
        print(f"  [MF-CNN] Balanced training: "
              f"50% nominal + 50% mismatch per batch  "
              f"epochs={epochs}  batch={batch}")

        feats_t  = torch.from_numpy(feats_tr).to(self.device)
        delta_t  = torch.from_numpy(delta_tr).to(self.device)
        nom_t    = torch.from_numpy(nom_idx).to(self.device)
        mis_t    = torch.from_numpy(mis_idx).to(self.device)
        hist     = []
        half     = batch // 2

        for epoch in range(epochs):
            self.net.train()
            ep_loss = 0.0; n_b = 0

            for _ in range(len(Y_tr) // batch):
                # Balanced batch: half nominal, half mismatch
                n_idx = nom_t[torch.randint(len(nom_t), (half,), device=self.device)]
                m_idx = mis_t[torch.randint(len(mis_t), (half,), device=self.device)]
                bidx  = torch.cat([n_idx, m_idx])

                x_b   = feats_t[bidx]
                d_b   = delta_t[bidx]

                delta_pred = self.net(x_b)
                loss       = nn.functional.mse_loss(delta_pred, d_b)

                self.optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                self.optim.step()
                ep_loss += loss.item(); n_b += 1

            self.sched.step()
            avg = ep_loss / max(1, n_b); hist.append(avg)
            if verbose and (epoch % 30 == 0 or epoch == epochs-1):
                print(f"    [{epoch:4d}/{epochs}]  "
                      f"ℓ={avg:.2e}  ≈{np.sqrt(avg)*1e3:.3f}mm  "
                      f"lr={self.sched.get_last_lr()[0]:.2e}")
        return hist

    def save(self, path):
        torch.save({'net_state': self.net.state_dict(), 'K': self.K,
                    'T_n': self.T_n, 'T_raw': self.T_raw, 'grid': self.grid,
                    'gx': self.gx, 'gy': self.gy, 'gp': self.gp}, path)
        print(f"  [MF-CNN] Saved → {path}")

    def load(self, path):
        s = torch.load(path, map_location=self.device)
        self.net.load_state_dict(s['net_state'])
        self.K = s['K']; self.T_n = s['T_n']; self.T_raw = s['T_raw']
        self.grid = s['grid']; self.gx = s['gx']; self.gy = s['gy']
        self.gp = s['gp']
        print(f"  [MF-CNN] Loaded ← {path}")
