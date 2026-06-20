"""
baselines/music.py
==================
Extended MUSIC localiser for near-field finger sensing.

Two key improvements over the naive implementation:

1. Forward-Backward (FB) covariance averaging
   Doubles the effective snapshot count from W to 2W.
   For a W-snapshot window with S=49 elements, naive MUSIC
   requires W >= S = 49 for a full-rank covariance estimate.
   FB averaging effectively gives 2W snapshots, halving the
   required window length.

2. Diagonal loading
   Adds a small regularisation term δI to the covariance:
       R_loaded = R_hat + δ * trace(R_hat)/S * I
   This ensures R is always invertible and its eigenstructure
   is well-conditioned even with short windows. Equivalent to
   assuming a small isotropic noise floor.

The extended finger template is used as the steering vector
(same as the matched filter), so MUSIC exploits the same
physics as MF but uses the subspace structure rather than
matched correlation.

MUSIC score at candidate position q:
    P_MUSIC(q) = 1 / ||U_n^H t_norm(q)||^2

where U_n spans the noise subspace of R_hat (the S-Q
smallest eigenvectors) and t_norm(q) is the normalised
extended template.
"""

import numpy as np
import sys, os, pickle

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.array import screen_bounds
from core.finger import de, z_f0
from baselines.matched_filter import extended_template, build_search_grid


class ExtendedMUSIC:
    """
    MUSIC with extended finger templates, FB averaging, diagonal loading.

    Parameters
    ----------
    array_pos   : (S, 3)
    k           : float  wavenumber at f0
    sigma_f     : float  Clausius-Mossotti RCS
    a_x, a_y    : float  finger half-widths
    beta_min    : float
    phi_max     : float
    C           : (S, S) coupling matrix
    z_f         : float  finger height
    n_signals   : int    assumed number of signal sources (Q)
                         default=1 for single finger
    window      : int    number of snapshots per covariance estimate.
                         Should be >= S//2 for good rank with FB averaging.
    loading     : float  diagonal loading factor (0 = no loading).
                         0.01–0.1 is typical.
    grid_points : int    grid resolution
    Sx, Sy      : int    array dimensions
    """

    def __init__(self, array_pos, k, sigma_f, a_x, a_y,
                 beta_min, phi_max, C, z_f,
                 n_signals=1, window=30, loading=0.05,
                 grid_points=35, Sx=None, Sy=None):
        self.Sx_local    = Sx if Sx is not None else 7
        self.Sy_local    = Sy if Sy is not None else 7
        self.S_local     = len(array_pos)
        self.array_pos   = array_pos
        self.C           = C
        self.n_signals   = n_signals
        self.window      = window
        self.loading     = loading
        self.grid_points = grid_points

        # Sliding-window buffer — populated by estimate() calls
        self._buffer = []

        # Build search grid and precompute normalised templates
        grid, gx, gy = build_search_grid(
            self.Sx_local, self.Sy_local, de, z_f, grid_points
        )
        self.grid = grid
        self.gx   = gx
        self.gy   = gy

        G = len(grid)
        print(f"  [MUSIC] Precomputing {G} extended templates...")
        T = np.zeros((G, self.S_local), dtype=complex)
        for g, q in enumerate(grid):
            T[g] = extended_template(array_pos, q, k, sigma_f,
                                     a_x, a_y, beta_min, phi_max, C)
        norms    = np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
        self.T_n = T / norms    # (G, S) normalised templates
        print(f"  [MUSIC] Ready.  Window={window}, loading={loading}")

    # ── Covariance estimation ─────────────────────────────────────────────────

    def _covariance(self, Y_window):
        """
        Estimate spatial covariance from a window of snapshots.

        Uses Forward-Backward averaging:
            R_fb = (R_fwd + J R_fwd* J) / 2
        where J is the exchange matrix (flipped identity).

        Then applies diagonal loading:
            R_loaded = R_fb + δ * trace(R_fb)/S * I

        Parameters
        ----------
        Y_window : (W, S) complex

        Returns
        -------
        R : (S, S) complex, positive definite
        """
        W, S  = Y_window.shape
        R_fwd = (Y_window.conj().T @ Y_window) / W    # (S, S)
        J     = np.fliplr(np.eye(S))
        R_bwd = J @ R_fwd.conj() @ J
        R_fb  = (R_fwd + R_bwd) / 2
        delta = self.loading * np.real(np.trace(R_fb)) / S
        return R_fb + delta * np.eye(S)

    # ── Noise subspace ────────────────────────────────────────────────────────

    def _noise_subspace(self, R):
        """
        Eigendecompose R and return noise subspace eigenvectors U_n (S, S-Q).
        eigh returns eigenvalues ascending; noise subspace = first S-Q columns.
        """
        _, eigenvectors = np.linalg.eigh(R)
        Q = self.n_signals
        return eigenvectors[:, :-Q]    # (S, S-Q)

    # ── Core localisation from a window ──────────────────────────────────────

    def locate_snapshot(self, Y_context):
        """
        Locate finger using MUSIC with a pre-formed window of snapshots.

        Parameters
        ----------
        Y_context : (W, S) complex — W snapshots

        Returns
        -------
        pos    : (2,) estimated [x, y] in metres
        P_map  : (grid_points, grid_points) MUSIC pseudospectrum
        """
        R   = self._covariance(Y_context)
        U_n = self._noise_subspace(R)

        # MUSIC pseudospectrum: 1 / ||U_n^H t||^2
        proj   = self.T_n @ U_n                       # (G, S-Q)
        denom  = np.sum(np.abs(proj) ** 2, axis=1)    # (G,)
        scores = 1.0 / (denom + 1e-20)
        best   = np.argmax(scores)
        P_map  = scores.reshape(self.grid_points, self.grid_points)
        return self.grid[best, :2], P_map

    # ── Single-snapshot entry point (maintains internal buffer) ───────────────

    def estimate(self, y_t):
        """
        Locate finger from a single snapshot y_t, using an internal
        sliding-window buffer to accumulate the W snapshots needed for
        a well-conditioned covariance estimate.

        This is the method called by experiment scripts that process
        one time step at a time (matching the MF interface).

        Parameters
        ----------
        y_t : (S,) complex — one snapshot from simulate_extended

        Returns
        -------
        pos : (2,) estimated [x, y] in metres
        """
        self._buffer.append(y_t)
        if len(self._buffer) > self.window:
            self._buffer.pop(0)

        # If the buffer is not yet full, fall back to the MF peak on T_n
        # (avoids rank-deficient covariance at trajectory start)
        if len(self._buffer) < max(2, self.n_signals + 1):
            scores = np.abs(self.T_n.conj() @ y_t) ** 2
            best   = np.argmax(scores)
            return self.grid[best, :2]

        Y_win     = np.stack(self._buffer, axis=0)   # (W', S)
        pos, _    = self.locate_snapshot(Y_win)
        return pos

    def reset_buffer(self):
        """Clear the internal snapshot buffer. Call between trajectories."""
        self._buffer = []

    # ── Batch interface (full trajectory at once) ─────────────────────────────

    def locate_trajectory(self, Y):
        """
        Locate finger at each timestep using a sliding window.

        For timestep t, uses snapshots max(0, t-W//2) to min(N, t+W//2).

        Parameters
        ----------
        Y    : (N, S) complex

        Returns
        -------
        pred : (N, 2)
        """
        N, S = Y.shape
        pred = np.zeros((N, 2))
        W    = self.window
        for t in range(N):
            t_start = max(0, t - W // 2)
            t_end   = min(N, t_start + W)
            t_start = max(0, t_end - W)
            window  = Y[t_start:t_end]
            pred[t], _ = self.locate_snapshot(window)
        return pred

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump({
                'T_n': self.T_n, 'grid': self.grid,
                'gx': self.gx, 'gy': self.gy,
                'window': self.window, 'loading': self.loading,
                'n_signals': self.n_signals,
            }, f)

    def load(self, path):
        with open(path, 'rb') as f:
            state = pickle.load(f)
        self.T_n       = state['T_n']
        self.grid      = state['grid']
        self.gx        = state['gx']
        self.gy        = state['gy']
        self.window    = state['window']
        self.loading   = state['loading']
        self.n_signals = state['n_signals']
        self._buffer   = []
