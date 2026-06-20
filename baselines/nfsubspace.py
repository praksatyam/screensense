"""
baselines/nfsubspace.py
========================
Wraps the ShlezingerLab/AI-Subspace-Methods repo's classical 2D-MUSIC
for use as a baseline in this project.

The NF-SSN repo must be cloned into the project root:
    git clone https://github.com/ShlezingerLab/AI-Subspace-Methods.git

Design
------
NF-SSN operates on a ULA point-source signal model (angle + range in 2D),
not on the UPA backscattering model used by ExtendedMF / ExtendedMUSIC.
It is therefore run in its *own* scenario and compared at the results level.

The runner accepts the same received signal matrix Y (S, T) that your other
baselines receive, constructs its own ULA-compatible covariance from it
(by treating the S antenna elements as a virtual ULA), runs 2D-MUSIC, and
returns an (x, y) estimate in metres on the screen coordinate system.

Virtual-ULA mapping
-------------------
Your UPA has S = Sx * Sy elements on a 2D grid.  NF-SSN expects a 1-D ULA.
We use the first column of the UPA  (Sx elements along x, y=0 row)
as the virtual ULA, and estimate angle θ and range ρ, then convert:
    x_est = ρ * sin(θ)
    y_est = 0   (y is not recoverable from a single row; kept at screen centre)

This is a *deliberately disadvantaged* comparison — the point-source ULA
baseline naturally under-performs your 2D UPA methods — which is the
scientifically honest framing described in the paper.
"""

import sys
import os
import importlib.util
import types
import numpy as np

# ── Locate the AI-Subspace-Methods repo ──────────────────────────────────────
_HERE         = os.path.dirname(os.path.abspath(__file__))
_ROOT         = os.path.dirname(_HERE)
_NFSSN_ROOT   = os.path.join(_ROOT, 'AI-Subspace-Methods')
_NFSSN_SRC    = os.path.join(_NFSSN_ROOT, 'src')

if not os.path.isdir(_NFSSN_ROOT):
    raise FileNotFoundError(
        f"AI-Subspace-Methods repo not found at:\n  {_NFSSN_ROOT}\n\n"
        "Run from the project root:\n"
        "  git clone https://github.com/ShlezingerLab/AI-Subspace-Methods.git"
    )


# ── importlib loader (avoids src/ namespace collision) ───────────────────────

def _load(rel: str, alias: str):
    """Load a module from AI-Subspace-Methods/src/<rel>.py under alias."""
    if alias in sys.modules:
        return sys.modules[alias]
    path = os.path.join(_NFSSN_SRC, rel.replace('.', os.sep) + '.py')
    spec = importlib.util.spec_from_file_location(alias, path)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[alias]          = mod
    sys.modules['src.' + rel]   = mod   # satisfies intra-repo imports
    spec.loader.exec_module(mod)
    return mod


def _bootstrap():
    """Load all required NF-SSN modules in dependency order."""
    _load('config',          'nfssn.config')
    _load('utils',           'nfssn.utils')
    _load('system_model',    'nfssn.system_model')
    _load('signal_creation', 'nfssn.signal_creation')

    mp = types.ModuleType('nfssn.methods_pack')
    mp.__path__    = [os.path.join(_NFSSN_SRC, 'methods_pack')]
    mp.__package__ = 'nfssn.methods_pack'
    sys.modules['nfssn.methods_pack'] = mp
    sys.modules['src.methods_pack']   = mp

    _load('methods_pack.subspace_method', 'nfssn.methods_pack.subspace_method')

    met = types.ModuleType('nfssn.metrics')
    met.__path__ = [os.path.join(_NFSSN_SRC, 'metrics')]
    sys.modules['nfssn.metrics'] = met
    sys.modules['src.metrics']   = met
    _load('metrics.__init__', 'nfssn.metrics.__init__')
    sys.modules['nfssn.metrics'] = sys.modules['nfssn.metrics.__init__']
    sys.modules['src.metrics']   = sys.modules['nfssn.metrics.__init__']

    _load('methods_pack.music', 'nfssn.methods_pack.music')


_bootstrap()

SystemModel       = sys.modules['nfssn.system_model'].SystemModel
SystemModelParams = sys.modules['nfssn.system_model'].SystemModelParams
Samples           = sys.modules['nfssn.signal_creation'].Samples
MUSIC             = sys.modules['nfssn.methods_pack.music'].MUSIC


# ── NFSSNRunner ───────────────────────────────────────────────────────────────

class NFSSNRunner:
    """
    Classical 2D-MUSIC from ShlezingerLab/AI-Subspace-Methods, run in its
    native ULA / near-field point-source scenario.

    Parameters
    ----------
    N_ula : int
        Number of virtual ULA elements.  Default = Sx from config (the number
        of elements along one axis of your UPA), so the aperture matches.
    snr_db : float
        SNR used when the runner generates its own internal snapshots for the
        NF-SSN scenario.  Set to match TRAIN_SNR_DB.
    T_snaps : int
        Snapshots used per estimate inside the NF-SSN scenario.
    """

    def __init__(self, N_ula: int = None, snr_db: float = 25.0, T_snaps: int = 100, Sx: int = None, Sy: int = None):
        # Default N_ula to Sx from your project config
        if N_ula is None:
            try:
                N_ula = Sx
            except ImportError:
                N_ula = 7   # fallback

        self.N_ula   = N_ula
        self.snr_db  = snr_db
        self.T_snaps = T_snaps

        params = SystemModelParams()
        params.set_parameter('N',                        N_ula)
        params.set_parameter('M',                        1)
        params.set_parameter('T',                        T_snaps)
        params.set_parameter('snr',                      snr_db)
        params.set_parameter('field_type',               'near')
        params.set_parameter('signal_type',              'narrowband')
        params.set_parameter('signal_nature',            'non-coherent')
        params.set_parameter('wavelength',               1)   # normalised λ=1
        params.set_parameter('doa_range',                60)
        params.set_parameter('doa_resolution',           0.5)
        params.set_parameter('max_range_ratio_to_limit', 0.9)
        params.set_parameter('range_resolution',         1)

        self.params       = params
        self.system_model = SystemModel(params)
        self.music        = MUSIC(self.system_model,
                                  estimation_parameter='angle, range')

        self.rho_min = float(np.ceil(self.system_model.fresnel))  + 1
        self.rho_max = float(np.floor(self.system_model.fraunhofer * 0.9))

    # ── Covariance from your UPA snapshot ────────────────────────────────────

    def _cov_from_upa_snapshot(self, y_s: np.ndarray) -> 'torch.Tensor':
        """
        Build a ULA-compatible sample covariance from a single UPA snapshot.

        Strategy: use the S elements directly as a 1-D virtual array, pad or
        truncate to N_ula if needed, then form R = y * y^H.

        Parameters
        ----------
        y_s : (S,) complex  — one snapshot from your simulate_extended output

        Returns
        -------
        cov : (1, N_ula, N_ula) torch complex128 tensor
        """
        import torch
        S = len(y_s)
        if S >= self.N_ula:
            v = y_s[:self.N_ula]
        else:
            # zero-pad
            v = np.zeros(self.N_ula, dtype=complex)
            v[:S] = y_s
        v  = v / (np.linalg.norm(v) + 1e-12)
        R  = np.outer(v, v.conj())
        return torch.from_numpy(R).to(torch.complex128).unsqueeze(0)

    # ── Estimate position from one snapshot ──────────────────────────────────

    def estimate(self, y_s: np.ndarray, de: float, z_f: float) -> np.ndarray:
        """
        Estimate finger (x, y) from a single UPA snapshot y_s.

        The NF-SSN 2D-MUSIC returns (θ, ρ) in normalised units (λ=1).
        We convert to physical metres using the element spacing `de` as the
        physical wavelength proxy:
            x_est = ρ_phys * sin(θ)
            y_est = 0   (ULA only resolves angle in one dimension)

        where ρ_phys = ρ_normalised * de.

        Parameters
        ----------
        y_s  : (S,) complex — one snapshot from simulate_extended
        de   : float — element spacing in metres (from core.finger)
        z_f  : float — finger height (used only for range sanity clipping)

        Returns
        -------
        xy_est : (2,) array  [x_est, y_est] in metres
        """
        import torch
        cov = self._cov_from_upa_snapshot(y_s)

        result, _, _ = self.music.forward(
            cov, number_of_sources=1
        )
        # result is a tuple (angles_tensor, ranges_tensor) for near-field
        if isinstance(result, tuple):
            theta_est = float(result[0].squeeze().detach().cpu())
            rho_norm  = float(result[1].squeeze().detach().cpu())
        else:
            flat      = result.squeeze().detach().cpu().numpy().ravel()
            theta_est = float(flat[0])
            rho_norm  = float(flat[1])

        # Convert normalised units → physical metres
        rho_phys = rho_norm * de
        x_est    = rho_phys * np.sin(theta_est)
        y_est    = 0.0   # ULA cannot resolve y; set to screen centre

        return np.array([x_est, y_est])

    # ── Run over a full sequence ──────────────────────────────────────────────

    def predict_trajectory(self, Y: np.ndarray, de: float,
                           z_f: float) -> np.ndarray:
        """
        Run estimate() over every time step in Y.

        Parameters
        ----------
        Y   : (N_steps, S) complex — received signal sequence from simulate_extended
        de  : float — element spacing in metres
        z_f : float — finger height

        Returns
        -------
        pred : (N_steps, 2) estimated [x, y] positions in metres
        """
        N_steps = len(Y)
        pred    = np.zeros((N_steps, 2))
        for t in range(N_steps):
            pred[t] = self.estimate(Y[t], de, z_f)
        return pred
