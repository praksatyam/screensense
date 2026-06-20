"""
core/ofdm.py
=============
OFDM signal model for the JCAS scenario (SQ4).

Extends the narrowband extended finger model to a wideband
OFDM waveform following Sturm & Wiesbeck (2011).

Key idea (their eq. 20):
    After element-wise division of received by transmitted symbols,
    the user data is completely cancelled.  The residual has the
    same structure as the narrowband model but evaluated at each
    subcarrier frequency independently:

        y_tilde_s^(k)(t) = y_s^(k)(t) / d_Tx^(k)
                         = [C (Gamma(t) ⊙ a^(k)(t))]_s  +  n_tilde_s^(k)

    where a^(k) is the steering vector at subcarrier frequency f_k.

The spatial footprint rho_s, transmission gamma_s, and 1/r_s^2
amplitude decay are frequency-independent.  Only the phase term
exp(-j 2 k_k r_s) changes with frequency.

The coupling matrix C is kept fixed at f_0 (narrowband approximation,
valid when OFDM bandwidth << f_0, i.e. B/f_0 << 1).

Output shape convention:
    Y : (N_steps, K, S)   complex  — K subcarriers, S elements

For K=1 at f_0, this collapses to (N_steps, 1, S) which is
equivalent to the narrowband model Y : (N_steps, S).
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import F0, SX, SY, EPSILON, Z_F0, SIGMA_N2
from core.finger import (
    finger_footprint, complex_transmission,
    sigma_f_phys, a_x, a_y, beta_min, phi_max,
    k as k0, lam, de, Sx, Sy, dt, z_f0
)
from core.array import build_coupling_matrix

c_light = 3e8

# ── OFDM parameter defaults ────────────────────────────────────
# These match Table 2 of Sturm & Wiesbeck (2011) scaled to 28 GHz.
# Subcarrier spacing: Δf = 1/T_symbol
# For 28 GHz with B = 400 MHz bandwidth and K=64 subcarriers:
#   Δf = B/K = 6.25 MHz
# For K=1 this reduces to the single-carrier narrowband model.

DEFAULT_K  = 16          # number of OFDM subcarriers
DEFAULT_BW = 400e6       # total OFDM bandwidth [Hz]  (400 MHz)
DEFAULT_MOD = 'QPSK'     # modulation: 'BPSK', 'QPSK', '16QAM'


def ofdm_subcarrier_frequencies(f0, bandwidth, K):
    """
    Return the K subcarrier frequencies centred on f0.

    Subcarriers are spaced Δf = bandwidth/K apart,
    centred so that f0 is the midpoint of the band.

        f_k = f0 + (k - (K-1)/2) * Δf,   k = 0,...,K-1

    Args:
        f0        : float  centre frequency [Hz]
        bandwidth : float  total OFDM bandwidth [Hz]
        K         : int    number of subcarriers

    Returns:
        freqs : (K,) subcarrier frequencies [Hz]
        delta_f : float  subcarrier spacing [Hz]
    """
    delta_f = bandwidth / K
    offsets = (np.arange(K) - (K - 1) / 2) * delta_f
    return f0 + offsets, delta_f


def generate_psk_symbols(K, modulation='QPSK', rng=None):
    """
    Generate K unit-magnitude PSK constellation symbols.

    Using PSK guarantees |d_Tx^(k)| = 1 so the division in
    eq. (20) of Sturm & Wiesbeck does not amplify noise.

    Returns:
        d_tx : (K,) complex  unit-modulus symbols
    """
    if rng is None:
        rng = np.random.default_rng()

    if modulation == 'BPSK':
        bits = rng.integers(0, 2, K)
        return (-1) ** bits + 0j

    elif modulation == 'QPSK':
        bits = rng.integers(0, 4, K)
        phases = bits * (np.pi / 2) + np.pi / 4
        return np.exp(1j * phases)

    elif modulation == '16QAM':
        # 16-QAM: not constant modulus — noise amplification on division
        # Normalised to unit average power
        points = np.array([-3, -1, 1, 3], dtype=float) / np.sqrt(10)
        re = rng.choice(points, K)
        im = rng.choice(points, K)
        syms = re + 1j * im
        return syms / np.abs(syms)   # normalise to unit modulus for division

    else:
        raise ValueError(f"Unknown modulation: {modulation}")


def ofdm_steering_vector(array_pos, finger_pos, freqs, sigma_f,
                          ax, ay, rho=None):
    """
    Multi-frequency scattering steering vector.

        a_s^(k) = sigma_f * rho_s * exp(-j 2 k_k r_s) / r_s^2

    Args:
        array_pos  : (S, 3)
        finger_pos : (3,)
        freqs      : (K,) subcarrier frequencies [Hz]
        sigma_f    : float  Clausius-Mossotti RCS
        ax, ay     : float  finger half-widths
        rho        : (S,) pre-computed footprint (None = compute)

    Returns:
        A : (K, S) complex  steering vectors per subcarrier
    """
    S_loc = len(array_pos)
    K     = len(freqs)

    if rho is None:
        rho = finger_footprint(array_pos, finger_pos, ax, ay)

    diff = array_pos - finger_pos           # (S, 3)
    r    = np.sqrt(np.sum(diff**2, axis=1)) # (S,)

    # Wavenumbers: (K,)
    k_arr = 2 * np.pi * freqs / c_light

    # Phase: (K, S) = outer product of k_arr and 2*r
    phase = np.outer(k_arr, 2 * r)         # (K, S)

    # Amplitude: (S,)  — frequency-independent
    amp = sigma_f * rho / (r ** 2)

    # Steering: (K, S)
    A = amp[np.newaxis, :] * np.exp(-1j * phase)
    return A                                # (K, S)


def simulate_ofdm_extended(trajectory, array_pos, C, sigma_f,
                             ax, ay, bmin, phimax,
                             sigma_n2, f0=F0,
                             bandwidth=DEFAULT_BW,
                             K=DEFAULT_K,
                             modulation=DEFAULT_MOD,
                             seed=None):
    """
    Simulate the JCAS OFDM scenario with the extended finger model.

    For each timestep:
      1. Generate K OFDM symbols d_Tx^(k) ~ PSK
      2. Compute received signal Y^(k) at each subcarrier
             Y_s^(k) = [C (Gamma ⊙ a^(k))]_s * d_Tx^(k) + n_s^(k)
      3. Apply Sturm & Wiesbeck division (eq. 20):
             Y_tilde_s^(k) = Y_s^(k) / d_Tx^(k)
                           = [C (Gamma ⊙ a^(k))]_s  +  n_tilde_s^(k)
         Note: for PSK |d_Tx| = 1, so noise power is unchanged.

    For K=1 at f0, result equals the narrowband simulate_extended output.

    Args:
        trajectory  : (N, 3)  finger positions over time
        array_pos   : (S, 3)
        C           : (S, S)  coupling matrix (fixed at f0)
        sigma_f     : float   Clausius-Mossotti RCS
        ax, ay      : float   finger half-widths
        bmin        : float   beta_min
        phimax      : float   phi_max
        sigma_n2    : float   noise variance per element per subcarrier
        f0          : float   centre frequency [Hz]
        bandwidth   : float   total OFDM bandwidth [Hz]
        K           : int     number of subcarriers
        modulation  : str     'BPSK', 'QPSK', '16QAM'
        seed        : int     random seed

    Returns:
        Y_tilde : (N, K, S)  complex — post-division array responses
        RHO     : (N, S)     footprint per timestep
        GAMMA   : (N, S)     complex transmission per timestep
        freqs   : (K,)       subcarrier frequencies
    """
    rng   = np.random.default_rng(seed)
    N     = len(trajectory)
    S_loc = len(array_pos)
    freqs, delta_f = ofdm_subcarrier_frequencies(f0, bandwidth, K)

    Y_tilde = np.zeros((N, K, S_loc), dtype=complex)
    RHO     = np.zeros((N, S_loc))
    GAMMA   = np.zeros((N, S_loc), dtype=complex)

    for n in range(N):
        pos = trajectory[n]

        # Step 1 — finger model (frequency-independent parts)
        rho   = finger_footprint(array_pos, pos, ax, ay)
        gamma = complex_transmission(rho, bmin, phimax)

        RHO[n]   = rho
        GAMMA[n] = gamma

        # Step 2 — multi-frequency steering vectors (K, S)
        A = ofdm_steering_vector(array_pos, pos, freqs,
                                  sigma_f, ax, ay, rho=rho)

        # Step 3 — apply blockage and coupling per subcarrier
        # Gamma ⊙ a^(k) = gamma[s] * A[k,s]  for each k
        A_blocked = gamma[np.newaxis, :] * A         # (K, S)

        # Y_noiseless^(k) = A_blocked^(k) @ C^T  shape (K, S)
        Y_noiseless = A_blocked @ C.T                # (K, S)

        # Step 4 — generate OFDM symbols and multiply
        d_tx = generate_psk_symbols(K, modulation, rng)  # (K,)
        Y_rx  = Y_noiseless * d_tx[:, np.newaxis]    # (K, S)

        # Step 5 — add noise
        noise_re = rng.standard_normal((K, S_loc))
        noise_im = rng.standard_normal((K, S_loc))
        noise    = (noise_re + 1j * noise_im) * np.sqrt(sigma_n2 / 2)
        Y_rx    += noise

        # Step 6 — Sturm & Wiesbeck division (eq. 20)
        # For PSK: |d_tx| = 1, so noise power is unchanged
        Y_tilde[n] = Y_rx / d_tx[:, np.newaxis]     # (K, S)

    return Y_tilde, RHO, GAMMA, freqs


def ofdm_forward_model(array_pos, candidate_pos, C, sigma_f,
                        ax, ay, bmin, phimax, freqs):
    """
    Extended forward model template at candidate position q,
    for all K subcarriers.

        T^(k)(q) = C · [Gamma(q) ⊙ a^(k)(q)]

    Used by the matched filter and physics loss.

    Args:
        candidate_pos : (3,)
        freqs         : (K,) subcarrier frequencies

    Returns:
        T : (K, S) complex templates
    """
    S_loc = len(array_pos)
    K     = len(freqs)

    rho   = finger_footprint(array_pos, candidate_pos, ax, ay)
    gamma = complex_transmission(rho, bmin, phimax)
    A     = ofdm_steering_vector(array_pos, candidate_pos, freqs,
                                  sigma_f, ax, ay, rho=rho)

    A_blocked = gamma[np.newaxis, :] * A    # (K, S)
    T = A_blocked @ C.T                     # (K, S)
    return T


def collapse_to_narrowband(Y_tilde):
    """
    Average across subcarriers to collapse (N, K, S) → (N, S).
    Useful for comparing OFDM vs narrowband on the same model.
    """
    return Y_tilde.mean(axis=1)


def ofdm_snr_db(Y_tilde, sigma_n2):
    """
    Compute mean SNR in dB across all elements and subcarriers.
    Y_tilde : (N, K, S)
    """
    sig_power  = np.mean(np.abs(Y_tilde) ** 2)
    return 10 * np.log10(sig_power / sigma_n2)