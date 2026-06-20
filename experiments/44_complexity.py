"""
experiments/44_complexity.py
============================
Computational cost of the five localisation methods:

  * measured CPU inference time (per snapshot),
  * multiply-accumulate operations (MACs), and
  * an asymptotic (big-O) complexity table.

MAC conventions
---------------
  * One complex MAC is counted as four real MACs.
  * CNN MACs (MT-CNN, MF-CNN parameter net) are counted exactly with forward
    hooks on Conv/Linear layers -- no external dependency.
  * Classical MACs (MF correlation, MUSIC, NF-Subspace) use documented
    analytical formulas in terms of S (elements), G (grid points per axis),
    W (covariance window) and the per-axis ULA length.
  * Subspace methods are eigendecomposition-bound, so their measured time far
    exceeds what the MAC count alone suggests; the eigendecomposition term is
    included as an order estimate and flagged in the output.

All counts are PER SNAPSHOT. For MF the template bank is assumed precomputed;
for MF-CNN the one-time per-trajectory template reconstruction is reported
separately.

Outputs:
  results/tables/exp44_complexity.csv
  results/tables/exp44_complexity_measured.tex
  results/tables/exp44_complexity_bigo.tex

Usage:
  python experiments/44_complexity.py
  python experiments/44_complexity.py --snr 25 --level 0.5 --repeats 5
"""

import argparse, csv, os, sys, time
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')

import comparison_lib as L
import torch

TAB = os.path.join(_ROOT, 'results', 'tables')
os.makedirs(TAB, exist_ok=True)

CX = 4   # real MACs per complex MAC


# ── MAC counting ──────────────────────────────────────────────────────────────
def count_net_macs(net, *inputs):
    """Exact MAC count for a torch net via forward hooks on Conv/Linear layers."""
    tot = {'n': 0}
    hooks = []

    def conv_hook(m, inp, out):
        k = int(np.prod(m.kernel_size))
        cin = m.in_channels // m.groups
        tot['n'] += int(np.prod(out.shape)) * cin * k

    def lin_hook(m, inp, out):
        tot['n'] += int(np.prod(out.shape)) * m.in_features

    for mod in net.modules():
        if isinstance(mod, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d)):
            hooks.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, torch.nn.Linear):
            hooks.append(mod.register_forward_hook(lin_hook))
    net.eval()
    with torch.no_grad():
        net(*inputs)
    for h in hooks:
        h.remove()
    return int(tot['n'])


def net_params(net):
    return int(sum(p.numel() for p in net.parameters()))


def macs_mf_correlation(gp, S):
    """Snapshot correlated against gp^2 templates, S complex mults each."""
    return CX * gp * gp * S


def macs_template_rebuild(gp, S):
    """One-time t(q)=C[Gamma(q) o a(q)] over gp^2 grid: S^2 complex mults each."""
    return CX * gp * gp * S * S


def macs_music(gp, S, W, r=1):
    cov    = CX * W * S * S            # sample covariance over W snapshots
    eig    = S ** 3                    # Hermitian EVD (order estimate, not pure MACs)
    search = CX * gp * gp * S * (S - r)  # noise-subspace projection over gp^2 grid
    return cov + eig + search, dict(cov=cov, eig=eig, search=search)


def macs_nf(N, A, R, T=100, r=1):
    """Per axis: covariance + EVD + 2-D (angle x range) noise-subspace search."""
    cov    = CX * T * N * N
    eig    = N ** 3
    search = CX * A * R * N * (N - r)
    return cov + eig + search, dict(cov=cov, eig=eig, search=search)


# ── timing ────────────────────────────────────────────────────────────────────
def per_snapshot_us(fn, n, repeats=5):
    fn()                                    # warm-up (torch JIT / NF axis build)
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts) / n * 1e6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--snr',     type=int,   default=25)
    ap.add_argument('--level',   type=float, default=0.5)
    ap.add_argument('--repeats', type=int,   default=5)
    ap.add_argument('--n',       type=int,   default=100)   # snapshots for fast methods
    ap.add_argument('--nf_n',    type=int,   default=20)    # snapshots for NF timing
    args = ap.parse_args()

    SNR, LEVEL, REP = args.snr, args.level, args.repeats

    st = L.build_setup(7, 7, [27e9, 28e9, 29e9],
                       os.path.join(L.CKPT, 'multitone_cnn.pt'),
                       os.path.join(L.CKPT, 'cnn_param_net.pt'))
    gp, S, W = st['gp'], st['S'], st['W']
    Sx, n_tones = st['Sx'], st['n_tones']

    # one trajectory / cube at the operating point
    traj = L.traj_sin(st, args.n)
    gt = traj[:, :2]
    eps, d, sz = L.draw_pert(LEVEL, np.random.default_rng(0))
    Ys = L.sim_cube(st, traj, eps, d, SNR, 0)
    Yc = Ys[st['ctr']]

    print("=" * 70)
    print(f"  Complexity  (S={S}, G={gp}, W={W}, tones={n_tones}, "
          f"SNR={SNR} dB, level={LEVEL})")
    print("=" * 70)

    # ── MACs ────────────────────────────────────────────────────────────────
    macs = {}
    notes = {}

    # MT-CNN: forward over the multi-tone cube (real-valued, 2*tones channels)
    mt_dummy = torch.zeros(1, 2 * n_tones, Sx, Sx)
    macs['MT-CNN'] = count_net_macs(st['mtcnn'], mt_dummy)
    mt_params = net_params(st['mtcnn'])

    # MF: correlation only (templates precomputed)
    macs['MF'] = macs_mf_correlation(gp, S)

    # MF-CNN: parameter-net forward + correlation; rebuild reported separately
    mfcnn_params = None
    if st['mfcnn'] is not None:
        pnet = L.load_cnn(Sx, Sx)
        pn_macs = count_net_macs(pnet, torch.zeros(1, 2 * S))
        mfcnn_params = net_params(pnet)
        macs['MF-CNN'] = pn_macs + macs_mf_correlation(gp, S)
        notes['MF-CNN'] = (f"param-net {pn_macs} + correlation "
                           f"{macs_mf_correlation(gp, S)}; one-time template "
                           f"rebuild {macs_template_rebuild(gp, S)} per trajectory")

    # MUSIC
    m_music, parts_music = macs_music(gp, S, W)
    macs['MUSIC'] = m_music
    notes['MUSIC'] = (f"cov {parts_music['cov']} + EVD~{parts_music['eig']} "
                      f"(order est.) + search {parts_music['search']}")

    # NF-Subspace: build once (warm-up), then read its grid sizes
    nf_macs = None
    if st['with_nf']:
        L.run_nf(st, gt[:2], sz, SNR, 0)          # builds & caches the axis
        A = int(2 * 60 / 0.5) + 1                  # doa_range=60, doa_resolution=0.5
        R = None
        try:
            key = (Sx, round(float(SNR), 3))
            (_p, mus, _s), _ = L._NFC[key]
            R = int(mus.ranges_dict.shape[0])
        except Exception:
            R = A                                  # fallback if introspection fails
        per_axis, parts_nf = macs_nf(Sx, A, R)
        nf_macs = 2 * per_axis                      # two axes (x and y)
        macs['NF-Subspace'] = nf_macs
        notes['NF-Subspace'] = (f"per axis: cov {parts_nf['cov']} + "
                                f"EVD~{parts_nf['eig']} (order est.) + "
                                f"search {parts_nf['search']} "
                                f"(A={A}, R={R}); x2 axes")

    # ── timing ────────────────────────────────────────────────────────────────
    print("\n  Timing (median of "
          f"{REP} runs)...")
    t_us = {}
    t_us['MF']     = per_snapshot_us(lambda: L.run_mf(st, Yc),    args.n, REP)
    t_us['MUSIC']  = per_snapshot_us(lambda: L.run_music(st, Yc), args.n, REP)
    t_us['MT-CNN'] = per_snapshot_us(lambda: L.run_mtcnn(st, Ys), args.n, REP)
    if st['mfcnn'] is not None:
        t_us['MF-CNN'] = per_snapshot_us(lambda: L.run_mfcnn(st, Yc), args.n, REP)
    if st['with_nf']:
        t_us['NF-Subspace'] = per_snapshot_us(
            lambda: L.run_nf(st, gt[:args.nf_n], sz, SNR, 0), args.nf_n,
            max(3, REP // 2))

    # ── report ──────────────────────────────────────────────────────────────
    order = [m for m in L.METHODS if m in macs]
    print(f"\n  {'Method':<14}{'MACs':>14}{'Time [us]':>14}")
    print("  " + "-" * 42)
    for m in order:
        tt = t_us.get(m, float('nan'))
        print(f"  {m:<14}{macs[m]:>14,}{tt:>14.2f}")
    print()
    if mt_params is not None:
        print(f"  MT-CNN params: {mt_params:,}")
    if mfcnn_params is not None:
        print(f"  MF-CNN param-net params: {mfcnn_params:,}")
    for m in order:
        if m in notes:
            print(f"  [{m}] {notes[m]}")

    # ── CSV ───────────────────────────────────────────────────────────────────
    csv_path = os.path.join(TAB, 'exp44_complexity.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'macs', 'time_us_per_snapshot', 'notes'])
        for m in order:
            w.writerow([m, macs[m], f'{t_us.get(m, float("nan")):.4f}',
                        notes.get(m, '')])
    print(f"\n  Saved -> {csv_path}")

    # ── measured LaTeX table ──────────────────────────────────────────────────
    tex1 = os.path.join(TAB, 'exp44_complexity_measured.tex')
    with open(tex1, 'w') as f:
        f.write("\\begin{table}[t]\n  \\centering\n")
        f.write("  \\caption{Per-snapshot multiply--accumulate operations (MACs) "
                "and measured single-thread CPU inference time. A complex MAC is "
                "counted as four real MACs; CNN MACs are exact forward-hook "
                "counts. Subspace methods are eigendecomposition-bound, so their "
                "time exceeds what the MAC count alone implies.}\n")
        f.write("  \\label{tab:complexity_measured}\n")
        f.write("  \\begin{tabular}{lrr}\n    \\toprule\n")
        f.write("    Method & MACs & Time [\\textmu s] \\\\\n    \\midrule\n")
        for m in order:
            tt = t_us.get(m, float('nan'))
            f.write(f"    {m} & {macs[m]:,} & {tt:.2f} \\\\\n")
        f.write("    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")
    print(f"  Saved -> {tex1}")

    # ── big-O LaTeX table (static) ────────────────────────────────────────────
    tex2 = os.path.join(TAB, 'exp44_complexity_bigo.tex')
    with open(tex2, 'w') as f:
        f.write("\\begin{table}[t]\n  \\centering\n")
        f.write("  \\caption{Asymptotic per-snapshot time complexity. "
                "$S$: array elements; $G$: grid points per spatial axis "
                "($G^2$ search grid); $N=\\sqrt{S}$: per-axis ULA length and "
                "$G_\\theta,G_\\rho$ the angle/range grid for the near-field "
                "baseline.}\n")
        f.write("  \\label{tab:complexity_bigo}\n")
        f.write("  \\begin{tabular}{ll}\n    \\toprule\n")
        f.write("    Method & Time complexity \\\\\n    \\midrule\n")
        f.write("    MF & $\\mathcal{O}(G^2 S)$ \\\\\n")
        f.write("    MF-CNN & $\\mathcal{O}(G^2 S)$ + net; "
                "rebuild $\\mathcal{O}(G^2 S^2)$ per traj. \\\\\n")
        f.write("    MUSIC & $\\mathcal{O}(S^3 + G^2 S^2)$ \\\\\n")
        f.write("    MT-CNN & $\\mathcal{O}(S)$ (network, grid-free) \\\\\n")
        f.write("    NF-Subspace & $\\mathcal{O}(N^3 + G_\\theta G_\\rho N^2)$ "
                "per axis \\\\\n")
        f.write("    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")
    print(f"  Saved -> {tex2}\nDone.")


if __name__ == '__main__':
    main()
