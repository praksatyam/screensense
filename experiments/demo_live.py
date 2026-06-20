import os, sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')

import comparison_lib as L


# ── backend (GUI-agnostic) ────────────────────────────────────────────────────
class DemoEngine:
    """Simulate one snapshot per call and localise it with the enabled methods."""

    DEFAULTS = dict(snr_db=25.0, permittivity=17.5,
                    skin_depth=1.533e-3, hover=10.0e-3)

    def __init__(self, Sx=7, Sy=7, freqs=(27e9, 28e9, 29e9),
                 methods=('MT-CNN', 'MF-CNN', 'NF-Subspace'),
                 smooth=0.0, seed=0):
        self.Sx, self.Sy = Sx, Sy
        self.freqs = list(freqs)
        self.methods = list(methods)
        self.smooth = float(smooth)          # 0 = raw, ->1 = heavier display smoothing
        self.params = dict(self.DEFAULTS)
        self._seed = seed
        self._k = 0
        self._last = {}                      # for optional EMA display smoothing
        self._build()

    # -- setup ----------------------------------------------------------------
    def _build(self):
        mt = os.path.join(L.CKPT, f'multitone_cnn_{self.Sx}x{self.Sy}.pt')
        if not os.path.exists(mt):
            mt = os.path.join(L.CKPT, 'multitone_cnn.pt')   # fall back to 7x7 default
        self.st = L.build_setup(self.Sx, self.Sy, self.freqs, mt, None)
        self.XM, self.YM = self.st['XM'], self.st['YM']
        self.array_xy = self.st['array_pos'][:, :2]
        self._mfcnn_warned = False

    def set_param(self, **kw):
        """Update sim parameters; rebuild only if the array size changes."""
        resize = False
        if 'Sx' in kw or 'Sy' in kw:
            self.Sx = int(kw.get('Sx', self.Sx))
            self.Sy = int(kw.get('Sy', self.Sy))
            resize = True
        for k in self.DEFAULTS:
            if k in kw:
                self.params[k] = float(kw[k])
        if resize:
            self._build()

    def set_methods(self, methods):
        self.methods = list(methods)

    def _next_seed(self):
        self._k += 1
        return self._seed + self._k

    # -- one frame ------------------------------------------------------------
    def step(self, fx, fy):
        """Return {'truth':(x,y), 'preds':{m:(x,y)}, 'mag': |y| per element}."""
        fx = float(np.clip(fx, -self.XM, self.XM))
        fy = float(np.clip(fy, -self.YM, self.YM))
        pos = np.array([[fx, fy, self.params['hover']]])

        seed = self._next_seed()
        Ys = L.sim_cube(self.st, pos, self.params['permittivity'],
                        self.params['skin_depth'], self.params['snr_db'], seed)
        Yc = Ys[self.st['ctr']]
        mag = np.abs(np.asarray(Yc).reshape(-1))    # aligned with array_xy

        preds = {}
        if 'MT-CNN' in self.methods:
            preds['MT-CNN'] = L.run_mtcnn(self.st, Ys)[-1]
        if 'MF-CNN' in self.methods:
            try:
                p = L.run_mfcnn(self.st, Yc)
                if p is not None:
                    preds['MF-CNN'] = p[-1]
            except Exception as e:
                if not self._mfcnn_warned:
                    print(f"  [MF-CNN] single-shot failed ({e}); "
                          f"consider a small rolling buffer for it.")
                    self._mfcnn_warned = True
        if 'NF-Subspace' in self.methods and self.st['with_nf']:
            p = L.run_nf(self.st, pos[:, :2], 0.0,
                         self.params['snr_db'], seed)
            if p is not None:
                preds['NF-Subspace'] = p[-1]

        if self.smooth > 0:                  # optional display-only EMA
            a = self.smooth
            for m, xy in preds.items():
                prev = self._last.get(m, xy)
                preds[m] = a * np.asarray(prev) + (1 - a) * np.asarray(xy)
                self._last[m] = preds[m]

        return {'truth': (fx, fy), 'preds': preds, 'mag': mag}


# ── matplotlib GUI ────────────────────────────────────────────────────────────
def main():
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider, CheckButtons
    from matplotlib.animation import FuncAnimation
    from collections import deque

    # presentation-scale typography
    plt.rcParams.update({
        'font.size': 16, 'axes.titlesize': 20, 'axes.titleweight': 'bold',
        'axes.labelsize': 17, 'xtick.labelsize': 13, 'ytick.labelsize': 13,
        'legend.fontsize': 14, 'figure.titlesize': 24,
    })

    eng = DemoEngine()
    MM = 1e3
    XM, YM = eng.XM * MM, eng.YM * MM
    TRACE = 140
    k0 = float(L.K0)                          # centre-tone wavenumber [rad/m]

    fig = plt.figure(figsize=(16, 9))
    fig.suptitle('ScreenAnt — Live Finger Localization on a Transparent 7×7 Array',
                 fontweight='bold')

    # ── panel 1: tracking ────────────────────────────────────────────────────
    ax = fig.add_axes([0.045, 0.40, 0.40, 0.50])
    ax.set_xlim(-XM * 1.1, XM * 1.1); ax.set_ylim(-YM * 1.1, YM * 1.1)
    ax.set_aspect('equal'); ax.set_xlabel('x [mm]'); ax.set_ylabel('y [mm]')
    ax.set_title('Localization (move mouse over this panel)')
    ax.scatter(eng.array_xy[:, 0] * MM, eng.array_xy[:, 1] * MM,
               s=26, c='0.82', marker='s', zorder=0)

    methods_all = ['MT-CNN', 'MF-CNN', 'NF-Subspace']
    truth_dot, = ax.plot([], [], 'o', ms=16, mfc='none', mec='k',
                         mew=2.5, label='Finger', zorder=5)
    truth_tr,  = ax.plot([], [], '-', color='k', lw=1.4, alpha=0.4, zorder=2)
    dots, trs, hist = {}, {}, {}
    for m in methods_all:
        dots[m], = ax.plot([], [], L.MARK[m], ms=14,
                           color=L.COLORS[m], label=m, zorder=4)
        trs[m],  = ax.plot([], [], '-', color=L.COLORS[m], lw=2.0,
                           alpha=0.7, zorder=3)
        hist[m] = deque(maxlen=TRACE)
    hist['truth'] = deque(maxlen=TRACE)
    ax.legend(loc='upper right', fontsize=14, framealpha=0.9)

    # ── panel 2: wave propagation / interference (illustrative near-field) ────
    ax_f = fig.add_axes([0.50, 0.50, 0.27, 0.40])
    ax_f.set_aspect('equal'); ax_f.set_xticks([]); ax_f.set_yticks([])
    ax_f.set_title('Wave field  (array illumination + finger scatter)')
    NG = 90
    fx_lin = np.linspace(-XM * 1.15, XM * 1.15, NG) / MM
    fy_lin = np.linspace(-YM * 1.15, YM * 1.15, NG) / MM
    GX, GY = np.meshgrid(fx_lin, fy_lin)
    Z_OBS = eng.params['hover'] / 2.0         # observation slice between array & finger
    # incident field from the array elements (static; elements do not move)
    INC = np.zeros((NG, NG), dtype=complex)
    for (ex, ey) in eng.array_xy:
        r = np.sqrt((GX - ex)**2 + (GY - ey)**2 + Z_OBS**2)
        INC += np.exp(-1j * k0 * r) / r
    INC /= (np.sqrt(np.mean(np.abs(INC)**2)) + 1e-12)   # unit RMS
    field_im = ax_f.imshow(np.real(INC), origin='lower', cmap='RdBu_r',
                           extent=[-XM * 1.15, XM * 1.15, -YM * 1.15, YM * 1.15],
                           vmin=-2.5, vmax=2.5, interpolation='bilinear', animated=True)
    fimark, = ax_f.plot([], [], 'o', ms=14, mfc='none', mec='k', mew=2.5, zorder=5)

    # ── panel 3: array response magnitude (the real footprint) ────────────────
    ax_h = fig.add_axes([0.815, 0.50, 0.165, 0.40])
    ax_h.set_aspect('equal'); ax_h.set_xticks([]); ax_h.set_yticks([])
    ax_h.set_title('Array response |y|', fontsize=18)
    heat = ax_h.scatter(eng.array_xy[:, 0] * MM, eng.array_xy[:, 1] * MM,
                        s=320, c=np.zeros(len(eng.array_xy)), marker='s',
                        cmap='inferno', edgecolors='0.3', linewidths=0.5)

    # ── controls ──────────────────────────────────────────────────────────────
    state = {'fx': 0.0, 'fy': 0.0, 'auto': False, 't': 0.0, 'phase': 0.0}

    def on_move(ev):
        if ev.inaxes is ax and not state['auto']:
            state['fx'] = ev.xdata / MM
            state['fy'] = ev.ydata / MM
    fig.canvas.mpl_connect('motion_notify_event', on_move)

    def add_slider(y, label, lo, hi, val):
        a = fig.add_axes([0.56, y, 0.36, 0.035])
        s = Slider(a, label, lo, hi, valinit=val)
        s.label.set_fontsize(16); s.valtext.set_fontsize(14)
        return s
    s_snr  = add_slider(0.38, 'SNR [dB]',        -5, 30, eng.params['snr_db'])
    s_eps  = add_slider(0.31, 'Permittivity',     6, 35, eng.params['permittivity'])
    s_skin = add_slider(0.24, 'Skin depth [mm]', 0.5,  5, eng.params['skin_depth'] * MM)
    s_hov  = add_slider(0.17, 'Hover [mm]',        5, 20, eng.params['hover'] * MM)

    def on_slider(_):
        eng.set_param(snr_db=s_snr.val, permittivity=s_eps.val,
                      skin_depth=s_skin.val / MM, hover=s_hov.val / MM)
    for s in (s_snr, s_eps, s_skin, s_hov):
        s.on_changed(on_slider)

    cax = fig.add_axes([0.06, 0.06, 0.26, 0.26])
    cax.set_title('Methods / mode', fontsize=15, loc='left')
    labels = methods_all + ['AUTO (scripted path)']
    checks = CheckButtons(cax, labels, [True, True, True, False])
    for t in checks.labels:
        t.set_fontsize(15)

    def on_check(label):
        if label.startswith('AUTO'):
            state['auto'] = not state['auto']
        else:
            sel = [m for m, lab in zip(methods_all, labels[:3])
                   if checks.get_status()[labels.index(lab)]]
            eng.set_methods(sel)
            for m in methods_all:
                on = m in sel
                dots[m].set_visible(on); trs[m].set_visible(on)
    checks.on_clicked(on_check)

    # ── animation ──────────────────────────────────────────────────────────────
    def update(_):
        if state['auto']:
            state['t'] += 0.06
            state['fx'] = 0.8 * eng.XM * np.sin(state['t'])
            state['fy'] = 0.8 * eng.YM * np.sin(2 * state['t'])
        out = eng.step(state['fx'], state['fy'])
        tx, ty = out['truth']

        # tracking panel
        hist['truth'].append((tx * MM, ty * MM))
        arr = np.array(hist['truth'])
        truth_dot.set_data([tx * MM], [ty * MM])
        truth_tr.set_data(arr[:, 0], arr[:, 1])
        for m in methods_all:
            if m in out['preds']:
                px, py = out['preds'][m]
                hist[m].append((px * MM, py * MM))
                h = np.array(hist[m])
                dots[m].set_data([px * MM], [py * MM])
                trs[m].set_data(h[:, 0], h[:, 1])

        # array response panel
        heat.set_array(out['mag'])
        heat.set_clim(out['mag'].min(), out['mag'].max() + 1e-12)

        # wave-field panel: incident + finger scatter, phase advances each frame
        state['phase'] += 0.45
        rf = np.sqrt((GX - tx)**2 + (GY - ty)**2 +
                     (Z_OBS - eng.params['hover'])**2 + (2e-3)**2)
        fsc = 0.8 * np.exp(-1j * k0 * rf) / rf
        fsc /= (np.sqrt(np.mean(np.abs(fsc)**2)) + 1e-12)
        total = (INC + 0.9 * fsc) * np.exp(1j * state['phase'])
        field_im.set_data(np.real(total))
        fimark.set_data([tx * MM], [ty * MM])

        return []

    _anim = FuncAnimation(fig, update, interval=33, blit=False,
                          cache_frame_data=False)
    plt.show()


if __name__ == '__main__':
    main()