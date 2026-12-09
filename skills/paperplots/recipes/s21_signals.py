"""21. Signals and dynamics: spectra, wavelets, recurrence, phase portraits,
bifurcation, Poincaré sections, Bode and Nyquist."""
import matplotlib.pyplot as plt
import numpy as np

import paperplots as pp
from _registry import recipe

FS = lambda: plt.rcParams["legend.fontsize"]  # noqa: E731


def _eeg(seed=0, sr=250, sec=20):
    rng = np.random.default_rng(seed)
    t = np.arange(0, sec, 1 / sr)
    x = 1.2 * np.sin(2 * np.pi * 10 * t) + 0.5 * np.sin(2 * np.pi * 50 * t) \
        + np.cumsum(rng.normal(0, 0.15, t.size)) * 0.2 + rng.normal(0, 0.8, t.size)
    return t, x - x.mean(), sr


@recipe("Power spectrum (Welch periodogram)")
def periodogram(fig):
    ax = fig.subplots()
    t, x, sr = _eeg()
    n = 512                                              # Welch: Hann windows, 50 % overlap
    w = np.hanning(n)
    segs = [x[i:i + n] * w for i in range(0, len(x) - n, n // 2)]
    P = np.mean([np.abs(np.fft.rfft(s)) ** 2 for s in segs], 0) / (sr * (w ** 2).sum())
    f = np.fft.rfftfreq(n, 1 / sr)
    ax.semilogy(f, P, color=pp.FOCAL, lw=1)
    for f0, name in ((10, "alpha (10 Hz)"), (50, "mains (50 Hz)")):
        k = np.argmin(np.abs(f - f0))
        ax.annotate(name, (f[k], P[k]), xytext=(8, 2), textcoords="offset points", fontsize=FS(),
                    color=pp.TEXT)
    ax.set_xlim(0, 80)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(r"PSD ($\mu$V$^2$/Hz, log)")


@recipe("Wavelet scalogram (time-frequency)", width="full", aspect=0.33)
def scalogram(fig):
    ax = fig.subplots()
    sr = 200
    t = np.arange(0, 6, 1 / sr)
    x = np.sin(2 * np.pi * (2 + 2.5 * t) * t)                       # chirp
    x += 1.5 * np.exp(-((t - 4.5) / 0.15) ** 2) * np.sin(2 * np.pi * 40 * t)   # burst
    x += np.random.default_rng(1).normal(0, 0.3, t.size)
    freqs = np.geomspace(1, 60, 70)
    X = np.fft.fft(x)
    om = 2 * np.pi * np.fft.fftfreq(t.size, 1 / sr)
    W = np.empty((freqs.size, t.size))
    for i, f in enumerate(freqs):                        # Morlet (w0 = 6) in the Fourier domain
        s = 6 / (2 * np.pi * f)
        psi = np.pi ** -0.25 * np.exp(-0.5 * (s * om - 6) ** 2) * (om > 0)
        W[i] = np.abs(np.fft.ifft(X * psi * np.sqrt(2 * np.pi * s * sr))) ** 2
    m = ax.pcolormesh(t, freqs, W / W.max(), cmap="magma", shading="auto", rasterized=True)
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    cb = fig.colorbar(m, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label("Normalised power")
    cb.outline.set_visible(False)


@recipe("Recurrence plot", aspect=1.05)
def recurrence(fig):
    ax = fig.subplots()
    x = np.empty(400)
    x[0] = 0.4
    r = np.r_[np.full(200, 3.5), np.full(200, 3.9)]       # periodic, then chaotic
    for i in range(1, x.size):
        x[i] = r[i] * x[i - 1] * (1 - x[i - 1])
    R = np.abs(x[:, None] - x[None]) < 0.05
    ax.imshow(R, cmap="Greys", origin="lower", interpolation="nearest")
    ax.axvline(200, color=pp.FOCAL, lw=0.8, ls="--")
    ax.axhline(200, color=pp.FOCAL, lw=0.8, ls="--")
    ax.set_xlabel("Time step i")
    ax.set_ylabel("Time step j")
    ax.set_title("logistic map: r = 3.5 (periodic) | r = 3.9 (chaotic)", fontsize=FS(), loc="left")


@recipe("Phase portrait (stream plot)", aspect=0.9)
def stream_plot(fig):
    ax = fig.subplots()
    th, om = np.meshgrid(np.linspace(-2 * np.pi, 2 * np.pi, 80), np.linspace(-3, 3, 60))
    dth, dom = om, -np.sin(th) - 0.25 * om                # damped pendulum
    speed = np.hypot(dth, dom)
    ax.streamplot(th, om, dth, dom, color=speed, cmap="Greys", density=1.1, linewidth=0.6,
                  arrowsize=0.6)
    y = np.array([-2 * np.pi + 0.1, 2.9])                # one trajectory, integrated
    path = [y.copy()]
    for _ in range(4000):
        k = lambda v: np.array([v[1], -np.sin(v[0]) - 0.25 * v[1]])  # noqa: E731
        k1 = k(y); k2 = k(y + 0.005 * k1); k3 = k(y + 0.005 * k2); k4 = k(y + 0.01 * k3)
        y = y + 0.01 / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        path.append(y.copy())
    path = np.array(path)
    ax.plot(path[:, 0], path[:, 1], color=pp.FOCAL, lw=1.4)
    ax.plot([-2 * np.pi, 0, 2 * np.pi], [0, 0, 0], "o", color=pp.FOCAL, ms=4)
    ax.plot([-np.pi, np.pi], [0, 0], "o", ms=4, mfc="white", mec=pp.TEXT)
    ax.set_xticks(np.arange(-2, 3) * np.pi, [r"$-2\pi$", r"$-\pi$", "0", r"$\pi$", r"$2\pi$"])
    ax.set_xlim(-2 * np.pi, 2 * np.pi)
    ax.set_ylim(-3, 3)
    ax.set_xlabel(r"Angle $\theta$")
    ax.set_ylabel(r"Angular velocity $\dot\theta$")
    ax.set_title("filled = stable, open = saddle", fontsize=FS(), loc="left")


@recipe("Bifurcation diagram (logistic map)", aspect=0.8)
def bifurcation(fig):
    ax = fig.subplots()
    r = np.linspace(2.8, 4.0, 1600)
    x = np.full_like(r, 0.5)
    for _ in range(600):                                  # burn-in
        x = r * x * (1 - x)
    R, X = [], []
    for _ in range(150):
        x = r * x * (1 - x)
        R.append(r.copy()); X.append(x.copy())
    ax.scatter(np.ravel(R), np.ravel(X), s=0.05, color=pp.TEXT, lw=0, alpha=0.4, rasterized=True)
    for r0, name, y in ((3.0, "period 2", 1.02), (3.449, "period 4", 1.02), (3.5699, "chaos", 1.1)):
        ax.axvline(r0, color=pp.FOCAL, lw=0.6, ls=":")
        ax.text(r0, y, name, color=pp.FOCAL, fontsize=FS(), va="bottom", ha="center",
                transform=ax.get_xaxis_transform())
    ax.set_xlim(2.8, 4.0)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Growth rate r")
    ax.set_ylabel(r"Long-run $x$")


@recipe("Poincaré section (forced Duffing oscillator)", aspect=0.9)
def poincare(fig):
    ax = fig.subplots()
    rng = np.random.default_rng(2)
    n = 300                                               # many trajectories at once
    x, v = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
    w, steps = 1.0, 100
    dt = 2 * np.pi / w / steps
    f = lambda t, x, v: (v, x - x ** 3 - 0.25 * v + 0.3 * np.cos(w * t))  # noqa: E731
    pts, t = [], 0.0
    for period in range(120):
        for _ in range(steps):                            # RK4
            a1, b1 = f(t, x, v)
            a2, b2 = f(t + dt / 2, x + dt / 2 * a1, v + dt / 2 * b1)
            a3, b3 = f(t + dt / 2, x + dt / 2 * a2, v + dt / 2 * b2)
            a4, b4 = f(t + dt, x + dt * a3, v + dt * b3)
            x = x + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
            v = v + dt / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
            t += dt
        if period >= 20:                                  # sample once per forcing period
            pts.append(np.c_[x, v])
    P = np.vstack(pts)
    ax.scatter(P[:, 0], P[:, 1], s=0.3, color=pp.FOCAL, lw=0, rasterized=True)
    ax.set_xlabel(r"Position $x$")
    ax.set_ylabel(r"Velocity $\dot x$")
    ax.set_title(r"sampled once per forcing period ($\gamma$ = 0.3)", fontsize=FS(), loc="left")


def _second_order(w, zeta):
    s = 1j * w
    return 1 / (s ** 2 + 2 * zeta * s + 1)


@recipe("Bode plot (magnitude + phase)", aspect=0.9)
def bode(fig):
    a, b = fig.subplots(2, 1, sharex=True, gridspec_kw=dict(hspace=0.1))
    w = np.logspace(-1.5, 1.5, 400)
    for zeta, c in ((0.1, pp.FOCAL), (0.4, "#E69F00"), (1.0, pp.NEUTRAL)):
        H = _second_order(w, zeta)
        a.semilogx(w, 20 * np.log10(np.abs(H)), color=c, label=rf"$\zeta$ = {zeta}")
        b.semilogx(w, np.degrees(np.unwrap(np.angle(H))), color=c)
    a.set_ylabel("Magnitude (dB)")
    a.set_ylim(-60, 18)
    a.legend(loc="lower left", ncols=3)
    b.set_ylabel("Phase (°)")
    b.set_yticks([0, -90, -180])
    b.set_xlabel(r"Frequency $\omega/\omega_n$ (log)")


@recipe("Nyquist plot", aspect=1.0)
def nyquist(fig):
    ax = fig.subplots()
    w = np.logspace(-2, 2, 2000)
    for K, c in ((1.5, pp.FOCAL), (4.0, "#D55E00")):
        s = 1j * w
        L = K / (s * (s + 1) * (0.5 * s + 1))                   # open-loop transfer function
        ax.plot(L.real, L.imag, color=c, lw=1.2, label=f"K = {K:g}")
        ax.plot(L.real, -L.imag, color=c, lw=0.8, ls="--")
        k = np.argmin(np.abs(np.abs(L) - 1.3))              # direction arrow, inside the view
        ax.annotate("", (L.real[k + 40], L.imag[k + 40]), (L.real[k], L.imag[k]),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=1))
    ax.plot(-1, 0, "+", color=pp.TEXT, ms=9, mew=1.6, zorder=4)
    ax.set_xlim(-2.6, 0.6)
    ax.set_ylim(-1.6, 1.6)
    ax.set_aspect("equal")
    ax.set_xlabel("Re L(jω)")
    ax.set_ylabel("Im L(jω)")
    ax.legend(loc="upper right")
    ax.set_title("+ = −1; K = 4 encircles it → unstable (dashed: ω < 0)",
                 fontsize=FS(), loc="left")
