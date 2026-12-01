"""Lecture 16 figures. Run from lectures/lecture16:  python3 scripts/make_figures.py  (numpy, scipy, matplotlib).
Langevin dX = -U'(X) dt + sqrt(2) dW, generator Af = f'' - U' f'. Its spectrum equals that of the Schrodinger
operator -psi'' + V psi, V = U'^2/4 - U''/2 (ground-state transform psi = f e^{-U/2}), which we discretize by
Chebyshev collocation on [-L, L] with Dirichlet conditions (Lecture 14)."""
import os, numpy as np, matplotlib
from scipy.linalg import eig
matplotlib.use("Agg"); import matplotlib.pyplot as plt
BLUE, ORANGE, GREY, GREEN, BG, INK = "#2563eb", "#ea580c", "#8a857b", "#15803d", "#fbfaf7", "#1c1b19"
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": BG, "axes.facecolor": BG, "svg.fonttype": "path"})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures"); os.makedirs(OUT, exist_ok=True)
PREV = os.environ.get("PREVIEW")

def cheb(N):
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.hstack([2, np.ones(N - 1), 2]) * (-1) ** np.arange(N + 1)
    D = np.outer(c, 1 / c) / (x[:, None] - x[None, :] + np.eye(N + 1))
    return D - np.diag(D.sum(1)), x

def langevin_spectrum(dU, d2U, L=2.6, N=160, k=4):
    D, t = cheb(N); x = L * t; D = D / L
    V = dU(x) ** 2 / 4 - d2U(x) / 2
    H = (-(D @ D) + np.diag(V))[1:-1, 1:-1]
    lam = np.sort(eig(H, right=False).real)
    return lam[:k]

def checks():
    # OU: spectrum 0, 1, 2, 3 (Hermite)
    lam = langevin_spectrum(lambda x: x, lambda x: np.ones_like(x), L=12, N=120)
    print("OU spectrum (should be 0,1,2,3):", np.round(lam, 6))
    # Gaussian N(0, s^2): U = x^2/(2 s^2), gap = 1/s^2 = kappa
    s = 0.5; lam = langevin_spectrum(lambda x: x / s ** 2, lambda x: np.ones_like(x) / s ** 2, L=8, N=120)
    print("N(0, 0.25) gap (should be 4 = kappa):", np.round(lam[1], 6))
    # strongly convex non-Gaussian U = x^2/2 + x^4/4: kappa = 1, gap >= 1
    lam = langevin_spectrum(lambda x: x + x ** 3, lambda x: 1 + 3 * x ** 2, L=6, N=140)
    print("U = x^2/2 + x^4/4 (kappa = 1): gap =", np.round(lam[1], 4))

def fig_doublewell():
    as_ = np.linspace(0.5, 8, 16); gaps = []
    for a in as_:
        lam = langevin_spectrum(lambda x: 4 * a * x * (x ** 2 - 1), lambda x: a * (12 * x ** 2 - 4))
        gaps.append(lam[1])
    gaps = np.array(gaps); ek = 4 * np.sqrt(2) * as_ / np.pi * np.exp(-as_)
    for a, g, e in zip(as_[::3], gaps[::3], ek[::3]): print(f"double well a={a:.1f}: gap {g:.3e}, Eyring-Kramers {e:.3e}, ratio {g/e:.3f}")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2)); ax = axes[0]; x = np.linspace(-1.9, 1.9, 400)
    for a, c in ((1, GREEN), (3, BLUE), (6, ORANGE)):
        U = a * (x ** 2 - 1) ** 2; dens = np.exp(-U); dens /= np.trapezoid(dens, x)
        ax.plot(x, dens, color=c, lw=2, label=f"$a={a}$")
    ax.set_xlabel("$x$"); ax.set_title(r"$\pi\propto e^{-U}$, $\ U=a(x^2-1)^2$, barrier $\Delta U=a$", fontsize=12); ax.legend(frameon=False)
    ax = axes[1]
    ax.semilogy(as_, gaps, "o", color=BLUE, ms=6, label=r"spectral gap $\lambda_2$ (collocation)")
    ax.semilogy(as_, ek, "-", color=INK, lw=1.6, label=r"Eyring–Kramers $\frac{4\sqrt{2}\,a}{\pi}e^{-a}$")
    ax.set_xlabel(r"barrier height $a$"); ax.legend(frameon=False, fontsize=10); ax.set_title("metastability: the gap is exponentially small", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "doublewell.svg"), bbox_inches="tight")
    if PREV: fig.savefig(PREV + "-dw.png", dpi=70, bbox_inches="tight")

if __name__ == "__main__":
    checks(); fig_doublewell(); print("wrote figures/doublewell.svg")
