"""Figure 2: retained fractions phi^f_PD(t), phi^f_FD(t) under the cascade f(d)=1+c e^{-d/D}
for c = 0 (field of bullets), 2, 5; lambda=1, mu=0, nu=0.5, kappa=1, D=0.5.
Computed by the age representation: for each age tau on a grid, the survival probability of a typical
clade of age tau with its environment is estimated from REPS simulated clades (exact carrier recursion
for features) and integrated against the age weight pi_theta. REPS=1500 in the paper (slow: ~hours);
set REPS smaller for a quick test.

Self-contained: python3 <this file>  (needs numpy, matplotlib). Writes the figure next to the script.
"""
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
rng = np.random.default_rng(1)

# ---------- coalescent point process (depths H with P(H>=z)=1/W(z)) and clade tree
def W(z, lam, mu):
    return 1 + lam/(lam-mu)*(np.exp((lam-mu)*z)-1)

def Hinv(u, lam, mu):               # quantile: W(z)=1/u
    return np.log(1 + (lam-mu)/lam*(1/u-1))/(lam-mu)

def sample_H(lam, mu, lo=0.0, hi=np.inf, size=1):
    # H conditioned on lo < H <= hi  <=>  U in [1/W(hi), 1/W(lo))
    ulo = 1/W(hi, lam, mu) if np.isfinite(hi) else 0.0
    uhi = 1/W(lo, lam, mu)
    u = rng.uniform(ulo, uhi, size)
    return Hinv(u, lam, mu)

class Node:
    __slots__ = ("h", "len", "kids", "leaf", "lo", "hi")

def build(H, i, j, parent_h):
    nd = Node(); nd.lo, nd.hi = i, j
    if i == j:
        nd.h, nd.len, nd.kids, nd.leaf = 0.0, parent_h, [], i
        return nd
    k = i + 1 + int(np.argmax(H[i+1:j+1]))   # split depth H[k]
    nd.h = H[k]; nd.len = parent_h - nd.h; nd.leaf = -1
    nd.kids = [build(H, i, k-1, nd.h), build(H, k, j, nd.h)]
    return nd

def rvals(nd, inset, nu, out):
    """out[id(nd)] = P(feature at top of nd's edge reaches an inset-leaf in sub(nd))"""
    if nd.leaf >= 0:
        r = np.exp(-nu*nd.len) * (1.0 if inset[nd.leaf] else 0.0)
    else:
        prod = 1.0
        for c in nd.kids:
            prod *= 1 - rvals(c, inset, nu, out)
        r = np.exp(-nu*nd.len) * (1 - prod)
    out[id(nd)] = r
    return r

# ---------- cascade (threshold construction), typical clade with environment, survival probabilities
def cascade_death_times(dep, f, kappa, tmax):
    """Return death times (inf if alive at tmax) for the step-by-step catalytic cascade."""
    N = len(dep)
    D = np.zeros((N, N))
    for i in range(N-1):
        D[i, i+1:] = 2*np.maximum.accumulate(dep[i+1:])
    D = np.maximum(D, D.T)
    F = f(D); np.fill_diagonal(F, 1.0)
    rates = np.full(N, kappa); alive = np.ones(N, bool); s = 0.0
    T = np.full(N, np.inf)
    while alive.any():
        tot = rates[alive].sum()
        s += rng.exponential(1/tot)
        if s > tmax: break
        idx = np.flatnonzero(alive)
        x = idx[rng.choice(len(idx), p=rates[idx]/tot)]
        alive[x] = False; T[x] = s; rates *= F[:, x]
    return T

def one_clade(lam, mu, nu, tau, Hcut):
    qT = 1/W(tau, lam, mu); n = rng.geometric(qT)
    Hin = np.concatenate([[0.0], sample_H(lam, mu, 0, tau, n-1)]) if n > 1 else np.array([0.0])
    def side():
        deps = []; hb = sample_H(lam, mu, tau, np.inf, 1)[0]
        if hb > Hcut: return [hb], 0
        deps.append(hb)
        while True:
            hs = sample_H(lam, mu, 0, np.inf, 64); over = np.flatnonzero(hs > Hcut)
            if len(over): deps.extend(hs[:over[0]].tolist()); break
            deps.extend(hs.tolist())
        return deps, len(deps)
    L, nL = side(); R, nR = side()
    dep = np.array([0.0] + (list(reversed(L[1:])) if nL else []) + ([L[0]] if nL else []) +
                   list(Hin[1:]) + ([R[0]] if nR else []) + (R[1:] if nR else []))
    return Hin, n, nL, dep

def psi_estimates(lam, mu, nu, tau, kappa, f, Hcut, ts, reps):
    """Returns (Psi_PD(t), Psi_FD(t)) for all t in ts: PD = P(C meets S_t); FD = E[j]/E[p]."""
    cPD = np.zeros(len(ts)); numFD = np.zeros(len(ts)); denFD = 0.0
    for _ in range(reps):
        Hin, n, nL, dep = one_clade(lam, mu, nu, tau, Hcut)
        T = cascade_death_times(dep, f, kappa, ts[-1])
        Tc = T[nL:nL+n]
        root = build(Hin, 0, n-1, tau)
        r = {}; pA = rvals(root, np.ones(n, bool), nu, r); denFD += pA
        for k, t in enumerate(ts):
            sig = Tc > t
            cPD[k] += float(sig.any())
            if sig.any():
                r2 = {}; numFD[k] += rvals(root, sig, nu, r2)
    return cPD/reps, numFD/denFD

def R1(tau, lam, th):
    if abs(lam-th) < 1e-12: return 1/(1+lam*tau)
    return (lam-th)/(lam-th*np.exp(-(lam-th)*tau))

def Wt(z, lam, th):
    if abs(lam-th) < 1e-12: return 1+lam*z
    return 1+lam/(lam-th)*(np.exp((lam-th)*z)-1)

def phi_fob_exact(lam, mu, th, s, taus):
    # eq (phitheta): int e^{-(lam-mu)tau} R^s / int e^{-(lam-mu)tau} R^1, with R^s = R^1 * sW/(1-s+sW)
    w = np.exp(-(lam-mu)*taus)*np.array([R1(t, lam, th) for t in taus])
    rho = np.array([s*Wt(t, lam, th)/(1-s+s*Wt(t, lam, th)) for t in taus])
    return np.trapezoid(w*rho, taus)/np.trapezoid(w, taus)

# ================= Figure 2 =================
lam, mu, nu, kappa, D = 1.0, 0.0, 0.5, 1.0, 0.5
REPS = 1500
ts = np.linspace(0.1, 3.0, 12)
taus = np.concatenate([np.linspace(0.05, 2.0, 14), np.linspace(2.3, 6.0, 9)])

def phi_curves(c):
    f = (lambda d: 1 + c*np.exp(-d/D)) if c != 0 else (lambda d: np.ones_like(d))
    Hcut = (D/2)*np.log(abs(c)/1e-3) if c != 0 else 0.0     # beyond this distance f-1 < 1e-3 is ignored
    PD = np.zeros((len(taus), len(ts))); FD = np.zeros((len(taus), len(ts)))
    for i, tau in enumerate(taus):
        PD[i], FD[i] = psi_estimates(lam, mu, nu, tau, kappa, f, Hcut, ts, REPS)
    wPD = np.exp(-(lam-mu)*taus)*np.array([R1(t, lam, mu) for t in taus])
    wFD = np.exp(-(lam-mu)*taus)*np.array([R1(t, lam, mu+nu) for t in taus])
    phiPD = [np.trapezoid(wPD*PD[:, k], taus)/np.trapezoid(wPD, taus) for k in range(len(ts))]
    phiFD = [np.trapezoid(wFD*FD[:, k], taus)/np.trapezoid(wFD, taus) for k in range(len(ts))]
    return np.array(phiPD), np.array(phiFD)

plt.rcParams.update({"font.size": 14, "axes.labelsize": 18, "legend.fontsize": 12, "xtick.labelsize": 14, "ytick.labelsize": 14})
fig, ax = plt.subplots(figsize=(7.2, 6.2))
for c, lab, col in [(0, "field of bullets ($c=0$)", "#1f77b4"), (2, "catalyst $c=2$", "#ff7f0e"), (5, "catalyst $c=5$", "#d62728")]:
    phiPD, phiFD = phi_curves(c); print("c =", c, "done")
    ax.plot(ts, phiPD, "-o", color=col, lw=2.2, ms=5, label=r"$\varphi^f_{PD}$, "+lab)
    ax.plot(ts, phiFD, "--s", color=col, lw=2.2, ms=5, label=r"$\varphi^f_{FD}$, "+lab)
ax.set_xlabel(r"time $t$ of the cascade"); ax.set_ylabel("retained fraction")
ax.set_ylim(0, 1); ax.set_xlim(0, 3.05); ax.grid(alpha=0.3)
ax.set_title(r"$\lambda=1,\ \mu=0,\ \nu=0.5,\ \kappa=1,\ D=0.5$", fontsize=13)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
fig.tight_layout(); fig.savefig("fig2_phi_cascade.pdf"); fig.savefig("fig2_phi_cascade.png", dpi=160)
