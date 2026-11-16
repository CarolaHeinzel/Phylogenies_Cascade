"""Figure 3 of the main text: retained fractions phi^f_PD(t) (solid) and phi^f_FD(t) (dashed/dotted)
on birth-death trees with lambda=1, mu=0, nu=3:
  - field of bullets with equal rates kappa=1 (c=0, filled blue markers),
  - catalysts f(d)=1+c e^{-d/D} with c=1 and c=5, D=0.5 (orange, red),
  - field of bullets with tree-dependent rates (open blue markers): kappa_x=0.05 if the clade of
    age TAU0=1 containing x has at least 3 leaves, kappa_x=3 otherwise.
Everything is computed by the age representation (survival probability of a typical clade of age tau,
estimated from REPS simulated clades, integrated against the age weight pi_theta).
Self-contained: python3 fig3_phi_one.py  (numpy, matplotlib). Paper settings: REPS as below (~5 min total).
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

# ================= parameters =================
lam, mu, nu, kappa, D = 1.0, 0.0, 3.0, 1.0, 0.5
ts = np.linspace(0.25, 4.0, 12)
taus = np.concatenate([np.linspace(0.05, 2.0, 14), np.linspace(2.3, 6.0, 9)])
REPS = {0: 1500, 1: 1200, 5: 1500}      # clades per age for c = 0, 1, 5
REPS_TREE, SEEDS = 500, 3               # tree-dependent rates: runs x clades per age
TAU0, KMIN, K_SAFE, K_RISK = 1.0, 3, 0.05, 3.0

wPD = np.exp(-(lam-mu)*taus)*np.array([R1(t, lam, mu) for t in taus])
wFD = np.exp(-(lam-mu)*taus)*np.array([R1(t, lam, mu+nu) for t in taus])
def average(PD, FD):
    return (np.array([np.trapezoid(wPD*PD[:, k], taus)/np.trapezoid(wPD, taus) for k in range(len(ts))]),
            np.array([np.trapezoid(wFD*FD[:, k], taus)/np.trapezoid(wFD, taus) for k in range(len(ts))]))

# ---------- catalysts with equal rates
curves = {}
for c, reps in REPS.items():
    f = (lambda d, c=c: 1 + c*np.exp(-d/D)) if c != 0 else (lambda d: np.ones_like(d))
    Hcut = (D/2)*np.log(c/1e-3) if c != 0 else 0.0
    PD = np.zeros((len(taus), len(ts))); FD = np.zeros((len(taus), len(ts)))
    for i, tau in enumerate(taus):
        PD[i], FD[i] = psi_estimates(lam, mu, nu, tau, kappa, f, Hcut, ts, reps)
    curves[c] = average(PD, FD); print("c =", c, "done", flush=True)

# ---------- field of bullets with tree-dependent rates
def rates_safe_big(dep):
    N = len(dep); r = np.empty(N); i = 0
    while i < N:
        j = i
        while j+1 < N and dep[j+1] < TAU0: j += 1
        r[i:j+1] = K_SAFE if (j-i+1) >= KMIN else K_RISK; i = j+1
    return r
def cascade_dt(dep, rates0, tmax):
    N = len(dep); rates = rates0.copy(); alive = np.ones(N, bool); s = 0.0; T = np.full(N, np.inf)
    while alive.any():
        tot = rates[alive].sum(); s += rng.exponential(1/tot)
        if s > tmax: break
        idx = np.flatnonzero(alive); x = idx[rng.choice(len(idx), p=rates[idx]/tot)]
        alive[x] = False; T[x] = s
    return T
def psi_tree(tau):
    cPD = np.zeros(len(ts)); numFD = np.zeros(len(ts)); denFD = 0.0
    for _ in range(REPS_TREE):
        Hin, n, nL, dep = one_clade(lam, mu, nu, tau, TAU0 + 1e-9)
        T = cascade_dt(dep, rates_safe_big(dep), ts[-1]); Tc = T[nL:nL+n]; root = build(Hin, 0, n-1, tau)
        denFD += rvals(root, np.ones(n, bool), nu, {})
        for k, t in enumerate(ts):
            sig = Tc > t; cPD[k] += float(sig.any())
            if sig.any(): numFD[k] += rvals(root, sig, nu, {})
    return cPD/REPS_TREE, numFD/denFD
PDs, FDs = [], []
for seed in range(SEEDS):
    rng = np.random.default_rng(seed)
    PD = np.zeros((len(taus), len(ts))); FD = np.zeros((len(taus), len(ts)))
    for i, tau in enumerate(taus): PD[i], FD[i] = psi_tree(tau)
    a, b = average(PD, FD); PDs.append(a); FDs.append(b); print("tree-dependent rates, seed", seed, "done", flush=True)
treePD, treeFD = np.mean(PDs, axis=0), np.mean(FDs, axis=0)

# ---------- plot
plt.rcParams.update({"font.size": 13, "axes.labelsize": 16, "legend.fontsize": 12, "xtick.labelsize": 13, "ytick.labelsize": 13})
fig, ax = plt.subplots(figsize=(10.5, 5.4)); blue = "#1f77b4"
for c, lab, col in [(0, "field of bullets, equal rates", blue), (1, "catalyst $c=1$", "#ff7f0e"), (5, "catalyst $c=5$", "#d62728")]:
    phiPD, phiFD = curves[c]
    ax.plot(ts, phiPD, "-o", color=col, lw=2.2, ms=5, label=r"$\varphi^f_{PD}$, "+lab)
    ax.plot(ts, phiFD, "--s", color=col, lw=2.2, ms=5, label=r"$\varphi^f_{FD}$, "+lab)
ax.plot(ts, treePD, "-^", color=blue, lw=1.6, ms=7, markerfacecolor="white", label=r"$\varphi^f_{PD}$, field of bullets, tree-dependent rates")
ax.plot(ts, treeFD, ":v", color=blue, lw=2.4, ms=7, markerfacecolor="white", label=r"$\varphi^f_{FD}$, field of bullets, tree-dependent rates")
ax.set_xlim(0, 4.1); ax.set_ylim(0, 1); ax.set_xlabel(r"time $t$ of the cascade"); ax.set_ylabel("retained fraction"); ax.grid(alpha=0.3)
ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
fig.tight_layout(); fig.savefig("fig3_phi_one.pdf"); fig.savefig("fig3_phi_one.png", dpi=150)
