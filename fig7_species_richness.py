"""Figure 7: species richness under the cascade, c = 2 and c = 5, D = 0.5, lambda=1, mu=0, kappa=1:
simulation of the survival probability of a typical species (REPS replicates; paper 16000),
the bounds E exp(-kappa t Pi_0) <= phi^f_SR(t) <= exp(-kappa t) (lower bound from NPI samples of Pi_0),
and the short-time expansion exp(-kappa t)(1 - kappa^2 K t^2/2), K = 2 c lambda/(2/D - (lambda-mu)).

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

# ================= Figure 7 =================
lam, mu, kappa, D = 1.0, 0.0, 1.0, 0.5
REPS, NPI = 16000, 20000
ts = np.linspace(0.05, 3.0, 30)
res = {}
for c in [2.0, 5.0]:
    f = lambda d, c=c: 1 + c*np.exp(-d/D); Hcut = (D/2)*np.log(c/1e-3); K = 2*c*lam/(2/D-(lam-mu))
    surv = np.zeros(len(ts))
    for _ in range(REPS):
        Hin, n, nL, dep = one_clade(lam, mu, 0.5, 0.002, Hcut); x = nL      # a clade of age 0.002 is (almost surely) one species
        T = cascade_death_times(dep, f, kappa, ts[-1]); surv += (T[x] > ts)
    P = []
    for _ in range(NPI):
        Hin, n, nL, dep = one_clade(lam, mu, 0.5, 0.002, Hcut); x = nL
        d = np.array([2*np.max(dep[min(x, y)+1:max(x, y)+1]) for y in range(len(dep)) if y != x])
        P.append(np.prod(1 + c*np.exp(-d/D)))
    P = np.array(P); SR = surv/REPS
    res[c] = dict(K=K, SR=SR, se=np.sqrt(SR*(1-SR)/REPS), lower=np.array([np.mean(np.exp(-kappa*t*P)) for t in ts]))
    print("c =", c, "done")

plt.rcParams.update({"font.size": 13, "axes.labelsize": 16, "legend.fontsize": 11})
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
for ax, (c, r), lab in zip(axes, res.items(), ["(a) $c=2$", "(b) $c=5$"]):
    ax.errorbar(ts, r["SR"], yerr=2*r["se"], fmt="o", color="k", ms=4, label="simulation")
    ax.plot(ts, np.exp(-kappa*ts), "-", color="#1f77b4", lw=2, label=r"upper bound $e^{-\kappa t}$")
    ax.plot(ts, r["lower"], "-", color="#2ca02c", lw=2, label=r"lower bound $\mathbb{E}\,e^{-\kappa t\Pi_0}$")
    ax.plot(ts, np.exp(-kappa*ts)*(1-0.5*kappa**2*r["K"]*ts**2), "--", color="#d62728", lw=2, label="short-time expansion")
    ax.set_ylim(0, 1); ax.set_xlabel(r"time $t$ (units of $1/\kappa$)"); ax.set_ylabel(r"$\varphi^f_{SR}(t)$"); ax.set_title(lab, loc="left"); ax.grid(alpha=0.3)
    top = ax.secondary_xaxis("top", functions=(lambda t: 1-np.exp(-kappa*t), lambda p: -np.log(1-np.minimum(p, 0.999))/kappa))
    top.set_xlabel("fraction of species lost under the field of bullets")
axes[0].legend(frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig("fig7_species_richness.pdf"); fig.savefig("fig7_species_richness.png", dpi=160)
