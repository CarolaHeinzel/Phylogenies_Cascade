"""Figure 'fig_fixed': the FD-PD inequality on individual Yule trees (field of bullets).
(a) distribution of the gap phi_PD(T;s)-phi_FD(T;s) over Yule trees with n leaves,
(b) the gap on Yule trees whose pendant edges are stretched, against the pendant fraction of PD.
Exact formulas (eq. fixed-pd, fixed-fd of the main text). usage: python3 fixed_trees_yule.py
"""
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
rng = np.random.default_rng(2)
lam, nu, s = 1.0, 1.0, 0.5           # nu/lam = 1, survival probability s
eps = 1 - s

def yule(n):
    global _root
    t = 0.0; _root = {'birth': 0.0, 'ch': None}; lineages = [_root]
    while len(lineages) < n:
        t += rng.exponential(1/(lam*len(lineages)))
        k = rng.integers(len(lineages)); par = lineages.pop(k)
        par['death'] = t; a = {'birth': t, 'ch': None}; b = {'birth': t, 'ch': None}
        par['ch'] = (a, b); lineages += [a, b]
    t += rng.exponential(1/(lam*n))
    def build(node):
        end = node['death'] if node['ch'] else t
        return {'len': end - node['birth'], 'ch': [build(c) for c in node['ch']] if node['ch'] else []}
    return build(_root)

def stretch(tree, factor):
    """multiply the lengths of pendant edges by factor"""
    if not tree['ch']: return {'len': tree['len']*factor, 'ch': []}
    return {'len': tree['len'], 'ch': [stretch(c, factor) for c in tree['ch']]}

def g(node, sv):
    """probability that a feature present at the lower end of the edge into node reaches a surviving leaf (sv) / any leaf (1)"""
    if not node['ch']: return sv
    p = 1.0
    for c in node['ch']: p *= 1 - np.exp(-nu*c['len'])*g(c, sv)
    return 1 - p

def nleaves(node): return 1 if not node['ch'] else sum(nleaves(c) for c in node['ch'])

def edges(node, out):
    out.append(node)
    for c in node['ch']: edges(c, out)

def fractions(tree):
    es = []; edges(tree, es)
    es = [e for e in es if e['len'] > 0]
    L = np.array([e['len'] for e in es]); n_e = np.array([nleaves(e) for e in es])
    w = (1 - np.exp(-nu*L))/nu
    gs = np.array([g(e, s) for e in es]); g1 = np.array([g(e, 1.0) for e in es])
    phiPD = np.sum(L*(1 - eps**n_e))/L.sum()
    phiFD = np.sum(w*gs)/np.sum(w*g1)
    pend = sum(e['len'] for e in es if not e['ch'])/L.sum()
    return phiPD, phiFD, pend

# theoretical value phi_PD(s)-phi_FD(s) on Yule trees (eq. phitheta, mu=0)
def R1(tau, th): return 1.0 if th == 0 else (1/(1+lam*tau) if abs(lam-th) < 1e-12 else (lam-th)/(lam-th*np.exp(-(lam-th)*tau)))
def Wt(z, th): return 1+lam*z if abs(lam-th) < 1e-12 else 1+lam/(lam-th)*(np.exp((lam-th)*z)-1)
def phi_theta(th):
    taus = np.linspace(1e-4, 40, 200001)
    wgt = np.exp(-lam*taus)*np.array([R1(t, th) for t in taus])
    rho = np.array([s*Wt(t, th)/(1-s+s*Wt(t, th)) for t in taus])
    return np.trapezoid(wgt*rho, taus)/np.trapezoid(wgt, taus)
gap_theory = phi_theta(0.0) - phi_theta(nu)

# (a)
ns = [10, 20, 50, 100, 200]; gaps = {n: [] for n in ns}
for n in ns:
    for _ in range(300):
        pd, fd, _p = fractions(yule(n)); gaps[n].append(pd - fd)
# (b)
rows = []
for _ in range(600):
    n = int(rng.integers(8, 40)); fac = rng.choice([1, 2, 4, 8, 16])
    pd, fd, pend = fractions(stretch(yule(n), fac)); rows.append((np.log2(fac), pend, pd - fd))
rows = np.array(rows)
#%%
plt.rcParams.update({"font.size": 13, "axes.labelsize": 16, "legend.fontsize": 12})
fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw=dict(width_ratios=[1.1, 1]))
bins = np.linspace(0, 0.21, 71)
for n in ns:
    ax[0].hist(gaps[n], bins=bins, density=True, histtype="step", lw=1.8, label=f"$n={n}$")
ax[0].axvline(gap_theory, ls="--", color="k", lw=2, label=f"annealed value {gap_theory:.3f}")
ax[0].axvline(0, color="gray", lw=0.8)
ax[0].set_xlabel(r"$\varphi_{PD}(T;s)-\varphi_{FD}(T;s)$ on a Yule tree $T$"); ax[0].set_ylabel("density")
ax[0].grid(alpha=0.3); ax[0].legend(loc="upper right")
ax[0].set_title("(a)", loc="left", fontweight="bold", fontsize=16)
sc = ax[1].scatter(rows[:, 1], rows[:, 2], c=rows[:, 0], cmap="viridis", s=16)
ax[1].axhline(0, color="gray", lw=0.8); ax[1].set_xlabel("fraction of total edge length in pendant edges")
ax[1].set_ylabel(r"$\varphi_{PD}(T;s)-\varphi_{FD}(T;s)$"); ax[1].grid(alpha=0.3)
ax[1].set_title("(b)", loc="left", fontweight="bold", fontsize=16)
cb = fig.colorbar(sc, ax=ax[1]); cb.set_label(r"$\log_2$ of the tip stretching factor")
print("annealed value:", round(gap_theory, 3), " correlation (b):", round(np.corrcoef(rows[:, 1], rows[:, 2])[0, 1], 3),
      " min gap (a):", round(min(min(v) for v in gaps.values()), 4), " negative gaps (b):", int((rows[:, 2] < 0).sum()))
fig.tight_layout(); fig.savefig("fig_fixed_trees_2.pdf"); fig.savefig("fig_fixed_trees_2.png", dpi=150)
