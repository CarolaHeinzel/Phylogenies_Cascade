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
ns = [8, 16, 32, 64]; gaps = {n: [] for n in ns}
for n in ns:
    for _ in range(300):
        pd, fd, _p = fractions(yule(n)); gaps[n].append(pd - fd)
# (b)
rows = []
for _ in range(600):
    n = int(rng.integers(8, 40)); fac = rng.choice([1, 2, 4, 8, 16])
    pd, fd, pend = fractions(stretch(yule(n), fac)); rows.append((fac, pend, pd - fd))
rows = np.array(rows)

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ax[0].boxplot([gaps[n] for n in ns], tick_labels=[str(n) for n in ns])
ax[0].axhline(gap_theory, ls="--", color="k", label=r"$\varphi_{PD}(s)-\varphi_{FD}(s)$ (Theorem 1(i))")
ax[0].axhline(0, color="gray", lw=0.8); ax[0].set_xlabel("number of leaves $n$"); ax[0].set_ylabel(r"$\varphi_{PD}(T;s)-\varphi_{FD}(T;s)$")
ax[0].set_title("(a) Yule trees", loc="left"); ax[0].legend(frameon=False)
for fac, col in zip([1, 2, 4, 8, 16], ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]):
    m = rows[:, 0] == fac; ax[1].scatter(rows[m, 1], rows[m, 2], s=14, color=col, label=f"stretch {fac}")
ax[1].axhline(0, color="gray", lw=0.8); ax[1].set_xlabel("fraction of total edge length in pendant edges")
ax[1].set_ylabel(r"$\varphi_{PD}(T;s)-\varphi_{FD}(T;s)$"); ax[1].set_title("(b) stretched pendant edges", loc="left"); ax[1].legend(frameon=False, fontsize=9)
print("correlation (b):", np.corrcoef(rows[:, 1], rows[:, 2])[0, 1], " min gap (a):", min(min(v) for v in gaps.values()))
fig.tight_layout(); fig.savefig("fig5_fixed_trees.pdf"); fig.savefig("fig5_fixed_trees.png", dpi=150)
