"""Numbers of the Remark after Theorem 3 (fig 'ce_tree'): on an ultrametric tree of height 300
(a cherry with three edges of length 150, and a balanced clade of 64 leaves with internal edges 1e-3
on a stem of length 300-6e-3), phi_FD(T;s) exceeds phi*_PD(T;s) for nu=0.1, s=0.03.
Exact formulas of Section 3.4; usage: python3 pdstar_counterexample.py
"""
import numpy as np
nu, s = 0.1, 0.03; eps = 1 - s
def leaf(): return {'len': None, 'ch': []}
def join(a, la, b, lb): a['len'] = la; b['len'] = lb; return {'len': None, 'ch': [a, b]}
def balanced(depth, tiny):
    if depth == 0: return leaf()
    return join(balanced(depth-1, tiny), tiny, balanced(depth-1, tiny), tiny)
def g(node, sv):
    if not node['ch']: return sv
    p = 1.0
    for c in node['ch']: p *= 1 - np.exp(-nu*c['len'])*g(c, sv)
    return 1 - p
def nleaves(node): return 1 if not node['ch'] else sum(nleaves(c) for c in node['ch'])
def edges(node, out):
    if node['len'] is not None: out.append(node)
    for c in node['ch']: edges(c, out)
def fractions(root):
    es = []; edges(root, es)
    L = np.array([e['len'] for e in es]); n_e = np.array([nleaves(e) for e in es]); w = (1-np.exp(-nu*L))/nu
    gs = np.array([g(e, s) for e in es]); g1 = np.array([g(e, 1.0) for e in es])
    return dict(phiPD=np.sum(L*(1-eps**n_e))/L.sum(), phiPDstar=np.sum(w*(1-eps**n_e))/w.sum(), phiFD=np.sum(w*gs)/np.sum(w*g1))
for k in [4, 5, 6, 7]:
    tiny = 1e-3; cherry = join(leaf(), 150.0, leaf(), 150.0)
    root = join(cherry, 150.0, balanced(k, tiny), 300.0 - k*tiny)
    r = fractions(root)
    print(f"clade of {2**k:3d} leaves: phi_PD={r['phiPD']:.4f}  phi*_PD={r['phiPDstar']:.4f}  phi_FD={r['phiFD']:.4f}  phi*_PD-phi_FD={r['phiPDstar']-r['phiFD']:+.4f}")
