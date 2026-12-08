# Code for the simulated figures of
# "Phylogenetic diversity underestimates the loss of feature diversity, even when extinctions are correlated"

Three self-contained Python scripts, one per figure. Requirements: Python 3, numpy, matplotlib.
Run `python3 <script>` in any directory; each script writes `<name>.pdf` and `<name>.png` next to
itself. No input files are needed, all parameters are set at the top of the "parameters" or figure
block of each script, and the random seeds are fixed. Model throughout: Yule tree (lambda = 1, mu = 0).

| script | figure in the paper | what it computes | runtime (paper settings) |
|---|---|---|---|
| `Fig_counterexample_PD_FD.py` | Fig. 3 (retained fractions under the cascade) | phi^f_PD(t), phi^f_FD(t) for the field of bullets with equal rates, the catalysts c = 1 and c = 5, and the field of bullets with tree-dependent rates | ~5 min |
| `Fig_fixed.py` | Fig. 5 (the inequality on individual trees) | exact phi_PD(T;s) - phi_FD(T;s) on simulated Yule trees | ~10 min |
| `Fig_SR.py` | Fig. 7 (species richness under the cascade) | simulated phi^f_SR(t), the bounds of Proposition 3 and the short-time expansion | ~1 h |

## Fig_counterexample_PD_FD.py
Parameters: lambda = 1, mu = 0, feature loss rate nu = 3, equal initial rates kappa = 1, response
f(d) = 1 + c e^{-d/D} with D = 0.5 and c in {0, 1, 5}, times t in [0.25, 4]. The retained fractions are
computed by the age representation of the Supplementary Material: for each age tau on a grid, the
survival probability of a typical clade of age tau (together with its environment up to a cut-off
depth) is estimated from REPS simulated clades, using the threshold construction of the cascade
and the exact carrier recursion for features, and then integrated against the age weight pi_theta.
The curves with tree-dependent rates use f = 1 and kappa_x = 0.05 if the clade of age TAU0 = 1
containing x has at least KMIN = 3 leaves, kappa_x = 3 otherwise, averaged over SEEDS = 3 runs of
REPS_TREE = 500 clades per age. Reduce REPS / REPS_TREE for a quick test.

## Fig_fixed.py
Parameters: s = 0.5, nu = 1 (nu/lambda = 1). Simulates Yule trees with n leaves (grow to n lineages,
cut at a random time before the next split) and evaluates the exact formulas (6)-(7) of the main
text for phi_PD(T;s) and phi_FD(T;s).
(a) histograms of the gap phi_PD - phi_FD over 300 trees for each n in {10, 20, 50, 100, 200}; the
dashed line is phi_PD(s) - phi_FD(s) of Theorem 1(i), computed from (4) ("annealed value").
(b) the gap on 600 trees with 8 <= n < 40 whose pendant edges are multiplied by 1, 2, 4, 8 or 16
(colour: log2 of the factor), against the fraction of total edge length in pendant edges.
The script prints the annealed value, the correlation in (b), the smallest gap in (a) and the number
of negative gaps in (b); the correlation quoted in the caption should be taken from this output.

## Fig_SR.py
Parameters: kappa = 1, D = 0.5, c in {2, 5}, times t in [0.05, 3]. For each c the script simulates
the survival of a typical species under the cascade (a clade of age 0.002 with its environment;
REPS = 16000 replicates, error bars +-2 standard errors), draws NPI = 20000 samples of the catalytic
potential Pi_0 for the lower bound E exp(-kappa t Pi_0), and plots both bounds of Proposition 3 and
the short-time expansion exp(-kappa t)(1 - kappa^2 K t^2 / 2) with K = 2 c lambda/(2/D - (lambda - mu)).
The upper axis of each panel shows the fraction of species lost under the field of bullets,
1 - exp(-kappa t). Reduce REPS and NPI for a quick test.

##  Funding Acknowledgement

Funded by the Deutsche Forschungsgemeinschaft (DFG, German Research Foundation) – Project-ID 499552394 – SFB 1597.

