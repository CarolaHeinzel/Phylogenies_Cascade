# Code for the figures of
# "Phylogenetic diversity underestimates the loss of feature diversity, even when extinctions are correlated"


Requirements: Python 3, numpy, matplotlib.
Run `python3 <script>` in any directory; the script writes `<name>.pdf` and `<name>.png` next to it.
No input files are needed; all parameters are set at the top of the "Figure" block of each script,
random seeds are fixed. Model throughout: Yule tree (lambda = 1, mu = 0), cascade
f(d) = 1 + c e^{-d/D} with equal initial rates kappa = 1.

| script | figure | runtime with the paper's settings |
|---|---|---|
| `fig2_phi_cascade.py` | Fig. 2: phi^f_PD(t), phi^f_FD(t) for c = 0, 2, 5 | hours (REPS = 1500 clades per age; set REPS = 100 for a test) |
| `fig3_initial_rates.py` | Fig. 3: tree-dependent rates, "safety in numbers" | ~1 h (3 seeds x 500 clades per age) |
| `fig5_fixed_trees.py` | Fig. 5: the inequality on individual Yule trees | minutes |
| `fig6_pdstar_numbers.py` | numbers of the Remark after Theorem 3 (tree of Fig. 6) | seconds, prints a table |
| `fig7_species_richness.py` | Fig. 7: bounds and short-time expansion for species richness | ~1 h (16 000 + 20 000 replicates per c) |

## Description of the files
* `fig2`, `fig3`, `fig7` share a common block (top of each file): the coalescent point process
  (depths H with P(H >= z) = 1/W(z)), the construction of a typical clade of age tau together with its
  environment up to a cut-off depth, the cascade as the threshold construction of Definition 1 of the
  supplement (`cascade_death_times`), the exact carrier recursion for features (`rvals`), and the
  estimation of the survival probabilities Psi_PD(tau), Psi_FD(tau) (`psi_estimates`).
  The retained fractions are then the age-weighted averages of these probabilities (Lemma
  "Representation" of the supplement), integrated numerically over a grid of ages.
* `fig3` replaces the equal rates by kappa_x = 0.05 if the clade of age 1 containing x has >= 3 leaves
  and kappa_x = 3 otherwise, with f = 1.
* `fig5` simulates Yule trees with n leaves, evaluates the exact formulas (6)–(7) of the main text for
  phi_PD(T;s) and phi_FD(T;s) (s = 0.5, nu = 1), and compares with phi_PD(s) - phi_FD(s) from (4);
  panel (b) stretches the pendant edges by a factor 1, 2, 4, 8, 16.
* `fig6` evaluates phi_PD, phi*_PD (saturating edge lengths w(l) = (1 - e^{-nu l})/nu) and phi_FD on
  the ultrametric tree of the Remark (cherry with edges 150, balanced clade of 2^k leaves with internal
  edges 1e-3), nu = 0.1, s = 0.03; the paper quotes k = 6.
* `fig7` simulates the survival of a typical species (a clade of age 0.002) under the cascade,
  samples the catalytic potential Pi_0 for the lower bound, and draws both bounds and the expansion
  with K = 2 c lambda/(2/D - (lambda - mu)).
