# Projection fidelity report

* Linearised score tracks the real score with r = 0.74 (mean over datasets); total saliency with r = 0.74.
* eHYDRA's map vs the exact-contribution map: mean Spearman 0.14, top-10% window IoU 0.15.
* Holm-adjusted p-values for 'variant minus paper' (6 tests): 1.000, 1.000, 1.000, n/a, 1.000, 1.000.

Reading: high correlations and similar faithfulness mean the sqrt/zero-mask approximation is benign for the paper's claims and you can say so, citing these numbers. If a sqrt-aware projection is clearly more faithful, the method has an easy improvement (and eHYDRA should be described as an approximation).
