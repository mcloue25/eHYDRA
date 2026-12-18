# Projection fidelity report

* Linearised score tracks the real score with r = 0.53 (mean over datasets); total saliency with r = 0.52.
* eHYDRA's map vs the exact-contribution map: mean Spearman 0.15, top-10% window IoU 0.19.
* Holm-adjusted p-values for 'variant minus paper' (6 tests): 1.000, 1.000, 0.493, 1.000, 1.000, 1.000.

Reading: high correlations and similar faithfulness mean the sqrt/zero-mask approximation is benign for the paper's claims and you can say so, citing these numbers. If a sqrt-aware projection is clearly more faithful, the method has an easy improvement (and eHYDRA should be described as an approximation).
