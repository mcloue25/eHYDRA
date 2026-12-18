# F1S~ diagnosis

* Paper ranking |S|: AUCS~top 0.342, AUCS~bottom 0.251, F1S~ -0.255; 22 datasets have negative AUCS~top.
* H1 (sign mix): signed ranking gives F1S~ 0.053 (gain +0.308, 95% CI [+0.193, +0.450], Holm p <1e-4); negative-AUCS~top datasets: 14.
* H2 (cancellation): gross ranking gives F1S~ -0.232 (gain +0.023); on average the net map is 11% of the gross map, and 39% of the 'bottom 10%' steps by |S| have above-median gross importance (near 0% if |S| and gross importance agreed; near 50% means the net map says nothing about gross importance, i.e. heavy cancellation).
* H3 (edges): edge/interior ratio of |S| is 0.88 (gross: 0.74); 1.0 would mean no edge effect.
* H4 (degenerate normaliser): 1.3% of series have |score(x) - score(fully masked)| below 5% of |score(x)|.

How to read it: a clear F1S~ gain for the signed or gross ranking means the weakness is partly a ranking artefact, not a failure of the projection. Before changing the paper, re-rank TSHAP / Shapley / Feature Ablation with the SAME rule (edit np.abs in classes/captum_comparison.py) and re-run the comparison.
