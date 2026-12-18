# eHYDRA vs MrSQM, paired over datasets

source: `/home/mcloue/masters/semester-3/thesis/eHYDRA/outputs/saliency/captum_comparison_tshap_full128/captum_deletion_samples.csv`

## Per metric (difference = eHYDRA - MrSQM)
```
     metric  n_datasets  ehydra_mean  mrsqm_mean  mean_diff   ci_lo  ci_hi      p  n_ehydra_better  n_mrsqm_better  cohens_dz  rank_biserial  prob_superiority  hodges_lehmann  p_holm
   aucs_top         128       0.3571      0.2464     0.1107  0.0757 0.1461 0.0000               93              35     0.5386         0.5550            0.7266          0.1075     0.0
aucs_bottom         128       0.2844      0.2648     0.0196 -0.0184 0.0604 0.9167               61              67     0.0848         0.0107            0.4766          0.0018     1.0
        f1s         128      -0.2473     -0.2589     0.0116 -0.1266 0.1596 0.7053               63              65     0.0141        -0.0385            0.4922         -0.0198     1.0
```

## Per cluster
```
     metric     cluster  n  mean_diff   ci_lo   ci_hi      p
   aucs_top   High-freq  8     0.1386  0.0071  0.2728 0.1094
   aucs_top      Smooth 37     0.0158 -0.0489  0.0834 0.8115
   aucs_top Short/rough 42     0.1408  0.0861  0.1985 0.0000
   aucs_top       Spiky 41     0.1600  0.1008  0.2211 0.0000
aucs_bottom   High-freq  8    -0.0309 -0.1375  0.0577 0.8438
aucs_bottom      Smooth 37     0.0009 -0.0586  0.0628 0.8231
aucs_bottom Short/rough 42     0.0826  0.0179  0.1572 0.0715
aucs_bottom       Spiky 41    -0.0183 -0.0945  0.0653 0.2571
        f1s   High-freq  8     0.1742 -0.5049  0.9325 0.1953
        f1s      Smooth 37    -0.3051 -0.5124 -0.1009 0.0035
        f1s Short/rough 42     0.0483 -0.1671  0.2601 0.5194
        f1s       Spiky 41     0.2281 -0.0275  0.5362 0.2018
```

## Verdict on 'clearly more faithful than MrSQM' (AUCS~top): SUPPORTED

## Paste-ready sentence
```latex
On AUCS\~{}$_\text{top}$, eHYDRA exceeds MrSQM on 93 of 128 datasets (mean difference $0.111$, 95\% bootstrap CI $[0.076, 0.146]$; Wilcoxon $p<10^{-4}$, Holm-adjusted $p<10^{-4}$;  Cohen's $d_z=0.54$).
```