# Explanation-time report

```
                            run           method    n  median_ms  q25_ms  q75_ms  n_datasets
captum_comparison_tshap_full128 Feature Ablation 2556       41.7    32.7    44.9         128
captum_comparison_tshap_full128           eHYDRA 2556      220.5    77.4   528.1         128
captum_comparison_tshap_full128            MrSQM 2556        0.0     0.0     0.0         128
captum_comparison_tshap_full128          Shapley 2556      983.1   749.4  1033.7         128
captum_comparison_tshap_full128 TSHAP (centroid) 2556       25.1     5.4    95.1         128
captum_comparison_tshap_full128    TSHAP (train) 2556      248.3    40.6  1605.1         128
captum_comparison_tshap_full128     TSHAP (zero) 2556       26.8     5.3   102.6         128
      captum_comparison_full128 Feature Ablation 2556       42.1    34.2    45.6         128
      captum_comparison_full128           eHYDRA 2556      221.3    77.0   528.4         128
      captum_comparison_full128            MrSQM 2556        0.0     0.0     0.0         128
      captum_comparison_full128          Shapley 2556      988.4   763.2  1052.2         128
      captum_comparison_full128 TSHAP (centroid) 2556       25.2     5.5    95.1         128
      captum_comparison_full128     TSHAP (zero) 2556       27.3     5.4   102.5         128
```

Logged eHYDRA median: 221 ms
```
                            run           method  median_ms  x_slower_than_logged_ehydra
captum_comparison_tshap_full128 Feature Ablation      41.73                         0.19
captum_comparison_tshap_full128          Shapley     983.09                         4.45
captum_comparison_tshap_full128 TSHAP (centroid)      25.12                         0.11
captum_comparison_tshap_full128    TSHAP (train)     248.27                         1.12
captum_comparison_tshap_full128     TSHAP (zero)      26.77                         0.12
      captum_comparison_full128 Feature Ablation      42.13                         0.19
      captum_comparison_full128          Shapley     988.40                         4.47
      captum_comparison_full128 TSHAP (centroid)      25.17                         0.11
      captum_comparison_full128     TSHAP (zero)      27.26                         0.12
```

Against optimised eHYDRA (21.0 ms/series):
```
                            run           method  median_ms  x_slower_than_optimised_ehydra
captum_comparison_tshap_full128 Feature Ablation       41.7                             2.0
captum_comparison_tshap_full128          Shapley      983.1                            46.8
captum_comparison_tshap_full128 TSHAP (centroid)       25.1                             1.2
captum_comparison_tshap_full128    TSHAP (train)      248.3                            11.8
captum_comparison_tshap_full128     TSHAP (zero)       26.8                             1.3
      captum_comparison_full128 Feature Ablation       42.1                             2.0
      captum_comparison_full128          Shapley      988.4                            47.1
      captum_comparison_full128 TSHAP (centroid)       25.2                             1.2
      captum_comparison_full128     TSHAP (zero)       27.3                             1.3
```

Interpretation: the 3-5x claim holds only if these runs were timed on one machine. Optimised speed-ups are an upper bound for batched use; single-series latency is the fair comparison for TSHAP/Shapley, which explain one series at a time.