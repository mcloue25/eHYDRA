# Same-process timing

```
                                         median_ms_over_datasets  cold_first_call_ms  x_vs_paper_ehydra  x_vs_batched_ehydra
method                                                                                                                      
eHYDRA (batched projection, 1 series)                      24.31               26.38               0.15                 1.00
eHYDRA (model.explain, as in the paper)                   163.78              153.19               1.00                 6.74
feature_ablation                                           38.74               40.68               0.24                 1.59
shapley_sampling                                          846.13              870.57               5.17                34.80
tshap_centroid                                             17.68               21.67               0.11                 0.73
tshap_train                                               391.33              401.10               2.39                16.10
tshap_zero                                                 17.58               19.01               0.11                 0.72
```

Per dataset (ms)
```
method            eHYDRA (batched projection, 1 series)  eHYDRA (model.explain, as in the paper)  feature_ablation  shapley_sampling  tshap_centroid  tshap_train  tshap_zero
dataset                                                                                                                                                                      
ACSF1                                              31.1                                   1040.8              46.8            1107.7           508.1      53747.8       506.5
Beef                                               24.4                                    266.7              39.9             869.6            44.0       1840.2        40.2
Coffee                                             24.3                                    163.8              38.7             846.1            17.7        391.3        17.6
GunPoint                                           19.5                                     70.1              35.0             759.5             6.1         89.3         5.6
ItalyPowerDemand                                    8.0                                      6.6              19.7             420.8             1.8         17.6         1.6
```
