# Same-process timing

```
                                         median_ms_over_datasets  cold_first_call_ms  x_vs_original_loop  x_vs_batched_ehydra
method                                                                                                                       
eHYDRA (batched projection, 1 series)                      23.88               29.79                0.11                 1.00
eHYDRA (model.explain, as in the paper)                    21.68               20.65                0.10                 0.91
eHYDRA (original per-series loop)                         215.17              224.14                1.00                 9.01
feature_ablation                                           40.12               56.69                0.19                 1.68
shapley_sampling                                          850.73              848.66                3.95                35.63
tshap_centroid                                             13.87               17.53                0.06                 0.58
tshap_train                                               830.48              829.44                3.86                34.78
tshap_zero                                                 14.16               14.18                0.07                 0.59
```

Per dataset (ms)
```
method                 eHYDRA (batched projection, 1 series)  eHYDRA (model.explain, as in the paper)  eHYDRA (original per-series loop)  feature_ablation  shapley_sampling  tshap_centroid  tshap_train  tshap_zero
dataset                                                                                                                                                                                                              
ACSF1                                                   30.3                                     28.5                             1041.0              48.9            1112.6           213.3      47854.5       220.6
Adiac                                                   23.7                                     19.0                               83.1              35.2             748.0             4.7         77.8         4.6
Beef                                                    23.8                                     21.8                              264.5              40.4             857.7            18.9       1434.8        19.0
Coffee                                                  24.0                                     22.0                              165.9              39.9             843.8             8.9        226.2         9.4
EthanolLevel                                            29.4                                     27.6                             1259.0              48.2            1104.1           333.4      81645.1       341.5
GunPoint                                                19.8                                     17.7                               72.4              31.8             735.1             3.4         55.6         3.2
ItalyPowerDemand                                         8.4                                      7.7                                7.8              19.4             419.7             1.6         15.6         1.6
ShapesAll                                               25.7                                     21.6                              281.5              42.1             887.9            24.5       1722.5        25.3
SonyAIBORobotSurface1                                   16.8                                     15.4                               32.0              28.7             633.3             2.5         28.4         2.3
Worms                                                   33.7                                     24.6                              573.5              46.1             981.8            68.0      10154.4        70.5
```
