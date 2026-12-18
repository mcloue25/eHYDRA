# Same-process timing

```
                                         median_ms_over_datasets  cold_first_call_ms  x_vs_paper_ehydra  x_vs_batched_ehydra
method                                                                                                                      
eHYDRA (batched projection, 1 series)                      24.16               24.46               0.11                 1.00
eHYDRA (model.explain, as in the paper)                   213.01              201.40               1.00                 8.82
feature_ablation                                           40.75               40.83               0.19                 1.69
shapley_sampling                                          861.73              872.11               4.05                35.66
tshap_centroid                                             30.48               36.96               0.14                 1.26
tshap_train                                               245.44              257.74               1.15                10.16
tshap_zero                                                 30.07               28.07               0.14                 1.24
```

Per dataset (ms)
```
method                 eHYDRA (batched projection, 1 series)  eHYDRA (model.explain, as in the paper)  feature_ablation  shapley_sampling  tshap_centroid  tshap_train  tshap_zero
dataset                                                                                                                                                                           
ACSF1                                                   45.7                                   1029.7              47.3            1115.5           525.6          NaN       512.9
Adiac                                                   22.8                                     82.8              35.8             751.7             8.2        119.6         7.6
Beef                                                    24.5                                    263.4              41.0             871.2            43.6       1843.2        43.3
Coffee                                                  23.8                                    162.6              40.5             852.3            17.3        371.3        16.8
EthanolLevel                                            32.3                                   1259.3              48.0            1118.6           657.7          NaN       652.7
GunPoint                                                18.8                                     69.6              33.4             739.1             5.8         86.7         5.4
ItalyPowerDemand                                         7.9                                      6.4              19.4             421.0             1.7         17.9         1.5
ShapesAll                                               30.0                                    290.2              41.7             897.0            50.6       2127.3        48.1
SonyAIBORobotSurface1                                   15.0                                     28.4              30.0             645.2             2.5         36.2         2.3
Worms                                                   28.4                                    568.4              46.4             993.8           148.6      11607.4       144.9
```
