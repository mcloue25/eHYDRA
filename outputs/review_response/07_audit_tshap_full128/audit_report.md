# Audit of reported numbers

## Coverage
```
     method_name  n_datasets  n_samples  min_samples_per_dataset  median_samples_per_dataset  max_samples_per_dataset
Feature Ablation         128       2556                       18                        20.0                       20
           MrSQM         128       2556                       18                        20.0                       20
         Shapley         128       2556                       18                        20.0                       20
TSHAP (centroid)         128       2556                       18                        20.0                       20
   TSHAP (train)         128       2556                       18                        20.0                       20
    TSHAP (zero)         128       2556                       18                        20.0                       20
          eHYDRA         128       2556                       18                        20.0                       20
```


* Methods whose datasets do NOT all have the same number of samples: Feature Ablation, MrSQM, Shapley, TSHAP (centroid), TSHAP (train), TSHAP (zero), eHYDRA (the overall and cluster aggregations in the repo only agree when this is empty).

## Which aggregation reproduces the paper's overall numbers?

| method | paper | mean of dataset means | sample-weighted | verdict |
|---|---|---|---|---|
| MrSQM | 0.246 | 0.2464 | 0.2468 | dataset-mean reproduces |
| Shapley | 0.370/0.369 | 0.3693 | 0.3700 | dataset-mean reproduces |
| TSHAP (centroid) | 0.407 | 0.4068 | 0.4075 | dataset-mean reproduces |
| TSHAP (train) | 0.423 | 0.4234 | 0.4241 | dataset-mean reproduces |
| TSHAP (zero) | 0.366 | 0.3658 | 0.3664 | dataset-mean reproduces |
| eHYDRA | 0.358/0.357 | 0.3571 | 0.3578 | dataset-mean reproduces |

## Cluster rows: which aggregation reproduces the paper's table?

| method | cluster | paper | over samples | mean of dataset means | verdict |
|---|---|---|---|---|---|
| eHYDRA | High-freq | 0.285 | 0.2846 | 0.2846 | samples |
| eHYDRA | Smooth | 0.258 | 0.2584 | 0.2565 | samples |
| eHYDRA | Short/rough | 0.390 | 0.3899 | 0.3899 | samples |
| eHYDRA | Spiky | 0.428 | 0.4285 | 0.4285 | samples |
| Shapley | High-freq | 0.197 | 0.1972 | 0.1972 | samples |
| Shapley | Smooth | 0.335 | 0.3347 | 0.3327 | samples |
| Shapley | Short/rough | 0.421 | 0.4206 | 0.4206 | samples |
| Shapley | Spiky | 0.384 | 0.3835 | 0.3835 | samples |
| MrSQM | High-freq | 0.146 | 0.1461 | 0.1461 | samples |
| MrSQM | Smooth | 0.242 | 0.2421 | 0.2407 | samples |
| MrSQM | Short/rough | 0.249 | 0.2491 | 0.2491 | samples |
| MrSQM | Spiky | 0.268 | 0.2684 | 0.2684 | samples |
| TSHAP (zero) | High-freq | 0.260 | 0.2091 | 0.2091 | NEITHER |
| TSHAP (zero) | Smooth | 0.388 | 0.3408 | 0.3387 | NEITHER |
| TSHAP (zero) | Short/rough | 0.412 | 0.3797 | 0.3797 | NEITHER |
| TSHAP (zero) | Spiky | 0.370 | 0.4065 | 0.4065 | NEITHER |
| TSHAP (centroid) | High-freq | 0.280 | 0.2418 | 0.2418 | NEITHER |
| TSHAP (centroid) | Smooth | 0.449 | 0.3904 | 0.3882 | NEITHER |
| TSHAP (centroid) | Short/rough | 0.474 | 0.4204 | 0.4204 | NEITHER |
| TSHAP (centroid) | Spiky | 0.415 | 0.4419 | 0.4419 | NEITHER |
| TSHAP (train) | High-freq | 0.298 | 0.2172 | 0.2172 | NEITHER |
| TSHAP (train) | Smooth | 0.474 | 0.3964 | 0.3943 | NEITHER |
| TSHAP (train) | Short/rough | 0.497 | 0.4567 | 0.4567 | NEITHER |
| TSHAP (train) | Spiky | 0.450 | 0.4558 | 0.4558 | NEITHER |

## The TSHAP overall-vs-cluster mismatch

* TSHAP (zero): overall (dataset means) 0.3658 vs size-weighted cluster means 0.3664 (gap -0.0006); datasets 128
* TSHAP (centroid): overall (dataset means) 0.4068 vs size-weighted cluster means 0.4075 (gap -0.0006); datasets 128
* TSHAP (train): overall (dataset means) 0.4234 vs size-weighted cluster means 0.4240 (gap -0.0006); datasets 128
* eHYDRA: overall (dataset means) 0.3571 vs size-weighted cluster means 0.3576 (gap -0.0005); datasets 128
* Shapley: overall (dataset means) 0.3693 vs size-weighted cluster means 0.3699 (gap -0.0006); datasets 128

If the gap is ~0 for every method here, the two numbers in the paper came from DIFFERENT runs: re-generate both tables from one run. If the gap appears only for methods with uneven sample counts, the repo's two aggregations disagree: use ONE aggregation for both tables (the dataset-mean one, the paper's unit of analysis).

## Lowest eHYDRA AUCS~top datasets
dataset
HandOutlines          -0.583
Herring               -0.418
OliveOil              -0.354
EthanolLevel          -0.301
FordA                 -0.294
Wine                  -0.127
InsectEPGSmallTrain   -0.121
Car                   -0.117

## Feature Ablation reference (126 vs 128 datasets)
* mean of hydra_aucs_top over the 126 Feature Ablation datasets: 0.3762
* eHYDRA over all 128 datasets in the deletion file: 0.3571; datasets without Feature Ablation results: CBF, ECG200
* their eHYDRA AUCS~top: CBF -0.009, ECG200 +0.446
