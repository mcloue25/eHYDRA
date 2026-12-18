# Design-space study of eHYDRA's saliency projection

Objective for selection: `composite_signed` (mean of signed cosine, confusion-matrix F1, top-10% IoU; or magnitude version), equal cluster weights, unit = (cluster, data seed). DEV seeds [101, 102, 103]; HELD-OUT seeds [201, 202, 203, 204, 205]. Variants chosen on DEV only.

## 1. Single-axis effects on DEV (paper = 0)

| change | score | diff vs paper | 95% CI | units better |
|---|---|---|---|---|
| `feats=max_only` | 0.320 | +0.083 | [+0.009, +0.155] | 0.67 |
| `min_mode=abs_act` | 0.319 | +0.069 | [+0.035, +0.104] | 0.89 |
| `max_act=sqrt` | 0.293 | +0.045 | [+0.012, +0.079] | 0.78 |
| `weight=contrib_nomu` | 0.290 | +0.040 | [+0.009, +0.072] | 0.78 |
| `weight=gradient` | 0.290 | +0.040 | [+0.009, +0.072] | 0.78 |
| `weight=contrib` | 0.289 | +0.031 | [-0.010, +0.072] | 0.67 |
| `max_act=unit` | 0.285 | +0.048 | [-0.021, +0.121] | 0.56 |
| `branch=diff` | 0.269 | +0.020 | [-0.011, +0.051] | 0.67 |
| `dil=inv_sqrt_d` | 0.265 | +0.013 | [+0.003, +0.026] | 0.89 |
| `post=box5` | 0.263 | +0.010 | [+0.003, +0.018] | 0.67 |
| `dil=inv_d` | 0.257 | +0.008 | [-0.008, +0.027] | 0.56 |
| `zero_mask=False` | 0.252 | +0.000 | [-0.000, +0.000] | 0.56 |
| `paper` | 0.252 | +0.000 | [+0.000, +0.000] | 0.00 |
| `spread=absw` | 0.249 | -0.002 | [-0.006, +0.002] | 0.44 |
| `weight=raw` | 0.249 | +0.011 | [-0.048, +0.070] | 0.56 |
| `min_mode=neg_act` | 0.249 | +0.012 | [-0.057, +0.081] | 0.44 |
| `cls=margin` | 0.248 | -0.005 | [-0.013, +0.000] | 0.11 |
| `cls=absmean` | 0.245 | -0.008 | [-0.025, +0.007] | 0.11 |
| `edge=renorm` | 0.244 | -0.007 | [-0.011, -0.004] | 0.11 |
| `weight=permuted` | 0.206 | -0.028 | [-0.109, +0.049] | 0.44 |
| `spread=centre` | 0.202 | -0.045 | [-0.079, -0.013] | 0.11 |
| `branch=raw` | 0.198 | -0.050 | [-0.083, -0.021] | 0.11 |
| `weight=random` | 0.155 | -0.088 | [-0.148, -0.030] | 0.22 |
| `feats=min_only` | 0.154 | -0.096 | [-0.148, -0.050] | 0.00 |
| `weight=unit` | 0.149 | -0.093 | [-0.152, -0.036] | 0.11 |
| `gross=True` | 0.144 | -0.099 | [-0.156, -0.044] | 0.11 |
| `weight=abs` | 0.144 | -0.099 | [-0.156, -0.044] | 0.11 |
| `spread=tapprod` | 0.123 | -0.118 | [-0.183, -0.057] | 0.00 |

## 2. Shortlist on HELD-OUT seeds (paired vs paper, Holm over shortlist)

| variant | score | diff vs paper | 95% CI | p (Holm) | units better |
|---|---|---|---|---|---|
| `weight=contrib+edge=renorm` | 0.291 | +0.030 | [+0.000, +0.062] | 1 | 0.50 |
| `weight=contrib_nomu+min_mode=abs_act+branch=diff+post=box5` | 0.264 | +0.012 | [-0.035, +0.059] | 1 | 0.61 |
| `feats=max_only+branch=diff+post=box5` | 0.262 | +0.010 | [-0.049, +0.070] | 1 | 0.50 |
| `min_mode=abs_act+branch=diff+post=box5` | 0.260 | +0.008 | [-0.049, +0.064] | 1 | 0.44 |
| `weight=contrib_nomu+branch=diff+post=box5` | 0.258 | +0.004 | [-0.045, +0.055] | 1 | 0.56 |
| `min_mode=abs_act+branch=diff+dil=inv_sqrt_d+post=box5` | 0.257 | +0.005 | [-0.043, +0.055] | 1 | 0.39 |
| `paper` | 0.253 | +0.000 | [+0.000, +0.000] |  | 0.00 |
| `min_mode=abs_act+branch=diff` | 0.241 | -0.007 | [-0.058, +0.046] | 1 | 0.44 |
| `weight=unit` | 0.169 | -0.091 | [-0.129, -0.053] | 0.000763 | 0.11 |
| `weight=contrib+spread=tapprod` | 0.163 | -0.092 | [-0.124, -0.059] | 0.00042 | 0.06 |
| `weight=permuted` | 0.152 | -0.109 | [-0.167, -0.049] | 0.038 | 0.17 |
| `weight=random` | 0.150 | -0.110 | [-0.165, -0.059] | 0.00481 | 0.11 |

Per cluster (held-out, objective):

| spec                                                       |   obj_high_frequency |   obj_short_rough |   obj_smooth |   obj_spiky |
|:-----------------------------------------------------------|---------------------:|------------------:|-------------:|------------:|
| weight=contrib+edge=renorm                                 |                0.366 |             0.39  |        0.282 |       0.127 |
| weight=contrib_nomu+min_mode=abs_act+branch=diff+post=box5 |                0.378 |             0.265 |        0.173 |       0.24  |
| feats=max_only+branch=diff+post=box5                       |                0.387 |             0.23  |        0.172 |       0.261 |
| min_mode=abs_act+branch=diff+post=box5                     |                0.378 |             0.239 |        0.167 |       0.256 |
| weight=contrib_nomu+branch=diff+post=box5                  |                0.362 |             0.249 |        0.176 |       0.244 |
| min_mode=abs_act+branch=diff+dil=inv_sqrt_d+post=box5      |                0.398 |             0.253 |        0.159 |       0.217 |
| paper                                                      |                0.334 |             0.349 |        0.172 |       0.158 |
| min_mode=abs_act+branch=diff                               |                0.364 |             0.239 |        0.118 |       0.244 |
| weight=unit                                                |                0.19  |             0.192 |        0.15  |       0.145 |
| weight=contrib+spread=tapprod                              |                0.197 |             0.223 |        0.098 |       0.135 |
| weight=permuted                                            |                0.151 |             0.149 |        0.141 |       0.167 |
| weight=random                                              |                0.137 |             0.175 |        0.125 |       0.163 |

Ground-truth metrics, mean over held-out units:

| spec                                                       |   cosine_similarity |   confmat_f1 |   topk5_iou |   topk10_iou |   topk20_iou |   topk10_precision |   mag_cos |   topk10_iou_signed |
|:-----------------------------------------------------------|--------------------:|-------------:|------------:|-------------:|-------------:|-------------------:|----------:|--------------------:|
| feats=max_only+branch=diff+post=box5                       |               0.258 |        0.445 |       0.093 |        0.182 |        0.33  |              0.758 |     0.662 |               0.159 |
| min_mode=abs_act+branch=diff                               |               0.232 |        0.383 |       0.09  |        0.175 |        0.308 |              0.733 |     0.612 |               0.151 |
| min_mode=abs_act+branch=diff+dil=inv_sqrt_d+post=box5      |               0.246 |        0.416 |       0.089 |        0.18  |        0.328 |              0.747 |     0.647 |               0.156 |
| min_mode=abs_act+branch=diff+post=box5                     |               0.253 |        0.431 |       0.091 |        0.181 |        0.327 |              0.751 |     0.658 |               0.156 |
| paper                                                      |               0.244 |        0.39  |       0.082 |        0.16  |        0.276 |              0.672 |     0.608 |               0.149 |
| weight=contrib+edge=renorm                                 |               0.327 |        0.474 |       0.075 |        0.148 |        0.264 |              0.625 |     0.616 |               0.144 |
| weight=contrib+spread=tapprod                              |               0.085 |        0.27  |       0.082 |        0.16  |        0.29  |              0.685 |     0.371 |               0.151 |
| weight=contrib_nomu+branch=diff+post=box5                  |               0.256 |        0.407 |       0.081 |        0.159 |        0.281 |              0.67  |     0.612 |               0.14  |
| weight=contrib_nomu+min_mode=abs_act+branch=diff+post=box5 |               0.262 |        0.406 |       0.087 |        0.172 |        0.305 |              0.72  |     0.616 |               0.15  |
| weight=permuted                                            |               0.031 |        0.374 |       0.058 |        0.111 |        0.195 |              0.484 |     0.56  |               0.107 |
| weight=random                                              |               0.011 |        0.329 |       0.067 |        0.13  |        0.227 |              0.562 |     0.552 |               0.087 |
| weight=unit                                                |               0.009 |        0.461 |       0.096 |        0.199 |        0.402 |              0.818 |     0.651 |               0.199 |

## 3. Real data: completeness and masking sanity (DEV and HELD-OUT datasets)

| split   | spec                                                       |   complete_corr |   complete_relerr |    gap |   top_drop |   n_ds |
|:--------|:-----------------------------------------------------------|----------------:|------------------:|-------:|-----------:|-------:|
| dev     | feats=max_only+branch=diff+post=box5                       |           0.292 |             1.343 |  0.171 |      0.324 |     38 |
| dev     | min_mode=abs_act+branch=diff                               |           0.325 |             1.315 |  0.188 |      0.345 |     38 |
| dev     | min_mode=abs_act+branch=diff+dil=inv_sqrt_d+post=box5      |           0.328 |             1.095 |  0.159 |      0.344 |     38 |
| dev     | min_mode=abs_act+branch=diff+post=box5                     |           0.325 |             1.314 |  0.157 |      0.336 |     38 |
| dev     | paper                                                      |           0.478 |            16.663 |  0.204 |      0.35  |     38 |
| dev     | weight=contrib+edge=renorm                                 |           1     |             0     |  0.185 |      0.333 |     38 |
| dev     | weight=contrib+spread=tapprod                              |           0.995 |             0     |  0.016 |      0.233 |     38 |
| dev     | weight=contrib_nomu+branch=diff+post=box5                  |           0.344 |             0.818 |  0.173 |      0.34  |     38 |
| dev     | weight=contrib_nomu+min_mode=abs_act+branch=diff+post=box5 |           0.346 |             0.844 |  0.184 |      0.366 |     38 |
| dev     | weight=permuted                                            |           0.014 |            17.447 |  0.068 |      0.259 |     38 |
| dev     | weight=random                                              |          -0.002 |             4.358 |  0.109 |      0.273 |     38 |
| dev     | weight=unit                                                |           0.11  |        177976     |  0.218 |      0.34  |     38 |
| heldout | feats=max_only+branch=diff+post=box5                       |           0.333 |             1.182 |  0.279 |      0.325 |     30 |
| heldout | min_mode=abs_act+branch=diff                               |           0.368 |             1.254 |  0.272 |      0.307 |     30 |
| heldout | min_mode=abs_act+branch=diff+dil=inv_sqrt_d+post=box5      |           0.36  |             0.866 |  0.224 |      0.301 |     30 |
| heldout | min_mode=abs_act+branch=diff+post=box5                     |           0.367 |             1.255 |  0.259 |      0.308 |     30 |
| heldout | paper                                                      |           0.422 |            18.287 |  0.214 |      0.299 |     30 |
| heldout | weight=contrib+edge=renorm                                 |           1     |             0     |  0.22  |      0.267 |     30 |
| heldout | weight=contrib+spread=tapprod                              |           0.999 |             0     | -0.043 |      0.126 |     30 |
| heldout | weight=contrib_nomu+branch=diff+post=box5                  |           0.352 |             1.22  |  0.141 |      0.233 |     30 |
| heldout | weight=contrib_nomu+min_mode=abs_act+branch=diff+post=box5 |           0.349 |             1.272 |  0.182 |      0.271 |     30 |
| heldout | weight=permuted                                            |           0.091 |            24.441 |  0.133 |      0.231 |     30 |
| heldout | weight=random                                              |           0.064 |             4.569 |  0.078 |      0.183 |     30 |
| heldout | weight=unit                                                |           0.071 |        125803     |  0.273 |      0.322 |     30 |

Masking gap when ranking by the SIGNED value instead of |S| (axis: ranking rule):

| split   | spec                                   |   gap |
|:--------|:---------------------------------------|------:|
| dev     | min_mode=abs_act+branch=diff+post=box5 | 0.115 |
| dev     | paper                                  | 0.163 |
| heldout | min_mode=abs_act+branch=diff+post=box5 | 0.049 |
| heldout | paper                                  | 0.124 |

Cost (ms per series, one dataset, batched):

| spec                                                       | dataset            |   ms_per_series |
|:-----------------------------------------------------------|:-------------------|----------------:|
| paper                                                      | SemgHandSubjectCh2 |            0.93 |
| min_mode=abs_act+branch=diff+post=box5                     | SemgHandSubjectCh2 |            0.76 |
| weight=contrib_nomu+min_mode=abs_act+branch=diff+post=box5 | SemgHandSubjectCh2 |            0.94 |
| min_mode=abs_act+branch=diff+dil=inv_sqrt_d+post=box5      | SemgHandSubjectCh2 |            0.74 |
| weight=contrib_nomu+branch=diff+post=box5                  | SemgHandSubjectCh2 |            0.94 |
| min_mode=abs_act+branch=diff                               | SemgHandSubjectCh2 |            0.74 |
| feats=max_only+branch=diff+post=box5                       | SemgHandSubjectCh2 |            0.71 |
| weight=contrib+spread=tapprod                              | SemgHandSubjectCh2 |            2.66 |
| weight=contrib+edge=renorm                                 | SemgHandSubjectCh2 |            1.29 |
| weight=permuted                                            | SemgHandSubjectCh2 |            0.9  |
| weight=random                                              | SemgHandSubjectCh2 |            0.94 |
| weight=unit                                                | SemgHandSubjectCh2 |            0.93 |
