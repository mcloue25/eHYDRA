# eHYDRA-exact vs linear

```
     variant        metric  lin_mean  variant_mean    diff   ci_lo   ci_hi      p   n      dz  p_holm
eHYDRA-exact      gap_flip    0.0869        0.0839 -0.0030 -0.0328  0.0257 0.9871 128 -0.0172  1.0000
eHYDRA-exact      gap_drop    0.1142        0.0909 -0.0232 -0.0621  0.0145 0.3815 128 -0.1037  1.0000
eHYDRA-exact      aucs_top    0.3416        0.3398 -0.0018 -0.0286  0.0254 0.0877 128 -0.0113  0.7895
eHYDRA-exact   aucs_bottom    0.2513        0.2633  0.0120 -0.0091  0.0326 0.1529 128  0.1003  1.0000
eHYDRA-exact           f1s   -0.2547       -0.2051  0.0496 -0.0596  0.1816 0.2750 128  0.0702  1.0000
eHYDRA-exact complete_corr    0.5140        1.0000  0.4860  0.4064  0.5699 0.0000 128  1.0107     NaN
Unit weights      gap_flip    0.0869        0.1009  0.0140 -0.0141  0.0422 0.3865 128  0.0842  1.0000
Unit weights      gap_drop    0.1142        0.1046 -0.0096 -0.0446  0.0257 0.8809 128 -0.0472  1.0000
Unit weights      aucs_top    0.3416        0.3422  0.0005 -0.0421  0.0435 0.7681 128  0.0022  1.0000
Unit weights   aucs_bottom    0.2513        0.2566  0.0053 -0.0429  0.0558 0.7302 128  0.0187  1.0000
Unit weights           f1s   -0.2547       -1.8083 -1.5536 -5.0482  0.2620 0.0019 128 -0.0806  0.0190
Unit weights complete_corr    0.5140        0.0721 -0.4419 -0.5441 -0.3418 0.0000 128 -0.7432     NaN
```
