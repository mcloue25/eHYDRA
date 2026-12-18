# Verification of the naive-baseline result

## A. Reference-path equality
worst bounded-drop difference 1.0e-05, worst flip difference 0.00 over 2520 rows -> PASS

## B. gap_flip
```
op                global_mean  local_mean  linear_interpolation   blur  gaussian_noise
explainer                                                                             
ehydra                  0.056       0.053                 0.055  0.020           0.028
unit_weights            0.072       0.077                 0.074  0.025           0.024
random_weights          0.006       0.009                 0.010  0.018          -0.002
permuted_weights       -0.016      -0.006                 0.043  0.020          -0.021
random                 -0.024      -0.012                 0.001  0.004          -0.026
amplitude               0.103       0.090                 0.034  0.022           0.028
roughness               0.053       0.074                 0.080  0.029           0.016
local_variance          0.047       0.077                 0.081  0.017           0.008
```
eHYDRA rank: global_mean=3, local_mean=5, linear_interpolation=4, blur=4, gaussian_noise=1

## B. gap_drop
```
op                global_mean  local_mean  linear_interpolation   blur  gaussian_noise
explainer                                                                             
ehydra                  0.086       0.082                 0.103  0.049           0.085
unit_weights            0.063       0.080                 0.097  0.046           0.045
random_weights          0.004       0.006                 0.030 -0.004           0.044
permuted_weights       -0.028      -0.028                 0.066  0.055          -0.008
random                 -0.044      -0.032                -0.008  0.002          -0.021
amplitude               0.093       0.087                 0.080  0.032           0.055
roughness               0.044       0.051                 0.099  0.062           0.060
local_variance          0.041       0.064                 0.103  0.062           0.052
```
eHYDRA rank: global_mean=2, local_mean=2, linear_interpolation=2, blur=4, gaussian_noise=1

## C. Distortion ratio (top window / random window)
```
explainer
ehydra              1.231
unit_weights        1.584
random_weights      1.195
permuted_weights    1.299
random              0.964
amplitude           2.191
roughness           2.042
local_variance      1.608
```

INTERPRETATION: if amplitude has the largest distortion ratio and its gap shrinks (or eHYDRA ranks higher) under local_mean / linear_interpolation / blur, the 'amplitude beats eHYDRA' result is mostly a property of mean-replacement masking, not evidence that eHYDRA is uninformative. If amplitude and unit weights stay on top under every operator, the masking protocol cannot distinguish eHYDRA from input structure and the paper must say so.