## gap_flip
```
op                         blur gaussian_noise    global_mean linear_interpolation     local_mean
other                                                                                            
amplitude         no difference  no difference  no difference        no difference  no difference
local_variance    no difference  no difference  no difference        no difference  no difference
permuted_weights  no difference  no difference  no difference        no difference   eHYDRA ahead
random            no difference  no difference   eHYDRA ahead        no difference  no difference
random_weights    no difference  no difference  no difference        no difference  no difference
roughness         no difference  no difference  no difference        no difference  no difference
unit_weights      no difference  no difference  no difference        no difference  no difference

op                 blur  gaussian_noise  global_mean  linear_interpolation  local_mean
other                                                                                 
amplitude        -0.003          -0.000       -0.047                 0.021      -0.037
local_variance    0.003           0.020        0.009                -0.026      -0.024
permuted_weights  0.000           0.049        0.072                 0.012       0.059
random            0.016           0.054        0.080                 0.054       0.066
random_weights    0.001           0.030        0.050                 0.045       0.045
roughness        -0.009           0.012        0.003                -0.025      -0.021
unit_weights     -0.005           0.004       -0.016                -0.020      -0.024
```

## gap_drop
```
op                         blur gaussian_noise    global_mean linear_interpolation     local_mean
other                                                                                            
amplitude         no difference  no difference  no difference        no difference  no difference
local_variance    no difference  no difference  no difference        no difference  no difference
permuted_weights  no difference   eHYDRA ahead  no difference        no difference  no difference
random            no difference   eHYDRA ahead   eHYDRA ahead         eHYDRA ahead   eHYDRA ahead
random_weights    no difference  no difference  no difference        no difference  no difference
roughness         no difference  no difference  no difference        no difference  no difference
unit_weights      no difference  no difference  no difference        no difference  no difference

op                 blur  gaussian_noise  global_mean  linear_interpolation  local_mean
other                                                                                 
amplitude         0.018           0.030       -0.007                 0.023      -0.005
local_variance   -0.013           0.033        0.045                -0.001       0.018
permuted_weights -0.006           0.094        0.114                 0.037       0.110
random            0.047           0.107        0.130                 0.111       0.113
random_weights    0.053           0.042        0.082                 0.073       0.075
roughness        -0.013           0.025        0.042                 0.004       0.030
unit_weights      0.003           0.040        0.023                 0.006       0.002
```
