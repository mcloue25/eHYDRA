# Second-model report
* 37 datasets; exactness max rel. error 8.4e-05.
```
          Explainer              Flip gap         Score-drop gap p (top>random)
        eMiniRocket 0.008 [-0.039, 0.062]  0.013 [-0.066, 0.086]          0.601
eMiniRocket_centred  0.120 [0.059, 0.187]   0.167 [0.095, 0.236]         0.0008
          amplitude  0.145 [0.084, 0.211]   0.152 [0.059, 0.251]         0.0001
             random 0.002 [-0.020, 0.025] -0.012 [-0.045, 0.025]          0.561
             eHYDRA  0.055 [0.012, 0.102]   0.083 [0.015, 0.153]          0.012
```
Reading: if eMiniRocket's gap is clearly above random AND above amplitude, the projection idea generalises across the ROCKET family; say it in the paper as 'the same projection is exact for a MiniRocket-style model (decomposition error ~1e-7) and its saliency passes the same masking test'.
