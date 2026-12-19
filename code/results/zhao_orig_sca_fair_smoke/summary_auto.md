# zhao_orig_sca_fair 自动汇总（2026-12-19T11:15:23；N=480）
## SCA
| method | mean Mbps | step std | seed std | median | min | max | feasible | cmin_ok | mean n_iter | converged | time s/step | p_c frac | scalar | MRT-realized |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rsma_sca | 1256.09 | 59.85 | 0.00 | 1247.74 | 1169.01 | 1344.98 | 1.000 | 1.000 | 13.12 | 1.000 | 0.1257 | 0.0005 | 358.50 | 334.24 |
| sdma_sca | 1257.31 | 60.96 | 0.00 | 1249.55 | 1169.04 | 1348.52 | 1.000 | 1.000 | 10.50 | 1.000 | 0.0561 | 0.0000 | 296.93 | 326.04 |
| noma_sca | 288.66 | 13.28 | 0.00 | 286.43 | 274.09 | 309.94 | 1.000 | 1.000 | 0.00 | 0.000 | 0.0074 | 1.0000 | 337.77 | 217.43 |
| noma_sca_wc | 311.64 | 7.49 | 0.00 | 312.62 | 300.27 | 324.32 | 1.000 | 1.000 | 7.12 | 1.000 | 0.1228 | 1.0000 | 337.77 | 217.43 |
| nonsem_sca | 317.88 | 15.20 | 0.00 | 315.92 | 295.84 | 340.53 | 1.000 | 1.000 | 11.25 | 1.000 | 0.1069 | 0.0001 | 100.02 | 83.08 |

## W-opt
| method | mean Mbps | step std | seed std | median | min | max | feasible | cmin_ok | repair | time s/step | p_c frac | scalar | MRT-realized |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nonsem_wopt | 313.47 | 18.87 | 0.00 | 312.73 | 286.67 | 340.10 | 1.000 | 1.000 | 0 | 0.596 | 0.0149 | 100.02 | 83.08 |
| rsma02_wopt | 1240.41 | 74.95 | 0.00 | 1237.79 | 1136.90 | 1347.46 | 1.000 | 1.000 | 0 | 0.594 | 0.0141 | 358.50 | 328.42 |
| rsma02_wopt_plusinit | 1250.51 | 63.32 | 0.00 | 1237.50 | 1169.92 | 1346.57 | 1.000 | 1.000 | 0 | 0.589 | 0.0141 | 358.50 | 357.30 |

## 配对差
| pair | Δmean Mbps | Δmedian | gain mean % | better/worse | ratio | seed t | seed p |
|---|---:|---:|---:|---|---:|---:|---:|
| sdma_sca - sdma_wopt | +27207710.54 | +5964667.71 | +2.39 | 8/0 | 1.0221 | nan | nan |
| noma_sca_wc - noma_wopt | -888892.64 | +13246.87 | -0.29 | 7/1 | 0.9972 | nan | nan |
| rsma_sca - rsma_wopt_plus | +5580315.73 | +2511865.95 | +0.46 | 6/2 | 1.0045 | nan | nan |
| rsma_sca - rsma02_wopt | +15673549.59 | +1891635.91 | +1.37 | 4/4 | 1.0126 | nan | nan |
| rsma_sca - sdma_sca | -1.22 | -0.33 | -0.09 | 0/8 | 0.9990 | nan | nan |
| rsma_sca - noma_sca_wc | +944.44 | +928.67 | +303.45 | 8/0 | 4.0305 | nan | nan |
| sdma_sca - noma_sca_wc | +945.67 | +930.47 | +303.84 | 8/0 | 4.0345 | nan | nan |
| sdma_sca - sdma_scalar | +960.38 | +952.62 | +323.44 | 8/0 | 4.2344 | nan | nan |
| noma_sca_wc - noma_scalar | -26.13 | -25.15 | -7.73 | 0/8 | 0.9227 | nan | nan |
| rsma_sca - rsma_scalar | +897.59 | +889.24 | +250.37 | 8/0 | 3.5037 | nan | nan |
| sdma_sca - mrt_sdma | +931.27 | +944.17 | +306.71 | 8/0 | 3.8563 | nan | nan |
| noma_sca_wc - mrt_noma | +94.21 | +85.69 | +51.04 | 8/0 | 1.4333 | nan | nan |
| rsma_sca - mrt_rsma | +921.84 | +928.44 | +291.85 | 8/0 | 3.7580 | nan | nan |
| noma_sca - noma_scalar | -49.11 | -51.33 | -14.54 | 0/8 | 0.8546 | nan | nan |
| noma_sca - noma_sca_wc | -22.98 | -23.31 | -7.35 | 0/8 | 0.9263 | nan | nan |
| nonsem_sca - nonsem_scalar | +217.86 | +215.90 | +217.82 | 8/0 | 3.1782 | nan | nan |
| nonsem_sca - mrt_nonsem | +234.80 | +237.12 | +300.32 | 8/0 | 3.8261 | nan | nan |
| nonsem_sca - nonsem_wopt | +4416029.14 | +1264970.30 | +1.51 | 7/1 | 1.0141 | nan | nan |
| nonsem_sca - sdma_sca | -939.43 | -933.63 | -74.72 | 0/8 | 0.2528 | nan | nan |
| nonsem_wopt - scalar | +213446578.90 | +212713426.17 | +213.41 | 8/0 | 3.1341 | nan | nan |
| nonsem_wopt - mrt_realized | +230382567.65 | +233985682.44 | +294.70 | 8/0 | 3.7729 | nan | nan |
| rsma02_wopt - scalar | +881913024.66 | +879288730.45 | +246.00 | 8/0 | 3.4600 | nan | nan |
| rsma02_wopt - mrt_realized | +911991680.38 | +924334878.48 | +296.89 | 8/0 | 3.7769 | nan | nan |
| rsma02_wopt_plusinit - scalar | +892006258.52 | +879003070.79 | +248.82 | 8/0 | 3.4882 | nan | nan |
| rsma02_wopt_plusinit - mrt_realized | +893203691.07 | +875055745.07 | +252.39 | 8/0 | 3.4999 | nan | nan |
| nonsem_wopt - sdma_wopt | -916635366.85 | -918726475.03 | -74.49 | 0/8 | 0.2548 | nan | nan |
| nonsem_wopt - noma_wopt | +933741.14 | -8041700.78 | +0.38 | 3/5 | 1.0030 | nan | nan |
| nonsem_wopt - rsma_wopt_plus | -937039361.79 | -932142646.40 | -74.94 | 0/8 | 0.2507 | nan | nan |
| rsma02_wopt - rsma_wopt_plus | -10093233.86 | +0.00 | -0.83 | 3/3 | 0.9919 | nan | nan |
| rsma02_wopt_plusinit - rsma_wopt_plus | +0.00 | +0.00 | +0.00 | 0/0 | 1.0000 | nan | nan |
| rsma02_wopt - rsma02_wopt_plusinit | -10093233.86 | +0.00 | -0.83 | 3/3 | 0.9919 | nan | nan |
