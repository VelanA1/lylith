Settings: 200 replications per scenario and n, seed 20261206, 300 held-out orders and 2000 held-out customers per replication, 90% intervals. Means over replications (width: median). `win` = share of paired replications where the advanced method beats that baseline on the primary metric (CRPS for cost and duration, log loss for response).

#### Replicated, typical worlds

**Fulfillment cost (CRPS and log score on log-cost; width = q95/q05 ratio; MAE in $)**

| n | method | avail | crps | logscore | coverage | width | mae | win |
|---|---|---|---|---|---|---|---|---|
| 5 | bayes_regression | 200/200 | 0.233 | -0.530 | 0.901 | 3.492 | 4.831 |  |
| 5 | ols_t_interval | 200/200 | 0.334 | -0.962 | 0.916 | 9.661 | 7.806 | 0.95 |
| 10 | bayes_regression | 200/200 | 0.218 | -0.462 | 0.894 | 3.241 | 4.568 |  |
| 10 | ols_t_interval | 200/200 | 0.233 | -0.548 | 0.907 | 3.868 | 4.921 | 0.86 |
| 20 | bayes_regression | 200/200 | 0.209 | -0.410 | 0.896 | 3.158 | 4.396 |  |
| 20 | ols_t_interval | 200/200 | 0.214 | -0.439 | 0.902 | 3.390 | 4.519 | 0.77 |
| 50 | bayes_regression | 200/200 | 0.199 | -0.357 | 0.896 | 3.140 | 4.163 |  |
| 50 | ols_t_interval | 200/200 | 0.200 | -0.361 | 0.898 | 3.220 | 4.176 | 0.64 |

**Fulfillment duration in days (training data right-censored)**

| n | method | avail | crps | logscore | coverage | width | mae | win |
|---|---|---|---|---|---|---|---|---|
| 5 | bayes_censored_weibull | 200/200 | 1.758 | -2.473 | 0.927 | 11.615 | 2.436 |  |
| 5 | complete_case_normal | 196/200 | 1.839 | -2.654 | 0.888 | 11.175 | 2.449 | 0.81 |
| 5 | weibull_mle_plugin | 198/200 | 1.943 | -29728.563 | 0.751 | 6.622 | 2.600 | 0.69 |
| 10 | bayes_censored_weibull | 200/200 | 1.683 | -2.420 | 0.918 | 9.966 | 2.352 |  |
| 10 | complete_case_normal | 200/200 | 1.726 | -2.559 | 0.868 | 8.530 | 2.363 | 0.70 |
| 10 | weibull_mle_plugin | 197/200 | 1.716 | -2.583 | 0.832 | 7.473 | 2.385 | 0.60 |
| 20 | bayes_censored_weibull | 200/200 | 1.625 | -2.373 | 0.906 | 9.418 | 2.291 |  |
| 20 | complete_case_normal | 200/200 | 1.658 | -2.486 | 0.868 | 8.442 | 2.297 | 0.69 |
| 20 | weibull_mle_plugin | 199/200 | 1.634 | -2.406 | 0.859 | 8.366 | 2.299 | 0.61 |
| 50 | bayes_censored_weibull | 200/200 | 1.598 | -2.349 | 0.900 | 8.740 | 2.265 |  |
| 50 | complete_case_normal | 200/200 | 1.630 | -2.469 | 0.868 | 8.020 | 2.268 | 0.75 |
| 50 | weibull_mle_plugin | 198/200 | 1.602 | -2.356 | 0.883 | 8.213 | 2.268 | 0.53 |

**Customer response rate by segment (6 segments)**

| n | method | avail | logloss | brier | coverage | width | mae | win |
|---|---|---|---|---|---|---|---|---|
| 5 | partial_pooling | 200/200 | 0.553 | 0.184 | 0.941 | 0.622 | 0.136 |  |
| 5 | complete_pooling_wald | 200/200 | 0.664 | 0.191 | 0.607 | 0.494 | 0.151 | 0.56 |
| 5 | no_pooling_wald | 200/200 | 1.045 | 0.247 | 0.134 | 0.000 | 0.229 | 0.96 |
| 10 | partial_pooling | 200/200 | 0.537 | 0.177 | 0.921 | 0.514 | 0.116 |  |
| 10 | complete_pooling_wald | 200/200 | 0.576 | 0.179 | 0.698 | 0.408 | 0.125 | 0.59 |
| 10 | no_pooling_wald | 200/200 | 0.926 | 0.229 | 0.259 | 0.157 | 0.205 | 0.98 |
| 20 | partial_pooling | 200/200 | 0.517 | 0.168 | 0.916 | 0.413 | 0.091 |  |
| 20 | complete_pooling_wald | 200/200 | 0.530 | 0.170 | 0.726 | 0.294 | 0.096 | 0.56 |
| 20 | no_pooling_wald | 200/200 | 0.768 | 0.203 | 0.415 | 0.280 | 0.166 | 0.99 |
| 50 | partial_pooling | 200/200 | 0.499 | 0.162 | 0.923 | 0.322 | 0.068 |  |
| 50 | complete_pooling_wald | 200/200 | 0.507 | 0.164 | 0.638 | 0.189 | 0.076 | 0.69 |
| 50 | no_pooling_wald | 200/200 | 0.581 | 0.175 | 0.663 | 0.347 | 0.104 | 0.93 |

#### Replicated, shifted worlds (priors off-target)

**Fulfillment cost (CRPS and log score on log-cost; width = q95/q05 ratio; MAE in $)**

| n | method | avail | crps | logscore | coverage | width | mae | win |
|---|---|---|---|---|---|---|---|---|
| 5 | bayes_regression | 200/200 | 0.255 | -0.619 | 0.878 | 3.705 | 13.790 |  |
| 5 | ols_t_interval | 200/200 | 0.328 | -0.957 | 0.919 | 9.831 | 20.523 | 0.79 |
| 10 | bayes_regression | 200/200 | 0.232 | -0.527 | 0.881 | 3.329 | 12.614 |  |
| 10 | ols_t_interval | 200/200 | 0.241 | -0.592 | 0.898 | 3.885 | 13.390 | 0.59 |
| 20 | bayes_regression | 200/200 | 0.214 | -0.438 | 0.889 | 3.257 | 11.757 |  |
| 20 | ols_t_interval | 200/200 | 0.216 | -0.456 | 0.896 | 3.477 | 12.027 | 0.56 |
| 50 | bayes_regression | 200/200 | 0.202 | -0.364 | 0.897 | 3.126 | 11.062 |  |
| 50 | ols_t_interval | 200/200 | 0.202 | -0.367 | 0.900 | 3.197 | 11.089 | 0.55 |

**Fulfillment duration in days (training data right-censored)**

| n | method | avail | crps | logscore | coverage | width | mae | win |
|---|---|---|---|---|---|---|---|---|
| 5 | bayes_censored_weibull | 200/200 | 6.454 | -3.664 | 0.826 | 27.687 | 8.770 |  |
| 5 | complete_case_normal | 194/200 | 6.786 | -3.989 | 0.822 | 29.826 | 8.730 | 0.73 |
| 5 | weibull_mle_plugin | 198/200 | 7.689 | -278.791 | 0.752 | 25.708 | 9.540 | 0.75 |
| 10 | bayes_censored_weibull | 200/200 | 6.268 | -3.603 | 0.856 | 30.657 | 8.582 |  |
| 10 | complete_case_normal | 200/200 | 6.580 | -4.027 | 0.799 | 25.277 | 8.543 | 0.81 |
| 10 | weibull_mle_plugin | 200/200 | 6.537 | -3.824 | 0.826 | 29.430 | 8.813 | 0.68 |
| 20 | bayes_censored_weibull | 200/200 | 6.123 | -3.554 | 0.883 | 31.490 | 8.453 |  |
| 20 | complete_case_normal | 200/200 | 6.448 | -4.081 | 0.807 | 23.795 | 8.427 | 0.92 |
| 20 | weibull_mle_plugin | 200/200 | 6.176 | -3.579 | 0.872 | 31.329 | 8.494 | 0.57 |
| 50 | bayes_censored_weibull | 200/200 | 6.026 | -3.531 | 0.891 | 33.368 | 8.347 |  |
| 50 | complete_case_normal | 200/200 | 6.404 | -4.243 | 0.797 | 22.852 | 8.355 | 0.97 |
| 50 | weibull_mle_plugin | 200/200 | 6.036 | -3.538 | 0.888 | 33.438 | 8.350 | 0.59 |

**Customer response rate by segment (6 segments)**

| n | method | avail | logloss | brier | coverage | width | mae | win |
|---|---|---|---|---|---|---|---|---|
| 5 | partial_pooling | 200/200 | 0.735 | 0.266 | 0.917 | 0.686 | 0.154 |  |
| 5 | complete_pooling_wald | 200/200 | 0.859 | 0.288 | 0.769 | 0.721 | 0.197 | 0.90 |
| 5 | no_pooling_wald | 200/200 | 1.396 | 0.352 | 0.237 | 0.250 | 0.298 | 1.00 |
| 10 | partial_pooling | 200/200 | 0.711 | 0.257 | 0.911 | 0.581 | 0.134 |  |
| 10 | complete_pooling_wald | 200/200 | 0.734 | 0.266 | 0.770 | 0.510 | 0.154 | 0.76 |
| 10 | no_pooling_wald | 200/200 | 1.298 | 0.335 | 0.393 | 0.321 | 0.271 | 0.98 |
| 20 | partial_pooling | 200/200 | 0.689 | 0.247 | 0.914 | 0.489 | 0.108 |  |
| 20 | complete_pooling_wald | 200/200 | 0.701 | 0.253 | 0.746 | 0.360 | 0.121 | 0.75 |
| 20 | no_pooling_wald | 200/200 | 1.058 | 0.300 | 0.568 | 0.413 | 0.213 | 0.99 |
| 50 | partial_pooling | 200/200 | 0.674 | 0.240 | 0.902 | 0.383 | 0.088 |  |
| 50 | complete_pooling_wald | 200/200 | 0.688 | 0.247 | 0.595 | 0.231 | 0.108 | 0.72 |
| 50 | no_pooling_wald | 200/200 | 0.766 | 0.258 | 0.790 | 0.473 | 0.133 | 0.92 |

#### Fixed dataset (data/*.csv, single run)

**Fulfillment cost (CRPS and log score on log-cost; width = q95/q05 ratio; MAE in $)**

| n | method | avail | crps | logscore | coverage | width | mae | win |
|---|---|---|---|---|---|---|---|---|
| 5 | bayes_regression | 1/1 | 0.314 | -0.848 | 0.864 | 5.408 | 4.874 |  |
| 5 | ols_t_interval | 1/1 | 0.432 | -1.249 | 1.000 | 137.095 | 5.706 | 1.00 |
| 10 | bayes_regression | 1/1 | 0.308 | -0.826 | 0.944 | 7.734 | 4.884 |  |
| 10 | ols_t_interval | 1/1 | 0.502 | -1.280 | 0.860 | 11.485 | 7.852 | 1.00 |
| 20 | bayes_regression | 1/1 | 0.276 | -0.742 | 0.966 | 7.871 | 4.324 |  |
| 20 | ols_t_interval | 1/1 | 0.283 | -0.811 | 0.984 | 11.124 | 4.304 | 1.00 |
| 50 | bayes_regression | 1/1 | 0.289 | -0.758 | 0.946 | 6.578 | 4.533 |  |
| 50 | ols_t_interval | 1/1 | 0.295 | -0.782 | 0.950 | 7.233 | 4.626 | 1.00 |

**Fulfillment duration in days (training data right-censored)**

| n | method | avail | crps | logscore | coverage | width | mae | win |
|---|---|---|---|---|---|---|---|---|
| 5 | bayes_censored_weibull | 1/1 | 1.694 | -2.527 | 0.762 | 5.613 | 2.279 |  |
| 5 | complete_case_normal | 1/1 | 1.741 | -2.702 | 0.726 | 5.771 | 2.296 | 1.00 |
| 5 | weibull_mle_plugin | 1/1 | 1.841 | -4.702 | 0.530 | 3.620 | 2.315 | 1.00 |
| 10 | bayes_censored_weibull | 1/1 | 1.438 | -2.324 | 0.956 | 11.239 | 1.972 |  |
| 10 | complete_case_normal | 1/1 | 1.651 | -2.672 | 0.718 | 5.274 | 2.156 | 1.00 |
| 10 | weibull_mle_plugin | 1/1 | 1.409 | -2.277 | 0.920 | 8.784 | 1.972 | 0.00 |
| 20 | bayes_censored_weibull | 1/1 | 1.453 | -2.311 | 0.906 | 7.945 | 2.059 |  |
| 20 | complete_case_normal | 1/1 | 1.875 | -3.567 | 0.550 | 3.890 | 2.344 | 1.00 |
| 20 | weibull_mle_plugin | 1/1 | 1.462 | -2.326 | 0.866 | 7.113 | 2.070 | 1.00 |
| 50 | bayes_censored_weibull | 1/1 | 1.408 | -2.274 | 0.912 | 8.595 | 1.972 |  |
| 50 | complete_case_normal | 1/1 | 1.421 | -2.369 | 0.904 | 8.092 | 1.976 | 1.00 |
| 50 | weibull_mle_plugin | 1/1 | 1.407 | -2.273 | 0.904 | 8.175 | 1.972 | 0.00 |

**Customer response rate by segment (6 segments)**

| n | method | avail | logloss | brier | coverage | width | mae | win |
|---|---|---|---|---|---|---|---|---|
| 5 | partial_pooling | 1/1 | 0.642 | 0.225 | 1.000 | 0.680 | 0.139 |  |
| 5 | complete_pooling_wald | 1/1 | 0.623 | 0.215 | 1.000 | 0.721 | 0.114 | 0.00 |
| 5 | no_pooling_wald | 1/1 | 1.404 | 0.341 | 0.250 | 0.250 | 0.319 | 1.00 |
| 10 | partial_pooling | 1/1 | 0.611 | 0.209 | 1.000 | 0.600 | 0.098 |  |
| 10 | complete_pooling_wald | 1/1 | 0.591 | 0.201 | 1.000 | 0.477 | 0.044 | 0.00 |
| 10 | no_pooling_wald | 1/1 | 1.480 | 0.360 | 0.200 | 0.156 | 0.348 | 1.00 |
| 20 | partial_pooling | 1/1 | 0.603 | 0.204 | 1.000 | 0.434 | 0.062 |  |
| 20 | complete_pooling_wald | 1/1 | 0.606 | 0.206 | 0.833 | 0.294 | 0.087 | 1.00 |
| 20 | no_pooling_wald | 1/1 | 0.987 | 0.267 | 0.500 | 0.391 | 0.238 | 1.00 |
| 50 | partial_pooling | 1/1 | 0.637 | 0.215 | 0.833 | 0.374 | 0.120 |  |
| 50 | complete_pooling_wald | 1/1 | 0.590 | 0.200 | 1.000 | 0.204 | 0.055 | 0.00 |
| 50 | no_pooling_wald | 1/1 | 0.889 | 0.254 | 0.667 | 0.423 | 0.223 | 1.00 |

#### Reliability verdicts vs actual error (advanced methods, replicated tracks, all n pooled)

Cost and duration: one verdict per replication (typical-order query), error = CRPS. Response: one verdict per segment, error = |estimated - true rate|.

| scenario | task | verdict | count | mean error | mean coverage | n values |
|---|---|---|---|---|---|---|
| typical | cost | reliable | 408 | 0.196 | 0.894 | 5,10,20,50 |
| typical | cost | limited | 210 | 0.225 | 0.899 | 5,10,20 |
| typical | cost | insufficient | 182 | 0.245 | 0.899 | 5,10 |
| typical | duration | reliable | 455 | 1.648 | 0.905 | 10,20,50 |
| typical | duration | limited | 264 | 1.683 | 0.926 | 5,10,20 |
| typical | duration | insufficient | 81 | 1.715 | 0.910 | 5 |
| typical | response | reliable | 194 | 0.052 | 0.871 | 20,50 |
| typical | response | limited | 1203 | 0.067 | 0.930 | 10,20,50 |
| typical | response | insufficient | 3403 | 0.122 | 0.927 | 5,10,20,50 |
| shifted | cost | reliable | 389 | 0.202 | 0.887 | 10,20,50 |
| shifted | cost | limited | 220 | 0.238 | 0.882 | 5,10,20 |
| shifted | cost | insufficient | 191 | 0.260 | 0.890 | 5,10 |
| shifted | duration | reliable | 489 | 6.108 | 0.880 | 10,20,50 |
| shifted | duration | limited | 267 | 6.329 | 0.842 | 5,10 |
| shifted | duration | insufficient | 44 | 6.764 | 0.819 | 5 |
| shifted | response | reliable | 1 | 0.046 | 1.000 | 50 |
| shifted | response | limited | 413 | 0.084 | 0.877 | 10,20,50 |
| shifted | response | insufficient | 4386 | 0.129 | 0.914 | 5,10,20,50 |
