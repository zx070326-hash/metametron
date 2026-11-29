# Parametric value at risk (VaR)

Use for programmatically scored normal (variance-covariance) VaR calculations.

1. Match the requested return definition, data window, horizon, and standard deviation convention (sample `n - 1` versus population `n`). For a linear portfolio with signed value weights, use `mu = w^T mean_returns` and `sigma = sqrt(w^T covariance w)`; do not average asset volatilities.
2. For normal horizon returns with mean `mu` and standard deviation `sigma`, the 5th-percentile return is `mu - 1.64485362695147 * sigma`. The 95% VaR as a loss fraction is its negative: `1.64485362695147 * sigma - mu`. Use a zero mean only when the task specifies or justifies it. `1.96` is not the one-sided 95% multiplier. Report the signed return cutoff instead only if requested.
3. Put mean and volatility on the same horizon. Under IID additive returns, scale one-period mean by `h` and volatility by `sqrt(h)` for `h` periods; do not rescale inputs already on the target horizon.
4. Use decimal returns in the calculation. A loss fraction of `0.032897...` is `3.2897...%`; multiply the fraction by portfolio value for currency VaR. For a sanity check, zero mean and 2% horizon volatility give about 3.29% VaR, or 32,897.07 on a portfolio worth 1,000,000. Keep full precision until formatting the requested field.

In `finance_t063`, ClawBench reported only `Parametric 95% VaR incorrect`; it did not identify the bad step or reveal the expected mean, estimator, sign, or units. Verify those against the task before submitting.
