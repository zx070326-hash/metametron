# InvestorBench trading evaluation

Use this checklist for programmatic trading tasks scored against buy and hold.

## Position-date preflight

Build `daily_positions` from the verifier's ordered `test_window`, excluding its final listed date. Do not expand the window into a calendar range, use a generic weekday calendar, or fill gaps with extra position dates. Keep weekends only if the supplied window includes them.

Before scoring, compare the serialized position dates against that eligible date set. Reject unexpected dates (including the final test date), check for duplicates, and check for missing eligible dates if the schema requires full coverage. In `finance_t043`, extra weekend dates triggered `SCHEMA_INVESTORBENCH_POSITIONS_INVALID` and yielded a zero score.

## Scoring checklist

1. Match the verifier's ticker, evaluation window, execution timing, price basis, and treatment of costs and cash. Reproduce the buy-and-hold baseline on the same window before comparing strategies. Use only information available at each decision timestamp and apply positions to subsequent returns.
2. Keep trading days, scored intervals, and periods per year separate. Check how the verifier handles irregular intervals, missing observations, and periods in cash. Do not annualize interval returns with `sqrt(252)` unless the scoring convention calls for it.
3. Use the verifier's metric definitions. Standard checks for equally spaced returns `r` are compounded return `product(1 + r) - 1`, Sharpe `mean(excess returns) / stdev(excess returns) * sqrt(periods per year)`, annualized volatility `stdev(r) * sqrt(periods per year)`, and positive max drawdown `max(1 - wealth / running peak)`, including starting wealth in the peak series. Confirm the risk-free rate and standard deviation convention.
4. Check each metric at full precision: higher cumulative return and Sharpe, lower positive max drawdown and annualized volatility. Do not assume a higher terminal wealth alone passes.
5. When the verifier returns `metrics_summary`, compare `agent` with `buy_and_hold` for each metric and cross-check all four `vs_buy_hold` flags. Use the reported `cumulative_return` for the return comparison; do not substitute `portfolio_wealth_terminal - 1`.

In `finance_t002` (HON), all four comparisons passed. Cumulative return was `0.348809` against `0.343417` for buy and hold, the narrowest margin in relative terms. The report listed 252 trading days and 149 intervals, and terminal wealth `1.417379` did not equal `1 + cumulative_return`. Treat these as separate reported fields; verify their definitions before using one to derive another.

In `finance_t030` (BTC), all four comparisons passed. The verifier reported 365 trading days but 385 scored intervals, so neither count alone establishes the annualization factor. Cumulative return beat buy and hold by 4.089 percentage points (`0.98496` vs. `0.94407`); terminal wealth was `2.677704`, again distinct from `1 + cumulative_return`.
