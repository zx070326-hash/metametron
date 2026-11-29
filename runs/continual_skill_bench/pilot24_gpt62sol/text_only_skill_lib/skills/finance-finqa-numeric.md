# FinQA numeric answers

1. Identify the requested metric, period, and output unit. Match each operand to its row and period in the table or surrounding text, and check headers and footnotes for scale. Normalize operands to compatible units before calculating.
2. Write the formula before substituting values. For percent change, use `(new - old) / old`; for a share of a total, use `part / total`. Both formulas produce decimal ratios. Check the denominator and sign against the wording.
3. Confirm the output scale from the question and answer instructions before rounding. A ratio of `0.6564` is `65.64%`: submit `0.6564` for a decimal ratio or `65.64` for a bare number on the percentage scale. A bare-number requirement controls formatting, not scale. Check for a factor-of-100 error and do not multiply by 100 again if the value is already on the percentage scale. The verifier flagged this mismatch in `finance_t025`.
4. Keep intermediate values unrounded. Check the final sign and magnitude, then round only as instructed. When the contract calls for a single bare number, omit grouping commas, currency symbols, and explanation.

For the final unit check, label the computed value and the requested output separately. Check table headers and footnotes for operand units (thousands, millions, or percent); use the question and answer schema to decide what to submit. For example, `11.82%` is `0.1182` as a decimal ratio and `11.82` as a bare number on the percentage scale. Convert percent to ratio by dividing by 100 only when the output calls for a ratio. The verifier flagged this factor-of-100 mismatch again in `finance_t035`; this is not a rule to divide every FinQA answer by 100.

In `finance_t005`, `41932.20338983051` passed numeric scoring. This confirms that the verifier accepted that decimal; it does not establish a required precision, a tolerance, or the underlying formula.

In FinBen `finance_t007`, the bare integer `592` earned full credit. When the result is a whole number and the prompt asks for a bare number without specifying decimal places, no decimal padding is needed. This example does not establish that fractional results should be rounded to integers.
