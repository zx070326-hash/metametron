# Finance exact-match answers

Use this checklist for TAT-QA and similar exact-match tasks.

1. Match each requested item to its row, period, and source span. Keep the order the question or output contract requires.
2. Check the table header and footnotes for scale (such as thousands or millions). For extraction, use the exact span unless the output contract specifies normalization. For calculations, use consistent units and format the result as requested. Do not add a currency symbol or scale just because the table labels the values that way.
3. Check each rendered value for currency symbols, grouping commas, decimal precision, signs or parentheses, and percent marks. Numeric equivalence alone is not enough.
4. Count the requested answer items before formatting. Return a single item without a separator; for multiple items, use ` | ` (one ASCII space on each side) when required by the output contract. Return only the answer, with no labels, Markdown, or extra whitespace.

In `finance_t001`, `$32,011 | $18,304` failed exact match. The feedback calls out span/unit formatting and the separator but does not reveal the expected string. Check both against the source and output contract rather than assuming that removing `$` or commas fixes the mismatch.

In `finance_t003`, the single value `$8,080,200` got the same separator reminder. That reminder does not establish that a pipe is missing. Check whether the prompt calls for a literal span or a calculated value in a specified unit, then verify the scale and numeric presentation independently. The feedback does not reveal the accepted form.
