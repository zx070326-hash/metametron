# Finance ClawBench programmatic submissions

Use this preflight for finance tasks scored by a programmatic verifier.

1. Treat the requested output schema as part of correctness: preserve required field names, nesting, ordering, scalar types, and units; omit explanatory prose and undocumented fields.
2. Derive the input window and calculation conventions from the task prompt and supplied data before calculating. Check dates, inclusivity, missing observations, annualization, rounding, signs, and whether values are ratios, percentages, or currency amounts.
3. Keep full precision through intermediate steps. Round or format only at the final boundary, and only as the prompt or schema requires.
4. Validate the serialized answer locally: parse it, check required fields and types, reject extra fields, and verify that every reported value is finite and on the requested scale.
5. A passed verifier confirms the submitted behavior for that task; do not infer an unstated formula, tolerance, precision rule, or general market assumption from the pass alone.
6. When recording a reusable convention, retain its source (the prompt, schema, or explicit verifier feedback). A pass-only report is not enough to reconstruct a convention if the original task materials are unavailable.
