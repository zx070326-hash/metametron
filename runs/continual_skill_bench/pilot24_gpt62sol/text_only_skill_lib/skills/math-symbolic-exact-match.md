# Math symbolic exact-match answers

Use this checklist for AMC 12, AIME, Omni-MATH, and similar exact-match math tasks.

1. Translate the problem into exact expressions. Record the original equations, the variable domains, and the quantity requested. Use SymPy integers and `Rational` values instead of floating-point intermediates.
2. Verify key algebraic steps with SymPy: simplify the difference between expressions claimed to be equal, or solve the original system in the appropriate domain. A nonzero or inconclusive simplification calls for further checking, not an assumption of equivalence.
3. Substitute each candidate into the original constraints and enforce restrictions such as nonzero denominators, positivity, and integrality. Squaring or clearing denominators can introduce invalid candidates. Evaluate the requested quantity from the valid solution, and investigate disagreements before submitting.
4. Recompute the requested quantity in SymPy directly from the validated solution and check that the exact difference from the hand-derived result is zero. For rational answers, start with exact operands (for example, `Rational(3, 5)`, not `Rational(3/5)` after Python division) and keep the reduced fraction through verification.
5. Check formatting separately from the calculation. Return the verified value or choice label as specified by the prompt. For example, `3/5` and `\frac{3}{5}` represent the same value, but use the requested notation and omit extra text when only the answer is requested.

The Omni-MATH verifier accepted `\frac{1}{2}` in `math_t029`. Use the decoded LaTeX expression when LaTeX is requested, not the doubled backslash used to escape it in JSON. This pass does not establish that other forms are rejected or validate the derivation.

For multi-answer exact-match outputs, preserve the prompt/verifier's ordering and delimiter literally. Keep radicals in exact form (for example, `1 - \sqrt{2} | 1 + \sqrt{2}`), with no explanatory text or alternate sorting unless requested.

For AIME, verify that the final requested quantity (such as `m + n` after reducing `m/n`) is an integer from 0 through 999. When the prompt requests only the answer, submit the bare decimal integer and follow any explicit padding instructions.

Treat exact-match feedback as a check of the submitted answer only. The verifier accepted `540` in `math_t009` and `321` in `math_t010`, but those passes do not validate the derivations. When reviewing a pass, record a reusable solution technique only if the problem and reasoning are available to check it.

In `math_t001`, the verifier expected `11` and flagged a symbolic calculation mismatch. The feedback does not identify the faulty step; use the original problem to locate the first disagreement rather than treating the revealed answer as a shortcut.

When a task passes with only verifier metadata (as in `math_t019`, accepted answer `2186`) and no problem statement or derivation, record the result as submission evidence only. Do not infer a reusable formula or claim that an unobserved derivation is correct; preserve the exact-match checks above for future solutions.

For numeric math tasks, distinguish exact zero from a small floating-point residual: when exact arithmetic is available, check for cancellation before rounding. When an answer-only prompt yields exact zero, submit `0`. The Putnam Axiom numeric verifier accepted `0` in `math_t040`; this confirms that submission, not a derivation or a tolerance policy.

For answer-only numeric tasks, submit a verified exact integer in plain decimal notation unless the prompt specifies otherwise. The Putnam Axiom numeric verifier awarded full credit for `55` in `math_t041`; this confirms the bare integer was accepted, not how it was derived or how alternate formats would score.
