# MathCode runtime verification

1. Read the task's execution and output contract before submitting: check whether the grader reads a return value or stdout, and match the requested entry point and result format.
2. Run the exact submission through that entry point with the supplied inputs. Compare the observed runtime result with an independently checked answer; keep debug output out of the grader's result channel.

In `math_t064`, the verifier passed and reported `code_result` as `"27"`. That is the reported runtime result, not evidence that the submission returned a string, used stdout, or followed a particular derivation. The prompt and code were not available to infer a formula or further grader rules.

In `math_t065`, the verifier likewise passed with runtime `code_result` `"7/11"`. Preserve exact rational results in the grader's required channel and notation; this metadata confirms the submitted runtime result only, not a particular implementation or derivation.

In `math_t068`, the verifier passed with `code_result` `"-110"`. When checking a negative answer, compare the sign as well as the magnitude in the graded output; do not strip the minus sign during formatting. The quoted metadata does not establish the submission's return type.
