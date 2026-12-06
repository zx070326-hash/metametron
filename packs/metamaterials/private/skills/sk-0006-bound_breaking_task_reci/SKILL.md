# Generator skill: bound-breaking task

When: a bound in commons has an assumption that a real design can drop, or the solver VIEW shows skills
that rely on that assumption (linkage channel `assumption`).
Procedure: set η_assumption > 1 (impossible while the assumption holds — essential by the bound itself),
then find a witness that drops it. Contract adds `drops_<assumption>` (executable check in
`public/scripts/invariants.py`) and keeps `rozanov_consistent` (beating the general bound = bug).
