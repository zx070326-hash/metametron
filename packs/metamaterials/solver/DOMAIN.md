# Solver pack — metamaterials (solver-owned)

This pack starts almost empty on purpose: it grows only from your own episodes.

1. Locate the task: compute its coordinates with commons (`public/scripts/bounds.py` gives η;
   `public/assets/ontology.json` gives the vocabulary). If η > 1 under a bound's assumptions,
   the task cannot be solved while all those assumptions hold — decide which one to drop.
2. Retrieve by coordinates (`LayeredStore.retrieve`): established skills are always shown; a
   provisional skill is shown to about half of matching tasks so its value can be measured.
3. Solve with white-box commons physics (`public/scripts/tmm_whitebox.py`) and your own tools.
4. Self-check with `public/scripts/invariants.py` before submitting.
5. Record the episode (success or failure, approach, failure_mode, used_items with shown flags).
   Surprising episodes may become provisional skills; matched outcomes promote or demote them.
