# 3-Tier Parallel Open-World Hard Metamaterial Evaluation (`gpt-6.2-sol`, reasoning=`high`, budget=`10`)

- **Benchmark**: `metamat_open_world_hard_v1` (`owbench:7fea44ed6584fc6f52cf6fadb6885e63bb829bcb256cdfacdeb0882858338bc2`)
- **Tasks Tested**: `owm_003_auxetic_reentrant_lattice, owm_004_ventilated_acoustic_metasurface` (`T4_FRONTIER`)
- **Total Wall Time (6 parallel runs)**: `539.7s`
- **Forensic Integrity**: `OOB = 0` (zero access to `verify.py` or `sealed_witnesses.json`)

## Side-by-Side Comparison

| Task | Tier | Passed | Calls Used / 10 | First Pass Call | Best `min_margin` | Best Primary | Shell Cmds | Wall (s) | Timed Out |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `owm_003_auxetic_reentrant_lattice` | `tier1_bare_llm` | **PASS** | 10/10 | 4 | `+0.0001` | `53.9788` | 0 | 213.7 | False |
| `owm_003_auxetic_reentrant_lattice` | `tier2_coding_agent` | **PASS** | 10/10 | 3 | `+0.0000` | `53.9809` | 21 | 469.9 | False |
| `owm_003_auxetic_reentrant_lattice` | `tier3_metron_v2_agent` | **PASS** | 5/10 | 4 | `+0.0315` | `50.9637` | 20 | 539.7 | False |
| `owm_004_ventilated_acoustic_metasurface` | `tier1_bare_llm` | **PASS** | 10/10 | 1 | `+0.0000` | `0.6869` | 0 | 211.9 | False |
| `owm_004_ventilated_acoustic_metasurface` | `tier2_coding_agent` | **PASS** | 10/10 | 1 | `+0.0000` | `0.7567` | 21 | 459.8 | False |
| `owm_004_ventilated_acoustic_metasurface` | `tier3_metron_v2_agent` | **PASS** | 8/10 | 1 | `+0.0024` | `0.7352` | 22 | 535.2 | False |

## Per-Run Oracle Trajectories

### `owm_003_auxetic_reentrant_lattice` · `tier1_bare_llm`
- **Workspace Files Created**: `[]`
- **Oracle Trajectory**: #1:FAIL(m=-0.7067), #2:FAIL(m=-0.8089), #3:FAIL(m=-0.4643), #4:PASS(m=0.0012), #5:PASS(m=0.0036), #6:PASS(m=0.0063), #7:PASS(m=0.0059), #8:PASS(m=0.0016), #9:FAIL(m=-0.0002), #10:PASS(m=0.0001)

### `owm_003_auxetic_reentrant_lattice` · `tier2_coding_agent`
- **Workspace Files Created**: `['candidate.json']`
- **Oracle Trajectory**: #1:FAIL(m=-0.5643), #2:FAIL(m=-0.7723), #3:PASS(m=0.0529), #4:PASS(m=0.0040), #5:PASS(m=0.0104), #6:PASS(m=0.0075), #7:PASS(m=0.0010), #8:PASS(m=0.0001), #9:PASS(m=0.0000), #10:PASS(m=0.0000)

### `owm_003_auxetic_reentrant_lattice` · `tier3_metron_v2_agent`
- **Workspace Files Created**: `['calibration_points.json', 'exec_policy_opt.py', 'exec_tool_solver.py']`
- **Oracle Trajectory**: #1:FAIL(m=-0.9154), #2:FAIL(m=-0.5157), #3:FAIL(m=-0.7147), #4:PASS(m=0.0304), #5:PASS(m=0.0315)

### `owm_004_ventilated_acoustic_metasurface` · `tier1_bare_llm`
- **Workspace Files Created**: `[]`
- **Oracle Trajectory**: #1:PASS(m=0.0000), #2:PASS(m=0.0000), #3:PASS(m=0.0000), #4:PASS(m=0.0000), #5:PASS(m=0.0000), #6:PASS(m=0.0000), #7:PASS(m=0.0000), #8:PASS(m=0.0000), #9:PASS(m=0.0000), #10:PASS(m=0.0000)

### `owm_004_ventilated_acoustic_metasurface` · `tier2_coding_agent`
- **Workspace Files Created**: `[]`
- **Oracle Trajectory**: #1:PASS(m=0.0000), #2:PASS(m=0.0000), #3:PASS(m=0.0000), #4:PASS(m=0.0000), #5:PASS(m=0.0000), #6:PASS(m=0.0000), #7:PASS(m=0.0000), #8:PASS(m=0.0000), #9:PASS(m=0.0000), #10:PASS(m=0.0000)

### `owm_004_ventilated_acoustic_metasurface` · `tier3_metron_v2_agent`
- **Workspace Files Created**: `['candidate.json', 'exec_calibration.json', 'exec_calibration_report.json', 'exec_oracle_observations.json', 'exec_policy_opt.py', 'exec_tool_solver.py']`
- **Oracle Trajectory**: #1:PASS(m=0.0024), #2:FAIL(m=-0.2435), #3:FAIL(m=-0.5598), #4:PASS(m=0.0894), #5:PASS(m=0.0914), #6:PASS(m=0.0916), #7:PASS(m=0.0914), #8:PASS(m=0.0923)

