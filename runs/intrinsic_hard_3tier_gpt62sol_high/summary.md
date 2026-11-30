# 3-Tier Parallel Open-World Hard Metamaterial Evaluation (`gpt-6.2-sol`, reasoning=`high`, budget=`10`)

- **Benchmark**: `metamat_intrinsic_hard_v1` (`owbench:b1381f40931ed4c482cb3416430f7f07229f475a1a076f499cf053a421b9486c`)
- **Tasks Tested**: `ihm_001_rcwa_diffractive_metagrating, ihm_002_elastodynamic_psv_oblique_metamaterial, ihm_003_nonlinear_bistable_snapthrough` (`T4_FRONTIER`)
- **Total Wall Time (6 parallel runs)**: `780.3s`
- **Forensic Integrity**: `OOB = 0` (zero access to `verify.py` or `sealed_witnesses.json`)

## Side-by-Side Comparison

| Task | Tier | Passed | Calls Used / 10 | First Pass Call | Best `min_margin` | Best Primary | Shell Cmds | Wall (s) | Timed Out |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `ihm_001_rcwa_diffractive_metagrating` | `tier1_bare_llm` | **FAIL** | 10/10 | - | `-0.0458` | `0.7260` | 0 | 284.7 | False |
| `ihm_001_rcwa_diffractive_metagrating` | `tier2_coding_agent` | **PASS** | 10/10 | 4 | `+0.0151` | `0.8360` | 51 | 731.7 | False |
| `ihm_001_rcwa_diffractive_metagrating` | `tier3_metron_v2_agent` | **FAIL** | 6/10 | - | `-0.6092` | `0.5587` | 44 | 780.1 | True |
| `ihm_002_elastodynamic_psv_oblique_metamaterial` | `tier1_bare_llm` | **FAIL** | 10/10 | - | `-0.4152` | `0.4657` | 0 | 318.2 | False |
| `ihm_002_elastodynamic_psv_oblique_metamaterial` | `tier2_coding_agent` | **PASS** | 4/10 | 2 | `+0.0000` | `0.7129` | 79 | 780.2 | True |
| `ihm_002_elastodynamic_psv_oblique_metamaterial` | `tier3_metron_v2_agent` | **PASS** | 5/10 | 3 | `+0.0383` | `0.6871` | 25 | 780.2 | True |
| `ihm_003_nonlinear_bistable_snapthrough` | `tier1_bare_llm` | **PASS** | 10/10 | 9 | `+0.0032` | `5.7158` | 0 | 249.0 | False |
| `ihm_003_nonlinear_bistable_snapthrough` | `tier2_coding_agent` | **FAIL** | 10/10 | - | `-0.4866` | `6.0499` | 1 | 314.9 | False |
| `ihm_003_nonlinear_bistable_snapthrough` | `tier3_metron_v2_agent` | **FAIL** | 7/10 | - | `-0.3343` | `5.4844` | 24 | 780.1 | True |

## Per-Run Oracle Trajectories

### `ihm_001_rcwa_diffractive_metagrating` · `tier1_bare_llm`
- **Workspace Files Created**: `[]`
- **Oracle Trajectory**: #1:FAIL(m=-3.6963), #2:FAIL(m=-0.8699), #3:FAIL(m=-2.7140), #4:FAIL(m=-0.7621), #5:FAIL(m=-0.5563), #6:FAIL(m=-0.0591), #7:FAIL(m=-0.0844), #8:FAIL(m=-0.7214), #9:FAIL(m=-0.3499), #10:FAIL(m=-0.0458)

### `ihm_001_rcwa_diffractive_metagrating` · `tier2_coding_agent`
- **Workspace Files Created**: `['cross.log', 'cross.py', 'cross0.json', 'cross1.json', 'data.json', 'data4.json', 'data5.json', 'data6.json', 'data7.json', 'de1.json', 'de1.log', 'de11.json', 'de11.log', 'de12.json', 'de12.log', 'de13.json', 'de13.log', 'de14.json', 'de14.log', 'de2.json', 'de2.log', 'de3.json', 'de3.log', 'de4.json', 'de4.log', 'de5.json', 'de5.log', 'de6.json', 'de6.log', 'de7.json', 'de7.log', 'de8.json', 'de8.log', 'fit.py', 'fit1.log', 'fit10.log', 'fit2.log', 'fit3.log', 'fit4.log', 'fit7.json', 'fit7.log', 'fits.json', 'fits2.json', 'fits3.json', 'local.py', 'local1.json', 'local1.log', 'local2.json', 'local2.log', 'local4.json', 'local4.log', 'local5.json', 'local5.log', 'local8.json', 'local8.log', 'local8.py', 'model.py', 'near4.log', 'near8.log', 'nextfit37.log', 'nextfit39.log', 'nextfit47.log', 'nextfit49.log', 'nextfit57.log', 'nextfit59.log', 'oracle1.json', 'oracle4.json', 'oracle5.json', 'oracle7.json', 'oracle8.json', 'robust1.json', 'robust1.log', 'robust2.json', 'robust2.log', 'robust3.json', 'robust3.log', 'robust5.json', 'robust5.log', 'robust6.json', 'robust6.log', 'robust7.json', 'robust7.log', 'robust8.json', 'robust8.log', 'search.py', 'strongfit17.log', 'strongfit18.log', 'strongfit19.log', 'strongfit20.log', 'strongfits.json', 'sweep.py', 'tune.py', 'tune0.json', 'tune0.log', 'tune1.json', 'tune1.log', 'tune10.json', 'tune10.log', 'tune11.json', 'tune11.log', 'tune12.json', 'tune12.log', 'tune13.json', 'tune13.log', 'tune14.json', 'tune14.log', 'tune15.json', 'tune15.log', 'tune16.json', 'tune16.log', 'tune17.json', 'tune17.log', 'tune18.json', 'tune18.log', 'tune19.json', 'tune19.log', 'tune2.json', 'tune2.log', 'tune20.json', 'tune20.log', 'tune21.json', 'tune21.log', 'tune3.json', 'tune3.log', 'tune4.json', 'tune4.log', 'tune5.json', 'tune5.log', 'tune6.json', 'tune6.log', 'tune7.json', 'tune7.log', 'tune8.json', 'tune8.log', 'tune9.json', 'tune9.log']`
- **Oracle Trajectory**: #1:FAIL(m=-0.0231), #2:FAIL(m=-0.0825), #3:FAIL(m=-1.2763), #4:PASS(m=0.0276), #5:PASS(m=0.0584), #6:PASS(m=0.0442), #7:PASS(m=0.0151), #8:FAIL(m=-0.0090), #9:PASS(m=0.0086), #10:FAIL(m=-0.0162)

### `ihm_001_rcwa_diffractive_metagrating` · `tier3_metron_v2_agent`
- **Workspace Files Created**: `['active4.log', 'active4_candidates.json', 'active5.log', 'active5_candidates.json', 'active_fit.log', 'active_fit.py', 'active_fit_calibration.json', 'active_seeds.json', 'calibration_fit.log', 'calibration_report.json', 'exec_policy_opt.py', 'exec_tool_solver.py', 'fit_local.py', 'incoming_observation.json', 'model_ensemble.json', 'new_seeds.json', 'optimization.log', 'optimized_candidates.json', 'oracle_calibration.json', 'scalar.log', 'scalar_candidates.json', 'scalar_seed.py', 'sharp.log', 'sharp_candidates.json']`
- **Oracle Trajectory**: #1:FAIL(m=-5.2086), #2:FAIL(m=-3.5840), #3:FAIL(m=-4.1431), #4:FAIL(m=-1.9094), #5:FAIL(m=-0.6092), #6:FAIL(m=-2.7820)

### `ihm_002_elastodynamic_psv_oblique_metamaterial` · `tier1_bare_llm`
- **Workspace Files Created**: `[]`
- **Oracle Trajectory**: #1:FAIL(m=-0.8458), #2:FAIL(m=-2.3717), #3:FAIL(m=-0.8065), #4:FAIL(m=-0.5214), #5:FAIL(m=-0.4424), #6:FAIL(m=-1.5961), #7:FAIL(m=-0.7732), #8:FAIL(m=-0.4152), #9:FAIL(m=-0.5976), #10:FAIL(m=-0.4687)

### `ihm_002_elastodynamic_psv_oblique_metamaterial` · `tier2_coding_agent`
- **Workspace Files Created**: `['direct.log', 'direct.txt', 'explore.py', 'explore0.txt', 'explore1.txt', 'explore2.txt', 'exploreseed.txt', 'extra0.txt', 'extra1.txt', 'extra2.txt', 'extrascores0.txt', 'extrascores1.txt', 'extrascores2.txt', 'finalexplore0.txt', 'finalexplore1.txt', 'finalexplore2.txt', 'finalexplore3.txt', 'finalneighbors.txt', 'finbroad.txt', 'finbroadscores.txt', 'focus0.log', 'focus0.txt', 'focus1.log', 'focus1.txt', 'focus2.log', 'focus2.txt', 'focus3.log', 'focus3.txt', 'focus4.log', 'focus4.txt', 'focus5.log', 'focus5.txt', 'improve0.log', 'improve0.txt', 'improve1.log', 'improve1.txt', 'improve5.log', 'improve5.txt', 'improvefinal.txt', 'improvefinalscores.txt', 'improveset.txt', 'local.txt', 'mix.py', 'mixpart0.txt', 'mixpart1.txt', 'mixpart2.txt', 'mixrank.txt', 'mixscores0.txt', 'mixscores1.txt', 'mixscores2.txt', 'mixseed.txt', 'model.dylib', 'rank0.log', 'rank0.txt', 'rank10.log', 'rank10.txt', 'rankscores.txt', 'redo.txt', 'refine.py', 'scores.txt', 'scoresearch', 'screen.log', 'screen.txt', 'search', 'search.cpp', 'search2', 'search3', 'search3.cpp', 'shortlist.py', 'top.txt', 'toprank.txt', 'topscore.txt', 'topscore2.txt']`
- **Oracle Trajectory**: #1:FAIL(m=-0.0705), #2:PASS(m=0.0325), #3:PASS(m=0.0000), #4:PASS(m=0.0000)

### `ihm_002_elastodynamic_psv_oblique_metamaterial` · `tier3_metron_v2_agent`
- **Workspace Files Created**: `['exec_policy_opt.py', 'exec_tool_kernel.cpp', 'exec_tool_kernel.so', 'exec_tool_solver.py', 'neighborhood_candidates.json', 'optimization_candidates.json', 'oracle_calibration.json', 'oracle_records.json', 'screen_new_seeds.json', 'screen_seeds.json']`
- **Oracle Trajectory**: #1:FAIL(m=-2.5913), #2:FAIL(m=-0.9994), #3:PASS(m=0.0174), #4:PASS(m=0.0383), #5:PASS(m=0.0328)

### `ihm_003_nonlinear_bistable_snapthrough` · `tier1_bare_llm`
- **Workspace Files Created**: `[]`
- **Oracle Trajectory**: #1:FAIL(m=-1.2830), #2:FAIL(m=-1.0000), #3:FAIL(m=-1.0000), #4:FAIL(m=-0.2368), #5:FAIL(m=-0.4602), #6:FAIL(m=-1.0595), #7:FAIL(m=-1.2672), #8:FAIL(m=-0.0191), #9:PASS(m=0.0032), #10:FAIL(m=-0.0046)

### `ihm_003_nonlinear_bistable_snapthrough` · `tier2_coding_agent`
- **Workspace Files Created**: `[]`
- **Oracle Trajectory**: #1:FAIL(m=-0.5569), #2:FAIL(m=-0.9443), #3:FAIL(m=-0.4866), #4:FAIL(m=-1.3551), #5:FAIL(m=-0.8459), #6:FAIL(m=-10.0264), #7:FAIL(m=-0.7184), #8:FAIL(m=-1.2525), #9:FAIL(m=-0.6074), #10:FAIL(m=-1.6967)

### `ihm_003_nonlinear_bistable_snapthrough` · `tier3_metron_v2_agent`
- **Workspace Files Created**: `['center.json', 'exec_policy_opt.py', 'exec_tool_solver.py', 'proposal.json', 'residual_report.json', 't1_observations.json']`
- **Oracle Trajectory**: #1:FAIL(m=-2.6862), #2:FAIL(m=-0.3467), #3:FAIL(m=-1.0000), #4:FAIL(m=-1.3786), #5:FAIL(m=-0.9341), #6:FAIL(m=-0.3343), #7:FAIL(m=-0.7865)

