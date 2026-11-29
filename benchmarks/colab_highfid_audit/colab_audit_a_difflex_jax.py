"""Audit A: Cross-verify difflex_nm2024 designs in the official Nature Materials 2024 JAX DifFlexMM simulator.

Runs unmodified `external_refs/DifFlexMM` (`problems.quads_focusing.ForwardProblem`,
`difflexmm.geometry`, `difflexmm.energy`, `difflexmm.dynamics` with `jax.experimental.ode.odeint`
in 64-bit JAX) on:
  1. Initial 25 deg rotated-square lattice
  2. Paper nominal local-GD baseline
  3. Our winning Track S robust design

For each design, evaluates:
  - Nominal (use_contact=False, exact match to our Reference Oracle payload) at n_timepoints=1001 & 2001
  - Nominal with authors' default angle-based contact repulsion (use_contact=True, cutoff=5 deg)
  - All 6 Track S robustness perturbations (+/-5% uniform k, hetero +/-5% k, +/-1% hinge jitter, +/-5% amplitude)
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

# Put official unmodified DifFlexMM repository on sys.path
OFFICIAL_ROOT = Path("/content/audit_work/DifFlexMM")
if str(OFFICIAL_ROOT) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_ROOT))

from difflexmm.dynamics import setup_dynamic_solver  # noqa: E402
from difflexmm.energy import (  # noqa: E402
    build_contact_energy,
    build_strain_energy,
    combine_block_energies,
    ligament_energy,
)
from difflexmm.geometry import QuadGeometry, compute_inertia  # noqa: E402
from difflexmm.utils import (  # noqa: E402
    ContactParams,
    ControlParams,
    GeometricalParams,
    LigamentParams,
    MechanicalParams,
    SolutionData,
)


def _make_stiffness(val: Any) -> Any:
    if isinstance(val, list):
        return jnp.asarray(val, dtype=jnp.float64)
    return float(val)


def evaluate_official_difflex_jax(
    payload: dict[str, Any],
    *,
    n_timepoints: int = 1001,
    use_contact: bool = False,
    atol: float = 1e-9,
    rtol: float = 1e-9,
) -> dict[str, Any]:
    """Run one payload through unmodified official DifFlexMM JAX core (`difflexmm.*`).

    Reproduces `problems/quads_focusing.py:ForwardProblem.setup()` verbatim, using explicit
    `dtype=jnp.int64` on empty corner slices when `n_blocks_clamped_corner == 1` (JAX >=0.6
    rejects float64 indexers produced by `jnp.array([])` in `problems/quads_focusing.py`).
    Zero bytes of `difflexmm/` are modified.
    """
    t0 = time.perf_counter()

    n1 = int(payload["n1_blocks"])
    n2 = int(payload["n2_blocks"])
    n_blocks = n1 * n2
    spacing = float(payload["spacing"])
    bond_length = float(payload["bond_length"])
    density = float(payload["density"])
    damping_ratio = float(payload["damping_ratio"])
    n_exc = int(payload["n_excited_blocks"])
    input_shift = int(payload["input_shift"])
    loaded_side = str(payload["loaded_side"])
    nc = int(payload["n_blocks_clamped_corner"])

    k_stretch = _make_stiffness(payload["k_stretch"])
    k_shear = _make_stiffness(payload["k_shear"])
    k_rot = _make_stiffness(payload["k_rot"])

    k_shear_mean = float(np.mean(payload["k_shear"]))
    k_rot_mean = float(np.mean(payload["k_rot"]))
    if damping_ratio > 0.0:
        c_trans = damping_ratio * 2.0 * math.sqrt(0.36125 * density * (spacing ** 2) * k_shear_mean)
        c_rot = damping_ratio * 2.0 * math.sqrt(0.02175026 * density * (spacing ** 4) * k_rot_mean)
        damping = jnp.tile(jnp.array([c_trans, c_trans, c_rot], dtype=jnp.float64), (n_blocks, 1))
    else:
        damping = jnp.zeros((n_blocks, 3), dtype=jnp.float64)

    geometry = QuadGeometry(
        n1_blocks=n1,
        n2_blocks=n2,
        spacing=spacing,
        bond_length=bond_length,
    )
    block_centroids, centroid_node_vectors, bond_connectivity, reference_bond_vectors = (
        geometry.get_parametrization()
    )
    _bond_connectivity = bond_connectivity()
    _reference_bond_vectors = reference_bond_vectors()
    damped_blocks = jnp.arange(geometry.n_blocks, dtype=jnp.int64)

    if loaded_side == "left":
        j_ids = jnp.arange((n2 - n_exc) // 2 + input_shift, (n2 + n_exc) // 2 + input_shift, dtype=jnp.int64) * n1
        driven_pairs = jnp.stack([jnp.tile(j_ids, 3), jnp.array([0] * n_exc + [1] * n_exc + [2] * n_exc, dtype=jnp.int64)], axis=1)
    elif loaded_side == "right":
        j_ids = jnp.arange((n2 - n_exc) // 2 + input_shift, (n2 + n_exc) // 2 + input_shift, dtype=jnp.int64) * n1 + (n1 - 1)
        driven_pairs = jnp.stack([jnp.tile(j_ids, 3), jnp.array([0] * n_exc + [1] * n_exc + [2] * n_exc, dtype=jnp.int64)], axis=1)
    elif loaded_side == "bottom":
        i_ids = jnp.arange((n1 - n_exc) // 2 + input_shift, (n1 + n_exc) // 2 + input_shift, dtype=jnp.int64)
        driven_pairs = jnp.stack([jnp.tile(i_ids, 3), jnp.array([1] * n_exc + [0] * n_exc + [2] * n_exc, dtype=jnp.int64)], axis=1)
    elif loaded_side == "top":
        i_ids = jnp.arange((n1 - n_exc) // 2 + input_shift, (n1 + n_exc) // 2 + input_shift, dtype=jnp.int64) + n1 * (n2 - 1)
        driven_pairs = jnp.stack([jnp.tile(i_ids, 3), jnp.array([1] * n_exc + [0] * n_exc + [2] * n_exc, dtype=jnp.int64)], axis=1)
    else:
        raise ValueError(f"Unknown loaded_side: {loaded_side}")

    def _corner_pairs(blk_ids: list[int]) -> jnp.ndarray:
        arr = jnp.array(blk_ids, dtype=jnp.int64)
        m = len(blk_ids)
        return jnp.stack([jnp.tile(arr, 3), jnp.array([0] * m + [1] * m + [2] * m, dtype=jnp.int64)], axis=1)

    bl_ids = list(range(0, nc)) + [i * n1 for i in range(1, nc)]
    br_ids = list(range(n1 - nc, n1)) + [(i + 1) * n1 - 1 for i in range(1, nc)]
    tr_ids = list(range(n_blocks - nc, n_blocks)) + [n_blocks - i * n1 - 1 for i in range(1, nc)]
    tl_ids = list(range(n_blocks - n1, n_blocks - n1 + nc)) + [n_blocks - n1 - i * n1 for i in range(1, nc)]

    constrained_block_DOF_pairs = jnp.concatenate(
        [driven_pairs, _corner_pairs(bl_ids), _corner_pairs(br_ids), _corner_pairs(tr_ids), _corner_pairs(tl_ids)],
        axis=0,
    ).astype(jnp.int64)

    constrained_DOFs_loading_vector = jnp.zeros((len(constrained_block_DOF_pairs),), dtype=jnp.float64)
    constrained_DOFs_loading_vector = constrained_DOFs_loading_vector.at[:n_exc].set(1.0)

    def pulse(t, amplitude, loading_rate):
        return amplitude * jnp.where(
            (t > 0.0) & (t < loading_rate ** -1),
            (1.0 - jnp.cos(2.0 * jnp.pi * loading_rate * t)) / 2.0,
            0.0,
        )

    def constrained_DOFs_fn(t, amplitude, loading_rate, input_delay):
        return pulse(t - input_delay, amplitude, loading_rate) * constrained_DOFs_loading_vector

    strain_energy = build_strain_energy(
        bond_connectivity=_bond_connectivity,
        bond_energy_fn=ligament_energy,
    )
    contact_energy = build_contact_energy(bond_connectivity=_bond_connectivity)
    potential_energy = combine_block_energies(strain_energy, contact_energy) if use_contact else strain_energy

    solve_dynamics = setup_dynamic_solver(
        geometry=geometry,
        energy_fn=potential_energy,
        constrained_block_DOF_pairs=constrained_block_DOF_pairs,
        constrained_DOFs_fn=constrained_DOFs_fn,
        damped_blocks=damped_blocks,
        atol=float(atol),
        rtol=float(rtol),
    )

    timepoints = jnp.linspace(0.0, float(payload["simulation_time"]), int(n_timepoints), dtype=jnp.float64)
    state0 = jnp.zeros((2, geometry.n_blocks, 3), dtype=jnp.float64)
    amp_raw = float(payload["amplitude"])
    amplitude = amp_raw if loaded_side in ("left", "bottom") else -amp_raw

    h_shifts = jnp.asarray(payload["horizontal_shifts"], dtype=jnp.float64)
    v_shifts = jnp.asarray(payload["vertical_shifts"], dtype=jnp.float64)

    control_params = ControlParams(
        geometrical_params=GeometricalParams(
            block_centroids=block_centroids(h_shifts, v_shifts),
            centroid_node_vectors=centroid_node_vectors(h_shifts, v_shifts),
        ),
        mechanical_params=MechanicalParams(
            bond_params=LigamentParams(
                k_stretch=k_stretch,
                k_shear=k_shear,
                k_rot=k_rot,
                reference_vector=_reference_bond_vectors,
            ),
            density=density,
            damping=damping,
            contact_params=ContactParams(
                k_contact=float(payload.get("k_contact", 1.50)),
                min_angle=0.0 * math.pi / 180.0,
                cutoff_angle=5.0 * math.pi / 180.0,
            ),
        ),
        constraint_params=dict(
            amplitude=amplitude,
            loading_rate=float(payload["loading_rate"]),
            input_delay=float(payload["input_delay"]),
        ),
    )

    fields = solve_dynamics(state0=state0, timepoints=timepoints, control_params=control_params)
    sol = SolutionData(
        block_centroids=control_params.geometrical_params.block_centroids,
        centroid_node_vectors=control_params.geometrical_params.centroid_node_vectors,
        bond_connectivity=_bond_connectivity,
        timepoints=timepoints,
        fields=fields,
    )

    # Compute per-timepoint kinetic energy using official difflexmm.geometry.compute_inertia
    inertia = np.asarray(compute_inertia(sol.centroid_node_vectors, density), dtype=np.float64)
    vel = np.asarray(sol.fields[:, 1, :, :], dtype=np.float64)  # (T, n_blocks, 3)
    disp = np.asarray(sol.fields[:, 0, :, :], dtype=np.float64)
    t_arr = np.asarray(sol.timepoints, dtype=np.float64)

    ke_bt = 0.5 * np.sum(inertia[None, :, :] * (vel ** 2), axis=-1)  # (T, n_blocks)

    ts = payload["target_size"]
    tsh = payload["target_shift"]
    i_start = (n1 - int(ts[0])) // 2 + int(tsh[0])
    j_start = (n2 - int(ts[1])) // 2 + int(tsh[1])
    target_blocks = np.array(
        [
            j * n1 + i
            for i in range(i_start, i_start + int(ts[0]))
            for j in range(j_start, j_start + int(ts[1]))
        ],
        dtype=np.int64,
    )
    target_mask = np.zeros(n_blocks, dtype=bool)
    target_mask[target_blocks] = True
    nontarget_mask = ~target_mask

    ke_target_t = np.sum(ke_bt[:, target_mask], axis=1)
    ke_nontarget_t = np.sum(ke_bt[:, nontarget_mask], axis=1)

    sim_time = float(payload["simulation_time"])
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    ke_target_int_trapz = float(trapz_fn(ke_target_t, t_arr))
    ke_nontarget_int_trapz = float(trapz_fn(ke_nontarget_t, t_arr))
    focusing_obj_trapz = ke_target_int_trapz / sim_time
    target_ratio_trapz = ke_target_int_trapz / max(ke_nontarget_int_trapz, 1e-18)

    # Also compute exact authors' notebook Cell 5 & Cell 6 discrete sum metrics
    dt_sample = float(t_arr[1] - t_arr[0])
    ke_target_int_cell6 = float(np.sum(ke_target_t) * dt_sample)
    ke_target_mean_cell5 = float(np.sum(ke_target_t) / len(t_arr))

    # Max block displacement & rotation for physical sanity
    max_abs_disp = float(np.max(np.abs(disp[:, :, :2])))
    max_abs_rot_deg = float(math.degrees(float(np.max(np.abs(disp[:, :, 2])))))

    elapsed = time.perf_counter() - t0
    return {
        "focusing_objective": focusing_obj_trapz,
        "target_energy_integrated": ke_target_int_trapz,
        "target_energy_ratio": target_ratio_trapz,
        "authors_cell5_mean_ke_mJ": ke_target_mean_cell5,
        "authors_cell6_int_ke_mJs": ke_target_int_cell6,
        "max_abs_disp_mm": max_abs_disp,
        "max_abs_rot_deg": max_abs_rot_deg,
        "n_timepoints": int(n_timepoints),
        "use_contact": bool(use_contact),
        "atol": float(atol),
        "rtol": float(rtol),
        "wall_sec": elapsed,
    }


def main() -> None:
    bundle_path = Path("/content/audit_work/candidates/difflex_audit_bundle.json")
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))

    results: dict[str, Any] = {
        "environment": {
            "jax_version": jax.__version__,
            "jax_devices": [str(d) for d in jax.devices()],
            "jax_x64_enabled": bool(jax.config.jax_enable_x64),
            "numpy_version": np.__version__,
        },
        "designs": {},
    }

    print(
        f"[Audit A] JAX {jax.__version__}, devices={results['environment']['jax_devices']}, "
        f"x64={results['environment']['jax_x64_enabled']}"
    )

    for design_key in ("initial_25deg", "paper_nominal_gd", "track_s_winner"):
        item = bundle[design_key]
        payload = item["canonical_payload"]
        ref_nom = item["numpy_reference_nominal"]

        print(f"\n=== Evaluating official JAX DifFlexMM: {design_key} ===")
        jax_nom_1001 = evaluate_official_difflex_jax(payload, n_timepoints=1001, use_contact=False)
        jax_nom_2001 = evaluate_official_difflex_jax(payload, n_timepoints=2001, use_contact=False)
        jax_nom_contact = evaluate_official_difflex_jax(payload, n_timepoints=1001, use_contact=True)

        rel_diff_nom = abs(ref_nom["focusing_objective"] - jax_nom_2001["focusing_objective"]) / max(
            abs(jax_nom_2001["focusing_objective"]), 1e-12
        )
        rel_diff_ratio = abs(ref_nom["target_energy_ratio"] - jax_nom_2001["target_energy_ratio"]) / max(
            abs(jax_nom_2001["target_energy_ratio"]), 1e-12
        )
        time_conv_rel = abs(jax_nom_1001["focusing_objective"] - jax_nom_2001["focusing_objective"]) / max(
            abs(jax_nom_2001["focusing_objective"]), 1e-12
        )
        contact_rel = abs(jax_nom_contact["focusing_objective"] - jax_nom_1001["focusing_objective"]) / max(
            abs(jax_nom_1001["focusing_objective"]), 1e-12
        )

        print(
            f"  Nominal (no contact, 2001 pts): JAX={jax_nom_2001['focusing_objective']:.8f} mJ, "
            f"NumPy={ref_nom['focusing_objective']:.8f} mJ, rel_diff={rel_diff_nom:.3e}"
        )
        print(
            f"  Ratio: JAX={jax_nom_2001['target_energy_ratio']:.6f}, "
            f"NumPy={ref_nom['target_energy_ratio']:.6f}, rel_diff={rel_diff_ratio:.3e}"
        )
        print(
            f"  Contact check (use_contact=True): JAX={jax_nom_contact['focusing_objective']:.8f} mJ "
            f"(rel_diff vs no-contact={contact_rel:.3e})"
        )

        pert_results = []
        max_pert_rel_diff = 0.0
        for p_item in item["perturbations"]:
            pname = p_item["name"]
            p_ref = p_item["numpy_reference_metrics"]
            p_jax = evaluate_official_difflex_jax(
                p_item["canonical_payload"], n_timepoints=1001, use_contact=False
            )
            p_rel = abs(p_ref["focusing_objective"] - p_jax["focusing_objective"]) / max(
                abs(p_jax["focusing_objective"]), 1e-12
            )
            max_pert_rel_diff = max(max_pert_rel_diff, p_rel)
            pert_results.append(
                {
                    "name": pname,
                    "candidate_digest": p_item["candidate_digest"],
                    "jax_official": p_jax,
                    "numpy_reference": p_ref,
                    "rel_diff_focusing": p_rel,
                    "abs_diff_focusing": p_ref["focusing_objective"] - p_jax["focusing_objective"],
                }
            )
            print(
                f"    [{pname:20s}] JAX={p_jax['focusing_objective']:.6f}, "
                f"NumPy={p_ref['focusing_objective']:.6f}, rel_diff={p_rel:.3e}"
            )

        jax_wc = min(p["jax_official"]["focusing_objective"] for p in pert_results)
        jax_wc_name = min(pert_results, key=lambda p: p["jax_official"]["focusing_objective"])["name"]
        numpy_wc = item["numpy_reference_worst_case_focusing"]
        wc_rel_diff = abs(numpy_wc - jax_wc) / max(abs(jax_wc), 1e-12)

        results["designs"][design_key] = {
            "candidate_digest": item["candidate_digest"],
            "descriptors": item["descriptors"],
            "jax_nominal_1001": jax_nom_1001,
            "jax_nominal_2001": jax_nom_2001,
            "jax_nominal_with_contact": jax_nom_contact,
            "numpy_reference_nominal": ref_nom,
            "nominal_focusing_rel_diff_numpy_vs_jax": rel_diff_nom,
            "nominal_ratio_rel_diff_numpy_vs_jax": rel_diff_ratio,
            "jax_time_sampling_rel_diff_1001_vs_2001": time_conv_rel,
            "jax_contact_effect_rel_diff": contact_rel,
            "jax_worst_case_focusing": jax_wc,
            "jax_worst_case_variant": jax_wc_name,
            "numpy_worst_case_focusing": numpy_wc,
            "worst_case_rel_diff_numpy_vs_jax": wc_rel_diff,
            "max_perturbation_rel_diff_numpy_vs_jax": max_pert_rel_diff,
            "perturbations": pert_results,
        }

    # Head-to-head comparison inside official JAX DifFlexMM
    gd = results["designs"]["paper_nominal_gd"]
    win = results["designs"]["track_s_winner"]
    init = results["designs"]["initial_25deg"]

    nom_gain = win["jax_nominal_2001"]["focusing_objective"] - gd["jax_nominal_2001"]["focusing_objective"]
    nom_gain_pct = 100.0 * nom_gain / gd["jax_nominal_2001"]["focusing_objective"]
    wc_gain = win["jax_worst_case_focusing"] - gd["jax_worst_case_focusing"]
    wc_gain_pct = 100.0 * wc_gain / gd["jax_worst_case_focusing"]
    contact_gain = (
        win["jax_nominal_with_contact"]["focusing_objective"]
        - gd["jax_nominal_with_contact"]["focusing_objective"]
    )
    ratio_gain = (
        win["jax_nominal_2001"]["target_energy_ratio"]
        - gd["jax_nominal_2001"]["target_energy_ratio"]
    )

    all_rel_diffs = []
    for dk, dv in results["designs"].items():
        all_rel_diffs.append(dv["nominal_focusing_rel_diff_numpy_vs_jax"])
        for p in dv["perturbations"]:
            all_rel_diffs.append(p["rel_diff_focusing"])

    results["verdict"] = {
        "max_rel_discrepancy_numpy_vs_official_jax_across_all_21_evals": float(max(all_rel_diffs)),
        "mean_rel_discrepancy_numpy_vs_official_jax_across_all_21_evals": float(np.mean(all_rel_diffs)),
        "track_s_beats_nominal_gd_in_official_jax_nominal": bool(nom_gain > 0.0),
        "track_s_beats_nominal_gd_in_official_jax_worst_case": bool(wc_gain > 0.0),
        "track_s_beats_nominal_gd_in_official_jax_with_contact": bool(contact_gain > 0.0),
        "track_s_beats_nominal_gd_in_official_jax_target_ratio": bool(ratio_gain > 0.0),
        "jax_nominal_gain_mJ": float(nom_gain),
        "jax_nominal_gain_pct": float(nom_gain_pct),
        "jax_worst_case_gain_mJ": float(wc_gain),
        "jax_worst_case_gain_pct": float(wc_gain_pct),
        "jax_with_contact_gain_mJ": float(contact_gain),
        "jax_target_ratio_gain": float(ratio_gain),
        "jax_gain_over_initial_25deg_nominal_factor": float(
            win["jax_nominal_2001"]["focusing_objective"]
            / init["jax_nominal_2001"]["focusing_objective"]
        ),
    }

    out_path = Path("/content/audit_work/audit_a_difflex_jax_results.json")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== AUDIT A SUMMARY ===")
    print(json.dumps(results["verdict"], indent=2))


if __name__ == "__main__":
    main()
