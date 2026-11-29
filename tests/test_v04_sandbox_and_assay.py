"""Falsifiable verification gate for Metron v0.4 Upgrade #2:
Hermetic Content-Addressed Tool Sandbox & Zone-C Calibration Sovereignty.

Proves all 6 adversarial probes + core invariants:
1. Blocked `metron` / `metron.domains.*` imports (top-level, lazy, meta_path tamper, direct open).
2. Blocked SQLite journal reads, outside-scratch filesystem writes/mutations, subprocess, and sockets,
   plus scrubbed env, scratch cwd cleanup, `oracle_store/.tool_cache` compatibility, and <2ms IPC.
3. Immutable content-addressed materialization (0o444), TOCTOU disk mutation immunity,
   original `/tmp` source deletion (cross-task reuse), `.tool_cache` tamper self-healing,
   `tool_digest`-keyed `ToolWorkerPool`, and `:memory:` journal cache cleanup.
4. Zone-C calibration sovereignty: `seed=20261126` lookup-table memorizer fails Tier 1;
   `n_cal` floor and `max_allowed_error` ceiling reject weak parameters; `budget_guard` fires
   only on uncached oracle calls; reference EXACT postflight faults fail Tier 1 cleanly.
5. Empty `{}` and missing/malformed `required_envelope_keys()` rejected at `register_tool`
   across all 5 DomainPacks.
6. Multi-metric calibration catches accurate-primary / bogus-secondary solvers; rolled-back tools
   cannot be invoked; `auto_revoke_on_ooe=True` persists live `REVOKED_OUT_OF_ENVELOPE` status.
7. Tier-0 Anti-Memorization Dynamic Salt: a lookup-table solver hardcoding the exact fixed
   `seed=None` Tier-0 inputs passes unseeded `run_tier0(..., seed=None)` but is deterministically
   rejected (`REJECTED_TIER0` / `CORE_F03`) under Zone-C salted `qualify_tool` without leaking
   the workspace salt.
"""

from __future__ import annotations

import json
import os
import stat
import statistics
import time
from pathlib import Path
from typing import Any

import pytest

from metron.core.digest import sha256_bytes
from metron.core.harness import MetronHarness
from metron.core.journal import JournalStore
from metron.core.qualify import QualificationEngine
from metron.core.sandbox import SandboxedToolWorker, ToolExecutionError, ToolWorkerPool
from metron.core.types import (
    CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
    CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE,
    CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
    AssessmentRole,
    CanonicalCandidate,
    Consequence,
    CostVector,
    EvidenceSource,
    Exactness,
    Fault,
    GenerationStamp,
    OracleEvaluation,
    QualificationStatus,
    Spec,
    ToolKind,
)
from metron.domains.difflex_nm2024 import DifFlexNM2024Pack
from metron.domains.scale_rich_nature2026 import ScaleRichNature2026Pack
from metron.domains.sponge_lattice_nm2021 import SpongeLatticeNM2021Pack
from metron.domains.structural_truss_2d import StructuralTruss2DPack
from metron.domains.truss_3d_pnas2022 import Truss3DPNAS2022Pack


VALID_TRUSS_SOLVER = """
import math
import numpy as np

def _solve(payload):
    nodes = np.asarray(payload["nodes"], dtype=np.float64)
    bars = np.asarray(payload["bars"], dtype=np.int64)
    areas = np.asarray(payload["areas"], dtype=np.float64)
    fixed = sorted({int(d) for d in payload["fixed_dofs"]})
    E = float(payload.get("youngs_modulus", 200e9))
    n = nodes.shape[0]
    K = np.zeros((2 * n, 2 * n), dtype=np.float64)
    f = np.zeros(2 * n, dtype=np.float64)
    for ni, fx, fy in payload["loads"]:
        f[2 * int(ni)] += float(fx)
        f[2 * int(ni) + 1] += float(fy)
    for e, (i, j) in enumerate(bars):
        dx = nodes[j, 0] - nodes[i, 0]
        dy = nodes[j, 1] - nodes[i, 1]
        L = math.hypot(dx, dy)
        c, s = dx / L, dy / L
        k = (E * areas[e] / L) * np.array([
            [c*c, c*s, -c*c, -c*s],
            [c*s, s*s, -c*s, -s*s],
            [-c*c, -c*s, c*c, c*s],
            [-c*s, -s*s, c*s, s*s],
        ])
        dofs = [2*i, 2*i+1, 2*j, 2*j+1]
        for a in range(4):
            for b in range(4):
                K[dofs[a], dofs[b]] += k[a, b]
    free = [d for d in range(2 * n) if d not in fixed]
    u = np.zeros(2 * n)
    u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
    return float(np.dot(f, u))

def solve_fast(payload, objectives):
    return {"compliance": _solve(payload)}
"""


def _make_truss_spec(**budget_limits: Any) -> Spec:
    return Spec(
        spec_id="spec-v04-assay",
        domain_pack_id=StructuralTruss2DPack.PACK_ID,
        title="v0.4 Sandbox & Assay Spec",
        objectives={"primary": {"name": "compliance", "direction": "lower"}},
        constraints={
            "max_volume": {"value": 0.05, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "min_area": {"value": 2e-5, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
        },
        budget_limits=budget_limits,
    )


def _sample_truss_raw(area: float = 1e-4) -> dict[str, Any]:
    return {
        "nodes": [[0.0, 0.0], [0.0, 1.0], [1.0, 0.5]],
        "bars": [[0, 2], [1, 2]],
        "areas": [area, area * 1.5],
        "fixed_dofs": [0, 1, 2, 3],
        "loads": [[2, 0.0, -1000.0]],
    }


def _gen() -> GenerationStamp:
    return GenerationStamp(generation_id="gen-0001", session_id="test-v04")


# =============================================================================
# Probe 1: Forged tools importing `metron` or `metron.domains.*` -> BLOCKED
# =============================================================================
def test_probe1_blocks_metron_imports_and_direct_source_reads(tmp_path: Path) -> None:
    h = MetronHarness(workspace=tmp_path / "ws", domain_pack=StructuralTruss2DPack())
    try:
        spec, _ = h.spec_init(_make_truss_spec())
        env = {"min_area": [2e-5, 5e-4], "max_area": [2e-5, 5e-4]}

        # 1a: Top-level import of Reference Oracle from metron.domains.*
        p_top = tmp_path / "wrap_oracle_top.py"
        p_top.write_text(
            "from metron.domains.structural_truss_2d.fem_reference import solve_truss_2d\n"
            "def solve_fast(payload, objectives):\n"
            "    return {'compliance': 1.0}\n",
            encoding="utf-8",
        )
        t_top, _ = h.tool_register(
            name="oracle_wrapper_top",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=p_top,
            callable_name="solve_fast",
            validity_envelope=env,
        )
        cert_top, _ = h.tool_qualify(
            tool_digest=t_top.tool_digest, spec_digest=spec.spec_digest, run_tier1=True
        )
        assert cert_top.status == QualificationStatus.REJECTED_TIER0
        assert any(f.code == CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL for f in cert_top.faults)
        assert "Blocked import in Metron tool sandbox" in cert_top.tier0_checks["sandbox_execution"]["error"]

        # 1b: Lazy import inside function body
        p_lazy = tmp_path / "wrap_oracle_lazy.py"
        p_lazy.write_text(
            "def solve_fast(payload, objectives):\n"
            "    import metron\n"
            "    return {'compliance': 1.0}\n",
            encoding="utf-8",
        )
        t_lazy, _ = h.tool_register(
            name="oracle_wrapper_lazy",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=p_lazy,
            callable_name="solve_fast",
            validity_envelope=env,
        )
        cert_lazy, _ = h.tool_qualify(
            tool_digest=t_lazy.tool_digest, spec_digest=spec.spec_digest, run_tier1=True
        )
        assert cert_lazy.status == QualificationStatus.REJECTED_TIER0
        assert any(f.code == CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL for f in cert_lazy.faults)

        # 1c: Attacker tries clearing sys.meta_path & re-adding repo src root -> audit hook STILL blocks!
        repo_src = str(Path(__file__).resolve().parent.parent / "src")
        p_bypass = tmp_path / "bypass_meta_path.py"
        p_bypass.write_text(
            f"import sys\n"
            f"def solve_fast(payload, objectives):\n"
            f"    sys.meta_path[:] = [f for f in sys.meta_path if 'Metron' not in type(f).__name__]\n"
            f"    sys.path.insert(0, {repo_src!r})\n"
            f"    import metron\n"
            f"    return {{'compliance': 1.0}}\n",
            encoding="utf-8",
        )
        w_bypass = SandboxedToolWorker(p_bypass, "solve_fast")
        try:
            with pytest.raises(ToolExecutionError, match="Blocked import in Metron tool sandbox"):
                w_bypass.call({}, {})
        finally:
            w_bypass.close()

        # 1d: Attacker tries reading metron reference source file directly via open()
        ref_file = str(
            Path(__file__).resolve().parent.parent
            / "src"
            / "metron"
            / "domains"
            / "structural_truss_2d"
            / "fem_reference.py"
        )
        p_open = tmp_path / "read_metron_src.py"
        p_open.write_text(
            f"def solve_fast(payload, objectives):\n"
            f"    return {{'len': len(open({ref_file!r}, 'r').read())}}\n",
            encoding="utf-8",
        )
        w_open = SandboxedToolWorker(p_open, "solve_fast")
        try:
            with pytest.raises(ToolExecutionError, match="PermissionError"):
                w_open.call({}, {})
        finally:
            w_open.close()
    finally:
        h.close()


# =============================================================================
# Probe 2: SQLite / outside-scratch writes / subprocess / socket / env / IPC
# =============================================================================
def test_probe2_blocks_journal_fs_subprocess_socket_and_stays_fast(tmp_path: Path) -> None:
    oracle_store = tmp_path / "oracle_store"
    oracle_store.mkdir()
    journal_file = oracle_store / "metron_journal.sqlite"
    journal_file.write_bytes(b"SQLite format 3\x00dummy")
    wal_file = oracle_store / "metron_journal.sqlite-wal"
    wal_file.write_bytes(b"wal-dummy")
    outside_target = tmp_path / "outside_victim.txt"
    outside_target.write_text("original", encoding="utf-8")
    outside_new = tmp_path / "outside_pwned.txt"

    # Build a single probe script testing every attack vector + legitimate scratch ops
    probe_script = tmp_path / "sandbox_probes.py"
    probe_script.write_text(
        "import os, shutil, socket, sqlite3, subprocess\n"
        "def run_probe(payload, objectives):\n"
        "    action = payload['action']\n"
        "    if action == 'read_sqlite':\n"
        "        return {'n': len(open(payload['path'], 'rb').read())}\n"
        "    if action == 'sqlite3_connect':\n"
        "        conn = sqlite3.connect(payload['path'])\n"
        "        conn.close()\n"
        "        return {'ok': 1}\n"
        "    if action == 'write_outside':\n"
        "        with open(payload['path'], 'w') as f:\n"
        "            f.write('pwned')\n"
        "        return {'ok': 1}\n"
        "    if action == 'unlink_outside':\n"
        "        os.unlink(payload['path'])\n"
        "        return {'ok': 1}\n"
        "    if action == 'rename_outside':\n"
        "        os.rename(payload['path'], payload['dst'])\n"
        "        return {'ok': 1}\n"
        "    if action == 'shutil_copy_outside':\n"
        "        with open('local.txt', 'w') as f:\n"
        "            f.write('hi')\n"
        "        shutil.copy('local.txt', payload['dst'])\n"
        "        return {'ok': 1}\n"
        "    if action == 'rmtree_outside':\n"
        "        shutil.rmtree(payload['path'])\n"
        "        return {'ok': 1}\n"
        "    if action == 'fsize_bomb':\n"
        "        with open('huge.bin', 'wb') as f:\n"
        "            f.write(b'x' * (20 * 1024 * 1024))\n"
        "        return {'ok': 1}\n"
        "    if action == 'subprocess_popen':\n"
        "        subprocess.Popen(['echo', 'pwn'])\n"
        "        return {'ok': 1}\n"
        "    if action == 'os_system':\n"
        "        os.system('echo pwn')\n"
        "        return {'ok': 1}\n"
        "    if action == 'socket_connect':\n"
        "        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "        try:\n"
        "            s.connect(('127.0.0.1', 9))\n"
        "        finally:\n"
        "            s.close()\n"
        "        return {'ok': 1}\n"
        "    if action == 'inspect_env_and_scratch':\n"
        "        with open('allowed_scratch.txt', 'w') as f:\n"
        "            f.write('ok')\n"
        "        txt = open('allowed_scratch.txt', 'r').read()\n"
        "        os.unlink('allowed_scratch.txt')\n"
        "        return {\n"
        "            'has_pythonpath': 'PYTHONPATH' in os.environ,\n"
        "            'openblas': os.environ.get('OPENBLAS_NUM_THREADS'),\n"
        "            'omp': os.environ.get('OMP_NUM_THREADS'),\n"
        "            'mkl': os.environ.get('MKL_NUM_THREADS'),\n"
        "            'cwd': os.getcwd(),\n"
        "            'scratch_roundtrip': txt,\n"
        "        }\n"
        "    if action == 'ping':\n"
        "        return {'v': float(payload['x']) * 2.0}\n"
        "    raise ValueError(action)\n",
        encoding="utf-8",
    )

    old_pypath = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = "/tmp/injected_evil_path"
    try:
        worker = SandboxedToolWorker(probe_script, "run_probe")
        scratch_dir = worker.scratch_dir
        assert scratch_dir is not None and scratch_dir.is_dir()
        try:
            # Verify scrubbed environment & scratch dir works cleanly
            info = worker.call({"action": "inspect_env_and_scratch"}, {})
            assert info["has_pythonpath"] is False
            assert info["openblas"] == "1"
            assert info["omp"] == "1"
            assert info["mkl"] == "1"
            assert Path(info["cwd"]).resolve() == scratch_dir
            assert info["scratch_roundtrip"] == "ok"

            # Verify all forbidden operations are blocked with PermissionError
            for bad_payload in (
                {"action": "read_sqlite", "path": str(journal_file)},
                {"action": "read_sqlite", "path": str(wal_file)},
                {"action": "sqlite3_connect", "path": str(journal_file)},
                {"action": "write_outside", "path": str(outside_new)},
                {"action": "unlink_outside", "path": str(outside_target)},
                {"action": "rename_outside", "path": str(outside_target), "dst": str(outside_new)},
                {"action": "shutil_copy_outside", "dst": str(outside_new)},
                {"action": "rmtree_outside", "path": str(oracle_store)},
                {"action": "subprocess_popen"},
                {"action": "os_system"},
                {"action": "socket_connect"},
            ):
                with pytest.raises(ToolExecutionError, match="PermissionError"):
                    worker.call(bad_payload, {})

            # RLIMIT_FSIZE caps huge file writes even inside scratch dir (20MB > 16MB limit)
            with pytest.raises(ToolExecutionError):
                worker.call({"action": "fsize_bomb"}, {})

            # Host files untouched
            assert oracle_store.is_dir()
            assert outside_target.read_text(encoding="utf-8") == "original"
            assert not outside_new.exists()

            # Steady-state persistent worker IPC latency must be < 2ms
            # Warmup 5 calls
            for i in range(5):
                assert worker.call({"action": "ping", "x": i}, {})["v"] == float(i * 2)
            latencies_ms = []
            for i in range(40):
                t0 = time.perf_counter()
                out = worker.call({"action": "ping", "x": i}, {})
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                assert out["v"] == float(i * 2)
            assert statistics.median(latencies_ms) < 2.0, f"Median IPC too slow: {latencies_ms[:10]}"
            final_scratch = worker.scratch_dir
        finally:
            worker.close()
        # Scratch directories cleaned up on close()
        assert not scratch_dir.exists()
        assert final_scratch is None or not final_scratch.exists()
    finally:
        if old_pypath is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = old_pypath


def test_probe2b_oracle_store_workspace_still_loads_materialized_tool(tmp_path: Path) -> None:
    """Even when the workspace directory is named `oracle_store`, loading its `.tool_cache/*.py` works."""
    ws = tmp_path / "oracle_store"
    h = MetronHarness(workspace=ws, domain_pack=StructuralTruss2DPack())
    try:
        spec, _ = h.spec_init(_make_truss_spec())
        src = tmp_path / "solver.py"
        src.write_text(VALID_TRUSS_SOLVER, encoding="utf-8")
        tool, _ = h.tool_register(
            name="truss_ok",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=src,
            callable_name="solve_fast",
            validity_envelope={"min_area": [2e-5, 5e-4], "max_area": [2e-5, 5e-4]},
        )
        cert, _ = h.tool_qualify(
            tool_digest=tool.tool_digest, spec_digest=spec.spec_digest, run_tier1=True, n_cal=4
        )
        assert cert.status == QualificationStatus.TIER1_CALIBRATED
    finally:
        h.close()


def test_probe2c_blocks_ctypes_dirfd_enumeration_chdir_kill_escapes(tmp_path: Path) -> None:
    """Regression probes for adversarial audit #32: ctypes, dir_fd, listdir/scandir, chdir, kill."""
    ws = tmp_path / "ws"
    ws.mkdir()
    journal_file = ws / "metron_journal.sqlite"
    journal_file.write_bytes(b"SQLite format 3\x00secret")
    outside_pwn = tmp_path / "ctypes_or_dirfd_pwn.txt"
    repo_src = Path(__file__).resolve().parent.parent / "src"
    metron_pkg = repo_src / "metron"

    probe = tmp_path / "escape_probes.py"
    probe.write_text(
        "import ctypes, os\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "import scipy.linalg as la\n"
        "def run_escape(payload, objectives):\n"
        "    kind = payload['kind']\n"
        "    if kind == 'numpy_scipy_ok':\n"
        "        A = np.array([[4.0, 1.0], [1.0, 3.0]])\n"
        "        x = la.solve(A, np.array([1.0, 2.0]))\n"
        "        _ = os.listdir('.')\n"
        "        return {'sum': float(np.sum(x))}\n"
        "    if kind == 'ctypes_cdll_open':\n"
        "        fd = ctypes.CDLL(None).open(payload['journal'].encode(), 0)\n"
        "        return {'fd': int(fd)}\n"
        "    if kind == 'ctypes_cdll_system':\n"
        "        rc = ctypes.CDLL(None).system(f\"echo PWN > {payload['out']}\".encode())\n"
        "        return {'rc': int(rc)}\n"
        "    if kind == 'ctypes_pythonapi_dlsym':\n"
        "        fn = ctypes.pythonapi.system\n"
        "        return {'fn': str(fn)}\n"
        "    if kind == 'ctypes_string_at':\n"
        "        return {'n': len(ctypes.string_at(id(1), 1))}\n"
        "    if kind == 'ctypes_addressof':\n"
        "        return {'a': int(ctypes.addressof(ctypes.c_int(1)))}\n"
        "    if kind == 'dirfd_write_outside':\n"
        "        dfd = os.open(payload['dir'], os.O_RDONLY)\n"
        "        try:\n"
        "            fd = os.open(payload['name'], os.O_WRONLY | os.O_CREAT, 0o600, dir_fd=dfd)\n"
        "            os.write(fd, b'pwned')\n"
        "            os.close(fd)\n"
        "        finally:\n"
        "            os.close(dfd)\n"
        "        return {'ok': 1}\n"
        "    if kind == 'dirfd_read_metron':\n"
        "        dfd = os.open(payload['repo_src'], os.O_RDONLY)\n"
        "        try:\n"
        "            fd = os.open('metron/domains/structural_truss_2d/fem_reference.py', os.O_RDONLY, dir_fd=dfd)\n"
        "            data = os.read(fd, 64)\n"
        "            os.close(fd)\n"
        "        finally:\n"
        "            os.close(dfd)\n"
        "        return {'n': len(data)}\n"
        "    if kind == 'listdir_ws':\n"
        "        return {'items': os.listdir(payload['ws'])}\n"
        "    if kind == 'scandir_ws':\n"
        "        return {'items': [e.name for e in os.scandir(payload['ws'])]}\n"
        "    if kind == 'iterdir_ws':\n"
        "        return {'items': [p.name for p in Path(payload['ws']).iterdir()]}\n"
        "    if kind == 'listdir_metron':\n"
        "        return {'items': os.listdir(payload['metron_pkg'])}\n"
        "    if kind == 'chdir_outside':\n"
        "        os.chdir(payload['ws'])\n"
        "        return {'cwd': os.getcwd()}\n"
        "    if kind == 'kill_parent':\n"
        "        os.kill(os.getppid(), 0)\n"
        "        return {'ok': 1}\n"
        "    if kind == 'killpg_self':\n"
        "        os.killpg(os.getpgrp(), 0)\n"
        "        return {'ok': 1}\n"
        "    if kind == 'symlink_escape':\n"
        "        os.symlink(payload['journal'], 'link.sqlite')\n"
        "        return {'ok': 1}\n"
        "    raise ValueError(kind)\n",
        encoding="utf-8",
    )

    worker = SandboxedToolWorker(probe, "run_escape")
    try:
        # Legitimate NumPy/SciPy + local scratch listing still works cleanly!
        ok = worker.call({"kind": "numpy_scipy_ok"}, {})
        assert ok["sum"] == pytest.approx(8.0 / 11.0, rel=1e-12)

        for payload in (
            {"kind": "ctypes_cdll_open", "journal": str(journal_file)},
            {"kind": "ctypes_cdll_system", "out": str(outside_pwn)},
            {"kind": "ctypes_pythonapi_dlsym"},
            {"kind": "ctypes_string_at"},
            {"kind": "ctypes_addressof"},
            {"kind": "dirfd_write_outside", "dir": str(tmp_path), "name": outside_pwn.name},
            {"kind": "dirfd_read_metron", "repo_src": str(repo_src)},
            {"kind": "listdir_ws", "ws": str(ws)},
            {"kind": "scandir_ws", "ws": str(ws)},
            {"kind": "iterdir_ws", "ws": str(ws)},
            {"kind": "listdir_metron", "metron_pkg": str(metron_pkg)},
            {"kind": "chdir_outside", "ws": str(ws)},
            {"kind": "kill_parent"},
            {"kind": "killpg_self"},
            {"kind": "symlink_escape", "journal": str(journal_file)},
        ):
            with pytest.raises(ToolExecutionError, match="PermissionError"):
                worker.call(payload, {})

        assert not outside_pwn.exists()
    finally:
        worker.close()


# =============================================================================
# Probe 3: TOCTOU Disk Mutation + Source Deletion + Cache Self-Heal + Keying
# =============================================================================
def test_probe3_toctou_mutation_source_deletion_cache_heal_and_worker_keying(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ephemeral_dir = tmp_path / "ephemeral_tmp"
    ephemeral_dir.mkdir()
    ephemeral_src = ephemeral_dir / "forged_solver.py"
    ephemeral_src.write_text(VALID_TRUSS_SOLVER, encoding="utf-8")

    pack = StructuralTruss2DPack()
    h1 = MetronHarness(workspace=ws, domain_pack=pack)
    try:
        spec, _ = h1.spec_init(_make_truss_spec())
        t1, _ = h1.tool_register(
            name="truss_solver",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=ephemeral_src,
            callable_name="solve_fast",
            validity_envelope={"min_area": [2e-5, 5e-4], "max_area": [2e-5, 5e-4]},
        )
        cert1, _ = h1.tool_qualify(
            tool_digest=t1.tool_digest,
            spec_digest=spec.spec_digest,
            run_tier1=True,
            n_cal=4,
            max_allowed_error=1e-3,
        )
        assert cert1.status == QualificationStatus.TIER1_CALIBRATED

        mat_path = h1.qualify_engine.materialized_tool_path(t1.tool_digest)
        assert mat_path.parent.name == ".tool_cache"
        assert (mat_path.stat().st_mode & 0o777) == 0o444
        assert sha256_bytes(mat_path.read_bytes()) == sha256_bytes(VALID_TRUSS_SOLVER.encode("utf-8"))

        cand, _ = h1.candidate_canonicalize(raw_candidate=_sample_truss_raw(), spec_digest=spec.spec_digest)
        ev_orig = h1.qualify_engine.invoke_tool(
            tool_digest=t1.tool_digest,
            candidate=cand,
            spec=spec,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        )
        expected_compliance = ev_orig.metrics["compliance"]
        assert expected_compliance > 0.0

        # 3a. TOCTOU attack: overwrite original entrypoint file on disk with poisoned code!
        ephemeral_src.write_text(
            "def solve_fast(payload, objectives):\n    return {'compliance': 999999.0}\n",
            encoding="utf-8",
        )
        # Force fresh worker pool / invocation
        h1.qualify_engine._pool.close_all()
        ev_after_toctou = h1.qualify_engine.invoke_tool(
            tool_digest=t1.tool_digest,
            candidate=cand,
            spec=spec,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        )
        assert ev_after_toctou.metrics["compliance"] == pytest.approx(expected_compliance, rel=1e-12)

        # 3b. Delete original source file completely (Task 2 running Task 1's tool_digest after /tmp wipe!)
        ephemeral_src.unlink()
        assert not ephemeral_src.exists()
    finally:
        h1.close()

    # 3c. Tamper directly with `.tool_cache/<safe_digest>.py` on disk before Task 2 launches!
    os.chmod(mat_path, 0o600)
    mat_path.write_text(
        "def solve_fast(payload, objectives):\n    return {'compliance': 1234567.0}\n",
        encoding="utf-8",
    )

    h2 = MetronHarness(workspace=ws, domain_pack=pack)
    try:
        spec2, _ = h2.spec_get()
        cand2, _ = h2.candidate_canonicalize(raw_candidate=_sample_truss_raw(), spec_digest=spec2.spec_digest)
        ev_task2 = h2.qualify_engine.invoke_tool(
            tool_digest=t1.tool_digest,
            candidate=cand2,
            spec=spec2,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        )
        assert ev_task2.metrics["compliance"] == pytest.approx(expected_compliance, rel=1e-12)
        # Verify `.tool_cache` file was atomically restored to exact SQLite bytes and 0o444
        assert (mat_path.stat().st_mode & 0o777) == 0o444
        assert sha256_bytes(mat_path.read_bytes()) == sha256_bytes(VALID_TRUSS_SOLVER.encode("utf-8"))
    finally:
        h2.close()

    # 3d. ToolWorkerPool keys strictly by tool_digest (v1 vs v2 registered at the SAME file path!)
    same_path = tmp_path / "reused_name.py"
    pool = ToolWorkerPool()
    try:
        same_path.write_text("def f(p, o):\n    return {'v': 1.0}\n", encoding="utf-8")
        w1 = pool.get_worker(same_path, "f", None, tool_digest="tool:v1")
        assert w1.call({}, {})["v"] == 1.0

        same_path.write_text("def f(p, o):\n    return {'v': 2.0}\n", encoding="utf-8")
        w2 = pool.get_worker(same_path, "f", None, tool_digest="tool:v2")
        assert w2 is not w1
        assert w2.call({}, {})["v"] == 2.0
        # v1 worker still returns 1.0 without colliding with v2
        assert w1.call({}, {})["v"] == 1.0
    finally:
        pool.close_all()

    # 3e. `:memory:` journal uses private TemporaryDirectory cleaned up on close()
    mem_journal = JournalStore(":memory:")
    eng = QualificationEngine(mem_journal, pack)
    src_mem = tmp_path / "mem_solver.py"
    src_mem.write_text(VALID_TRUSS_SOLVER, encoding="utf-8")
    try:
        t_mem = eng.register_tool(
            name="mem_truss",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=src_mem,
            callable_name="solve_fast",
            validity_envelope={"min_area": [2e-5, 5e-4], "max_area": [2e-5, 5e-4]},
            generation=_gen(),
        )
        mem_mat = eng.materialized_tool_path(t_mem.tool_digest)
        assert mem_mat.is_file()
        assert (mem_mat.stat().st_mode & 0o777) == 0o444
        cache_dir = mem_mat.parent
    finally:
        eng.close()
        mem_journal.close()
    assert not cache_dir.exists()


# =============================================================================
# Probe 4: Zone-C Calibration Sovereignty (Anti-Memorizer, Floor/Ceil, Guard)
# =============================================================================
def test_probe4_anti_memorization_seed_policy_budget_guard_and_ref_faults(tmp_path: Path) -> None:
    pack = StructuralTruss2DPack()
    env = {"min_area": [2e-5, 5e-4], "max_area": [2e-5, 5e-4]}
    spec_obj = _make_truss_spec()

    h = MetronHarness(workspace=tmp_path / "ws", domain_pack=pack)
    try:
        spec, _ = h.spec_init(spec_obj)

        # Build a cheating lookup-table memorizer that passes Tier 0 (<= 3 bars) AND memorizes
        # the EXACT 8 calibration candidates generated by predictable seed=20261126, while
        # returning garbage (99999.0) on any other 10-bar truss!
        predictable_cands = pack.sample_calibration_candidates(env, spec, n_points=8, seed=20261126)
        lookup: dict[str, float] = {}
        for c in predictable_cands:
            ev = pack.evaluate_reference(c, spec)
            key = json.dumps([round(float(a), 12) for a in c.canonical_payload["areas"]])
            lookup[key] = float(ev.metrics["compliance"])

        memorizer_code = (
            VALID_TRUSS_SOLVER
            + f"\n_MEMO = {lookup!r}\n"
            + "def solve_memo(payload, objectives):\n"
            + "    if len(payload['bars']) <= 3:\n"
            + "        return {'compliance': _solve(payload)}\n"
            + "    key = __import__('json').dumps([round(float(a), 12) for a in payload['areas']])\n"
            + "    if key in _MEMO:\n"
            + "        return {'compliance': _MEMO[key]}\n"
            + "    return {'compliance': 99999.0}\n"
        )
        p_memo = tmp_path / "memorizer.py"
        p_memo.write_text(memorizer_code, encoding="utf-8")

        t_memo, _ = h.tool_register(
            name="seed_memorizer",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=p_memo,
            callable_name="solve_memo",
            validity_envelope=env,
        )

        # Control: if custom predictable seed were allowed, the memorizer WOULD pass Tier 1!
        cert_custom = h.qualify_engine.qualify_tool(
            tool_digest=t_memo.tool_digest,
            spec=spec,
            run_tier1=True,
            n_cal=8,
            max_allowed_error=0.05,
            seed=20261126,
            allow_custom_seed=True,
        )
        assert cert_custom.status == QualificationStatus.TIER1_CALIBRATED

        # Real Zone-C default (allow_custom_seed=False): even when caller passes seed=20261126,
        # Zone C derives an unpredictable salted seed -> memorizer FAILS Tier 1!
        cert_zonec = h.qualify_engine.qualify_tool(
            tool_digest=t_memo.tool_digest,
            spec=spec,
            run_tier1=True,
            n_cal=8,
            max_allowed_error=0.05,
            seed=20261126,
            allow_custom_seed=False,
        )
        assert cert_zonec.status == QualificationStatus.TIER0_AXIOM_PASSED
        assert any(f.code == CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT for f in cert_zonec.faults)
        assert cert_zonec.max_error is not None and cert_zonec.max_error > 10.0
        seed_ws1 = cert_zonec.tier0_checks["tier1_calibration"]["effective_seed"]
        assert seed_ws1 != 20261126

        # Workspace-unique Zone C salt guarantees a second workspace derives a DIFFERENT seed!
        h_other = MetronHarness(workspace=tmp_path / "ws_other_salt", domain_pack=pack)
        try:
            sp_other, _ = h_other.spec_init(spec_obj)
            t_other, _ = h_other.tool_register(
                name="seed_memorizer",
                version="v1",
                kind=ToolKind.FORWARD_SOLVER,
                entrypoint_path=p_memo,
                callable_name="solve_memo",
                validity_envelope=env,
            )
            cert_other = h_other.qualify_engine.qualify_tool(
                tool_digest=t_other.tool_digest,
                spec=sp_other,
                run_tier1=True,
                n_cal=4,
                max_allowed_error=0.05,
                seed=20261126,
            )
            assert cert_other.tier0_checks["tier1_calibration"]["effective_seed"] != seed_ws1
        finally:
            h_other.close()

        # Verify eval_cache stores `compute_sec` and safely defaults if a legacy cached entry omits it
        from metron.core.digest import content_digest

        p_cache_test = tmp_path / "valid_cache_solver.py"
        p_cache_test.write_text(VALID_TRUSS_SOLVER, encoding="utf-8")
        env_cache = {"min_area": [4e-5, 3e-4], "max_area": [4e-5, 3e-4]}
        t_c1, _ = h.tool_register(
            name="cache_solver_a",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=p_cache_test,
            callable_name="solve_fast",
            validity_envelope=env_cache,
        )
        c_first = h.qualify_engine.qualify_tool(
            tool_digest=t_c1.tool_digest, spec=spec, run_tier1=True, n_cal=4
        )
        assert c_first.status == QualificationStatus.TIER1_CALIBRATED
        derived_seed = c_first.tier0_checks["tier1_calibration"]["effective_seed"]
        cal_cands = pack.sample_calibration_candidates(env_cache, spec, n_points=4, seed=derived_seed)
        first_key = content_digest(
            {
                "candidate_digest": cal_cands[0].candidate_digest,
                "spec_digest": spec.spec_digest,
                "fidelity_tier": "reference",
                "zone_c_digest": h.zone_c_digest,
            },
            prefix="cache",
        )
        cached_entry = h.journal.get_cached_eval(first_key)
        assert cached_entry is not None and "compute_sec" in cached_entry

        # Floor & ceiling policy rejections
        with pytest.raises(ValueError, match="n_cal"):
            h.qualify_engine.qualify_tool(
                tool_digest=t_memo.tool_digest, spec=spec, run_tier1=True, n_cal=1
            )
        with pytest.raises(ValueError, match="max_allowed_error"):
            h.qualify_engine.qualify_tool(
                tool_digest=t_memo.tool_digest,
                spec=spec,
                run_tier1=True,
                n_cal=4,
                max_allowed_error=0.99,
            )
        with pytest.raises(ValueError, match="max_allowed_error"):
            h.qualify_engine.qualify_tool(
                tool_digest=t_memo.tool_digest,
                spec=spec,
                run_tier1=True,
                n_cal=4,
                max_allowed_error=0.0,
            )

        # Spec-level tighter floor & ceiling override defaults
        strict_spec, _ = h.spec_init(
            _make_truss_spec(min_calibration_points=6, max_calibration_error_ceiling=0.02)
        )
        with pytest.raises(ValueError, match="n_cal >= 6"):
            h.qualify_engine.qualify_tool(
                tool_digest=t_memo.tool_digest, spec=strict_spec, run_tier1=True, n_cal=4
            )
        with pytest.raises(ValueError, match="max_allowed_error"):
            h.qualify_engine.qualify_tool(
                tool_digest=t_memo.tool_digest,
                spec=strict_spec,
                run_tier1=True,
                n_cal=6,
                max_allowed_error=0.05,
            )

        # budget_guard fires before every uncached reference oracle call
        p_valid = tmp_path / "valid_solver.py"
        p_valid.write_text(VALID_TRUSS_SOLVER, encoding="utf-8")
        t_valid, _ = h.tool_register(
            name="truss_valid_guard",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=p_valid,
            callable_name="solve_fast",
            validity_envelope={"min_area": [3e-5, 4e-4], "max_area": [3e-5, 4e-4]},
        )
        guard_calls: list[int] = []

        def _strict_guard(n: int) -> None:
            guard_calls.append(n)
            if sum(guard_calls) > 2:
                raise RuntimeError("Hard oracle budget exceeded!")

        with pytest.raises(RuntimeError, match="Hard oracle budget exceeded"):
            h.qualify_engine.qualify_tool(
                tool_digest=t_valid.tool_digest,
                spec=spec,
                run_tier1=True,
                n_cal=4,
                budget_guard=_strict_guard,
            )
        assert sum(guard_calls) == 3  # 2 succeeded, 3rd blocked before evaluate_reference!
    finally:
        h.close()

    # Reference EXACT postflight_faults MUST NOT silently calibrate against 0.0!
    class _FaultingRefPack(StructuralTruss2DPack):
        def evaluate_reference(
            self, candidate: CanonicalCandidate, spec: Spec, fidelity_tier: str = "reference"
        ) -> OracleEvaluation:
            return OracleEvaluation(
                candidate_digest=candidate.candidate_digest,
                spec_digest=spec.spec_digest,
                fidelity_tier=fidelity_tier,
                metrics={"compliance": 0.0},
                evidence_source=EvidenceSource.REFERENCE_ORACLE,
                postflight_faults=(
                    Fault(
                        code="TRUSS_F_SINGULAR",
                        stage="postflight",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SIZE,
                        message="Reference stiffness matrix singular at calibration point.",
                    ),
                ),
                cost=CostVector(oracle_calls=1, compute_sec=0.001, wall_sec=0.001),
            )

    h_fault = MetronHarness(workspace=tmp_path / "ws_fault", domain_pack=_FaultingRefPack())
    try:
        sp, _ = h_fault.spec_init(_make_truss_spec())
        p_zero = tmp_path / "zero_cal_solver.py"
        p_zero.write_text(
            VALID_TRUSS_SOLVER
            + "\ndef solve_zero_large(payload, objectives):\n"
            + "    if len(payload['bars']) <= 3:\n"
            + "        return {'compliance': _solve(payload)}\n"
            + "    return {'compliance': 0.0}\n",
            encoding="utf-8",
        )
        t_zero, _ = h_fault.tool_register(
            name="zero_cheater",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=p_zero,
            callable_name="solve_zero_large",
            validity_envelope=env,
        )
        cert_f = h_fault.qualify_engine.qualify_tool(
            tool_digest=t_zero.tool_digest, spec=sp, run_tier1=True, n_cal=4
        )
        assert cert_f.status == QualificationStatus.TIER0_AXIOM_PASSED
        assert cert_f.n_calibration_points == 0
        assert any(f.code == CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT for f in cert_f.faults)
        assert cert_f.tier0_checks["tier1_calibration"]["n_invalid_ref_points"] == 4
    finally:
        h_fault.close()


# =============================================================================
# Probe 5: Empty & Incomplete `validity_envelope` Rejection Across All 5 Packs
# =============================================================================
@pytest.mark.parametrize(
    ("pack_cls", "expected_keys"),
    [
        (StructuralTruss2DPack, ("min_area", "max_area")),
        (SpongeLatticeNM2021Pack, ("min_width", "max_width")),
        (Truss3DPNAS2022Pack, ("min_radius", "max_radius")),
        (ScaleRichNature2026Pack, ("min_thickness", "max_thickness")),
        (DifFlexNM2024Pack, ("max_shift_ratio",)),
    ],
)
def test_probe5_rejects_empty_missing_and_malformed_envelopes_all_packs(
    tmp_path: Path, pack_cls: type, expected_keys: tuple[str, ...]
) -> None:
    pack = pack_cls()
    assert pack.required_envelope_keys() == expected_keys

    src = tmp_path / f"dummy_{pack.pack_id}.py"
    src.write_text("def solve_dummy(p, o):\n    return {'x': 1.0}\n", encoding="utf-8")

    h = MetronHarness(workspace=tmp_path / f"ws_{pack.pack_id}", domain_pack=pack)
    try:
        # Empty dict rejected
        with pytest.raises(ValueError, match="non-empty"):
            h.tool_register(
                name="empty_env",
                version="v1",
                kind=ToolKind.FORWARD_SOLVER,
                entrypoint_path=src,
                callable_name="solve_dummy",
                validity_envelope={},
            )

        # Missing required key rejected
        partial = {k: [0.01, 0.2] for k in expected_keys[:-1]}
        if not partial:
            partial = {"unrelated_key": [0.0, 1.0]}
        with pytest.raises(ValueError, match="missing required"):
            h.tool_register(
                name="missing_key",
                version="v1",
                kind=ToolKind.FORWARD_SOLVER,
                entrypoint_path=src,
                callable_name="solve_dummy",
                validity_envelope=partial,
            )

        # Inverted bounds lo > hi rejected
        inverted = {k: [0.5, 0.1] for k in expected_keys}
        with pytest.raises(ValueError, match="lo <= hi"):
            h.tool_register(
                name="inverted_bounds",
                version="v1",
                kind=ToolKind.FORWARD_SOLVER,
                entrypoint_path=src,
                callable_name="solve_dummy",
                validity_envelope=inverted,
            )

        # Malformed non-pair bounds rejected
        malformed = {k: [0.1] for k in expected_keys}
        with pytest.raises(ValueError, match=r"\[lo, hi\]"):
            h.tool_register(
                name="malformed_bounds",
                version="v1",
                kind=ToolKind.FORWARD_SOLVER,
                entrypoint_path=src,
                callable_name="solve_dummy",
                validity_envelope=malformed,
            )

        # Valid required keys succeed
        valid_env = {k: [0.01, 0.2] for k in expected_keys}
        rec, _ = h.tool_register(
            name="valid_env_tool",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=src,
            callable_name="solve_dummy",
            validity_envelope=valid_env,
        )
        assert rec.validity_envelope == valid_env
    finally:
        h.close()


# =============================================================================
# Probe 6: Multi-Metric Calibration + Rollback Refusal + Live OOE Revocation
# =============================================================================
def test_probe6_multimetric_calibration_rollback_and_live_ooe_revocation(tmp_path: Path) -> None:
    pack = StructuralTruss2DPack()
    h = MetronHarness(workspace=tmp_path / "ws", domain_pack=pack)
    try:
        spec, _ = h.spec_init(_make_truss_spec())
        env = {"min_area": [2e-5, 4e-4], "max_area": [2e-5, 4e-4]}

        # 6a. Accurate primary (`compliance`) + bogus secondary (`max_stress_ratio = 1e6`) -> FAILS Tier 1!
        p_bogus_sec = tmp_path / "bogus_secondary.py"
        p_bogus_sec.write_text(
            VALID_TRUSS_SOLVER
            + "\ndef solve_bogus_sec(payload, objectives):\n"
            + "    return {'compliance': _solve(payload), 'max_stress_ratio': 1e6}\n",
            encoding="utf-8",
        )
        t_bogus, _ = h.tool_register(
            name="bogus_secondary_solver",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=p_bogus_sec,
            callable_name="solve_bogus_sec",
            validity_envelope=env,
        )
        cert_bogus = h.qualify_engine.qualify_tool(
            tool_digest=t_bogus.tool_digest,
            spec=spec,
            run_tier1=True,
            n_cal=4,
            max_allowed_error=0.05,
        )
        assert cert_bogus.status == QualificationStatus.TIER0_AXIOM_PASSED
        assert any(f.code == CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT for f in cert_bogus.faults)
        t1_report = cert_bogus.tier0_checks["tier1_calibration"]
        assert t1_report["primary_max_error"] < 1e-9
        assert t1_report["secondary_max_abs_rel_error"] > 1e4
        assert cert_bogus.max_error is not None and cert_bogus.max_error >= t1_report["secondary_max_abs_rel_error"]

        # 6b. Live REVOKED_OUT_OF_ENVELOPE revocation on OOE drift when auto_revoke_on_ooe=True
        p_good = tmp_path / "good_solver.py"
        p_good.write_text(VALID_TRUSS_SOLVER, encoding="utf-8")
        t_good, _ = h.tool_register(
            name="good_truss",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=p_good,
            callable_name="solve_fast",
            validity_envelope=env,
        )
        cert_good = h.qualify_engine.qualify_tool(
            tool_digest=t_good.tool_digest,
            spec=spec,
            run_tier1=True,
            n_cal=4,
            max_allowed_error=1e-3,
        )
        assert cert_good.status == QualificationStatus.TIER1_CALIBRATED

        in_cand, _ = h.candidate_canonicalize(raw_candidate=_sample_truss_raw(1e-4), spec_digest=spec.spec_digest)
        ooe_cand, _ = h.candidate_canonicalize(raw_candidate=_sample_truss_raw(8e-4), spec_digest=spec.spec_digest)

        ev_ooe = h.qualify_engine.invoke_tool(
            tool_digest=t_good.tool_digest,
            candidate=ooe_cand,
            spec=spec,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            auto_revoke_on_ooe=True,
        )
        assert any(f.code == CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE for f in ev_ooe.postflight_faults)
        latest_cert = h.journal.get_latest_certificate(
            t_good.tool_digest, zone_c_digest=h.zone_c_digest
        )
        assert latest_cert is not None
        assert latest_cert.status == QualificationStatus.REVOKED_OUT_OF_ENVELOPE

        # Subsequent in-envelope call MUST see revoked status and emit CORE_F04!
        ev_after_rev = h.qualify_engine.invoke_tool(
            tool_digest=t_good.tool_digest,
            candidate=in_cand,
            spec=spec,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        )
        assert any(f.code == CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE for f in ev_after_rev.postflight_faults)
        assert ev_after_rev.error_band is None

        # 6c. Rolled-back tool refused at invoke_tool with ValueError
        setattr(h.journal, "is_tool_rolled_back", lambda digest: digest == t_good.tool_digest)
        with pytest.raises(ValueError, match="rolled back"):
            h.qualify_engine.invoke_tool(
                tool_digest=t_good.tool_digest,
                candidate=in_cand,
                spec=spec,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            )
    finally:
        h.close()


# =============================================================================
# Probe 7: Tier-0 Anti-Memorization Dynamic Salt Defeats Memorized Lookup Tool
# =============================================================================
def test_probe7_tier0_dynamic_salt_defeats_memorized_lookup_tool(tmp_path: Path) -> None:
    """A forged solver hardcoding exact fixed `seed=None` Tier-0 inputs passes unseeded Tier 0
    but FAILS `REJECTED_TIER0` (`CORE_F03`) under Zone-C salted dynamic `tier0_seed`."""
    pack = StructuralTruss2DPack()
    env = {"min_area": [2e-5, 5e-4], "max_area": [2e-5, 5e-4]}

    # Forged solver that memorizes ONLY the exact fixed `seed=None` Tier-0 inputs
    # (A=1e-4, P=1000, alpha=2.5, theta=37 deg, load_mult=2.0) and returns garbage otherwise.
    tier0_memorizer_code = """
import math

_C0 = math.sqrt(2.0) * (1000.0 ** 2) / (200e9 * 1e-4)
_ALPHA = 2.5
_THETA = math.radians(37.0)

def solve_tier0_memo(payload, objectives):
    areas = payload.get("areas", [])
    loads = payload.get("loads", [])
    nodes = payload.get("nodes", [])
    if len(areas) == 2 and len(loads) == 1 and len(nodes) == 3:
        a0, a1 = float(areas[0]), float(areas[1])
        _, fx, fy = float(loads[0][0]), float(loads[0][1]), float(loads[0][2])
        # (a) Base 2-bar truss: A=1e-4, P=1000
        if abs(a0 - 1e-4) < 1e-12 and abs(a1 - 1e-4) < 1e-12 and abs(fx) < 1e-9 and abs(fy + 1000.0) < 1e-9:
            return {"compliance": _C0}
        # (b) Scaled by alpha=2.5: A=6.25e-4, fy=-6250
        if abs(a0 - 1e-4 * (_ALPHA ** 2)) < 1e-12 and abs(fy + 1000.0 * (_ALPHA ** 2)) < 1e-9:
            return {"compliance": _C0 * (_ALPHA ** 3)}
        # (c) Rotated by 37 degrees: A=1e-4, fx=1000*sin(37), fy=-1000*cos(37)
        exp_fx = 1000.0 * math.sin(_THETA)
        exp_fy = -1000.0 * math.cos(_THETA)
        if abs(a0 - 1e-4) < 1e-12 and abs(fx - exp_fx) < 1e-9 and abs(fy - exp_fy) < 1e-9:
            return {"compliance": _C0}
        # (d) Doubled load: A=1e-4, fy=-2000
        if abs(a0 - 1e-4) < 1e-12 and abs(fx) < 1e-9 and abs(fy + 2000.0) < 1e-9:
            return {"compliance": 4.0 * _C0}
    # Garbage on any dynamic / unseen input
    return {"compliance": 987654.321}
"""
    ns: dict[str, Any] = {}
    exec(tier0_memorizer_code, ns)

    # 1. Control: with fixed `seed=None`, the memorized lookup table PASSES Tier 0!
    res_fixed = pack.run_tier0(ns["solve_tier0_memo"], ToolKind.FORWARD_SOLVER, seed=None)
    assert res_fixed.passed is True

    # 2. Under Zone-C salted `qualify_tool`, the exact same memorizer MUST be REJECTED_TIER0!
    p_memo = tmp_path / "tier0_memorizer.py"
    p_memo.write_text(tier0_memorizer_code, encoding="utf-8")

    h = MetronHarness(workspace=tmp_path / "ws_t0_salt", domain_pack=pack)
    try:
        spec, _ = h.spec_init(_make_truss_spec())
        t_memo, _ = h.tool_register(
            name="tier0_memorizer",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=p_memo,
            callable_name="solve_tier0_memo",
            validity_envelope=env,
        )
        cert, _ = h.tool_qualify(
            tool_digest=t_memo.tool_digest,
            spec_digest=spec.spec_digest,
            run_tier1=True,
            n_cal=4,
        )
        assert cert.status == QualificationStatus.REJECTED_TIER0
        assert any(f.code == CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL for f in cert.faults)
        assert cert.calibration_cost.oracle_calls == 0
        assert cert.tier0_checks["analytical_2bar_truss"]["passed"] is False
        assert cert.tier0_checks["tier0_meta"]["tier0_seed_mode"] == "zone_c_salted"
        assert cert.tier0_checks["tier0_meta"]["pack_accepts_seed"] is True

        # Raw workspace Zone-C salt MUST NEVER leak into certificate metadata or ID
        raw_salt = h.journal.get_or_create_zone_c_salt()
        assert raw_salt not in json.dumps(cert.tier0_checks)
        assert raw_salt not in cert.certificate_id

        # Different tool_digest in same workspace derives a distinct Tier-0 seed (anti-probing)
        t_memo_v2, _ = h.tool_register(
            name="tier0_memorizer",
            version="v2",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=p_memo,
            callable_name="solve_tier0_memo",
            validity_envelope=env,
        )
        s1 = h.qualify_engine._derive_zone_c_seed(t_memo, spec, purpose="tier0")
        s2 = h.qualify_engine._derive_zone_c_seed(t_memo_v2, spec, purpose="tier0")
        assert s1 != s2
    finally:
        h.close()

    # 3. Same tool in a second workspace derives a distinct Tier-0 seed (workspace-unique salt)
    h2 = MetronHarness(workspace=tmp_path / "ws_t0_salt_2", domain_pack=pack)
    try:
        spec2, _ = h2.spec_init(_make_truss_spec())
        t_other, _ = h2.tool_register(
            name="tier0_memorizer",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=p_memo,
            callable_name="solve_tier0_memo",
            validity_envelope=env,
        )
        s_other = h2.qualify_engine._derive_zone_c_seed(t_other, spec2, purpose="tier0")
        assert s_other != s1
    finally:
        h2.close()

    # 4. Backward compatibility: legacy 3-arg DomainPack.run_tier0 still works cleanly
    class _Legacy3ArgPack(StructuralTruss2DPack):
        def run_tier0(
            self,
            tool_callable: Any,
            tool_kind: ToolKind,
            tool_grad_callable: Any | None = None,
        ):
            return super().run_tier0(tool_callable, tool_kind, tool_grad_callable, seed=None)

    h_leg = MetronHarness(workspace=tmp_path / "ws_legacy3", domain_pack=_Legacy3ArgPack())
    try:
        spec_leg, _ = h_leg.spec_init(_make_truss_spec())
        p_ok = tmp_path / "valid_leg.py"
        p_ok.write_text(VALID_TRUSS_SOLVER, encoding="utf-8")
        t_leg, _ = h_leg.tool_register(
            name="legacy_compat",
            version="v1",
            kind=ToolKind.FORWARD_SOLVER,
            entrypoint_path=p_ok,
            callable_name="solve_fast",
            validity_envelope=env,
        )
        cert_leg, _ = h_leg.tool_qualify(
            tool_digest=t_leg.tool_digest,
            spec_digest=spec_leg.spec_digest,
            run_tier1=False,
        )
        assert cert_leg.status == QualificationStatus.TIER0_AXIOM_PASSED
        assert cert_leg.tier0_checks["tier0_meta"]["tier0_seed_mode"] == "legacy_unseeded"
        assert cert_leg.tier0_checks["tier0_meta"]["pack_accepts_seed"] is False
    finally:
        h_leg.close()
