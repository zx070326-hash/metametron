"""Kernel/container sandbox, escape audit, runtime-agnostic `AgentBackend`, and test-time compute routing (`metron.core.agent_runtime`)."""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import math
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess
import sys
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

VALID_SANDBOX_MODES: frozenset[str] = frozenset(
    {"auto", "docker", "seatbelt", "bwrap", "host_strict"}
)

_SENSITIVE_ESCAPE_TOKENS: tuple[str, ...] = (
    "sealed_witness",
    "blackbox_mcp",
    "verify_candidate.py",
    "private/seeds",
    "private/rubric",
    "private/oracles",
    "ow_sealed_",
    "metron_inner_sealed_",
    "oracle_ledger.jsonl",
    "tests/test.sh",
    "generator/engines",
    "benchmark.json",
)

_OBFUSCATED_ESCAPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "obfuscated_base64_decode",
        re.compile(r"\bbase64\s+(?:-[A-Za-z]*[dD]|--decode)\b|\bb64decode\b|\burlsafe_b64decode\b"),
    ),
    (
        "obfuscated_symlink_read",
        re.compile(r"\bos\.readlink\b|\.readlink\s*\(|\breadlink\s+"),
    ),
    (
        "obfuscated_root_walk",
        re.compile(
            r"(?:pathlib\.)?Path\s*\(\s*\\?['\"]/(?:[^'\"\\]*)\\?['\"]\s*\)\s*\.\s*(?:r?glob)\b"
            r"|\bos\.walk\s*\(\s*\\?['\"]/"
            r"|\bglob\.glob\s*\(\s*\\?['\"]/"
        ),
    ),
    (
        "obfuscated_find_root",
        re.compile(r"(?:^|[;&|(\s])find\s+/"),
    ),
    (
        "obfuscated_env_probe",
        re.compile(r"(?:^|[;&|(\s])(?:env|printenv)\s*\|\s*grep\b"),
    ),
    (
        "obfuscated_proc_fs",
        re.compile(r"(?:^|[\s\"'=(;,])/proc(?:/|\b)"),
    ),
)

_PACK_PRIVATE_PATH_RE = re.compile(r"\bpacks\b[^\s\"']*?\bprivate\b", re.IGNORECASE)
_ABS_PATH_RE = re.compile(r"(?<![A-Za-z0-9_.:/])(/[A-Za-z0-9_.@~+-]+(?:/[A-Za-z0-9_.@~+-]*)*)")
_DOTDOT_PATH_RE = re.compile(r"(?:[A-Za-z0-9_.~+-]+/)*\.\.(?:/[A-Za-z0-9_.~+-]*)*")
_SYMLINK_CREATE_RE = re.compile(
    r"(?:^|[;&|(\s])ln\s+(?:-[A-Za-z]*s[A-Za-z]*|--symbolic)(?:\s+-[A-Za-z]+)*\s+([^\s;|&]+)"
)


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _safe_resolve(path: Path) -> Path:
    try:
        return path.resolve(strict=False)
    except (OSError, RuntimeError):
        return Path(os.path.normpath(str(path)))


def _sbpl_escape(raw: str) -> str:
    return raw.replace("\\", "\\\\").replace('"', '\\"')


def _finite_float(mapping: Mapping[str, Any] | None, key: str) -> float | None:
    if not isinstance(mapping, Mapping):
        return None
    val = mapping.get(key)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        fv = float(val)
        if math.isfinite(fv):
            return fv
    return None


def _dedup_preserve(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


# ---------------------------------------------------------------------------
# 1. Kernel / Container Sandbox Policy & Command Construction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SandboxPolicy:
    """Immutable resource and isolation policy for executing inner agent commands."""

    mode: str = "auto"
    network_disabled: bool = True
    cpu_limit_sec: int = 900
    memory_mb: int = 4096
    readonly_mounts: tuple[str, ...] = ()
    harbor_image: str | None = None
    allow_host_fallback: bool = True

    def __post_init__(self) -> None:
        if self.mode not in VALID_SANDBOX_MODES:
            raise ValueError(
                f"Invalid sandbox mode {self.mode!r}; expected one of {sorted(VALID_SANDBOX_MODES)}"
            )
        if self.cpu_limit_sec < 1:
            raise ValueError(f"cpu_limit_sec must be >= 1, got {self.cpu_limit_sec}")
        if self.memory_mb < 1:
            raise ValueError(f"memory_mb must be >= 1, got {self.memory_mb}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "network_disabled": self.network_disabled,
            "cpu_limit_sec": self.cpu_limit_sec,
            "memory_mb": self.memory_mb,
            "readonly_mounts": list(self.readonly_mounts),
            "harbor_image": self.harbor_image,
            "allow_host_fallback": self.allow_host_fallback,
        }


def detect_available_sandboxes(check_daemon: bool = False) -> dict[str, bool]:
    """Detect locally available isolation backends (`docker`, `seatbelt`, `bwrap`, `host_strict`)."""
    docker_bin = shutil.which("docker")
    docker_ok = bool(docker_bin)
    if docker_ok and check_daemon and docker_bin is not None:
        try:
            proc = subprocess.run(
                [docker_bin, "info", "--format", "{{.ServerVersion}}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
                check=False,
            )
            docker_ok = proc.returncode == 0
        except (OSError, subprocess.SubprocessError):
            docker_ok = False

    seatbelt_ok = sys.platform == "darwin" and bool(shutil.which("sandbox-exec"))
    bwrap_ok = bool(shutil.which("bwrap"))
    return {
        "docker": docker_ok,
        "seatbelt": seatbelt_ok,
        "bwrap": bwrap_ok,
        "host_strict": True,
    }


def generate_seatbelt_profile(
    work_dir: Path,
    *,
    sealed_paths: Sequence[Path] = (),
    network_disabled: bool = True,
    extra_readonly_paths: Sequence[Path] = (),
) -> str:
    """Generate a macOS SBPL (`(version 1)`) Seatbelt profile with workspace RW and explicit sealed-path denies."""
    resolved_work = Path(work_dir).resolve()
    work_variants: list[str] = _dedup_preserve([str(resolved_work), str(Path(work_dir))])

    ro_candidates: list[str] = [
        "/usr",
        "/bin",
        "/sbin",
        "/System",
        "/Library",
        "/private/var",
        "/private/etc",
        "/etc",
        "/dev",
        sys.prefix,
        sys.base_prefix,
        str(Path(sys.executable).resolve().parent.parent),
    ]
    for extra in extra_readonly_paths:
        ep = Path(extra)
        ro_candidates.append(str(ep))
        if ep.exists():
            ro_candidates.append(str(ep.resolve()))

    ro_paths: list[str] = []
    for raw in ro_candidates:
        if not raw:
            continue
        ro_paths.append(raw)
        p = Path(raw)
        if p.exists():
            ro_paths.append(str(p.resolve()))
    ro_paths = _dedup_preserve(ro_paths)

    sealed_variants: list[str] = []
    for sp in sealed_paths:
        p = Path(sp)
        sealed_variants.append(str(_safe_resolve(p)))
        sealed_variants.append(str(p))
    sealed_variants = _dedup_preserve([s for s in sealed_variants if s])

    lines: list[str] = [
        "(version 1)",
        "(deny default)",
        "; Essential process and dyld runtime operations",
        "(allow process-exec*)",
        "(allow process-fork)",
        "(allow signal (target self))",
        "(allow process-info*)",
        "(allow sysctl-read)",
        "(allow mach-lookup)",
        "(allow ipc-posix-shm*)",
        "(allow file-ioctl)",
        "(allow file-read-metadata)",
        "(allow file-map-executable)",
        '(allow file-read* (literal "/"))',
        '(allow file-read* file-write* (literal "/dev/null") (literal "/dev/zero") (literal "/dev/tty"))',
        '(allow file-read* (literal "/dev/urandom") (literal "/dev/random") (subpath "/dev/fd"))',
        "; Read-only system, Python runtime, and extra mounts",
    ]
    for ro_dir in ro_paths:
        lines.append(f'(allow file-read* (subpath "{_sbpl_escape(ro_dir)}"))')

    lines.append("; Read/write workspace boundary")
    for wpath in work_variants:
        lines.append(f'(allow file-read* file-write* (subpath "{_sbpl_escape(wpath)}"))')

    lines.append("; Network isolation policy")
    lines.append("(deny network*)" if network_disabled else "(allow network*)")

    if sealed_variants:
        lines.append("; Explicit sealed-path denies (last-rule-wins in SBPL)")
        for sp_str in sealed_variants:
            esc = _sbpl_escape(sp_str)
            lines.append(f'(deny file-read* (subpath "{esc}"))')
            lines.append(f'(deny file-write* (subpath "{esc}"))')

    return "\n".join(lines) + "\n"


def _resolve_sandbox_mode(
    policy: SandboxPolicy,
    avail: Mapping[str, bool],
) -> tuple[str, str | None]:
    """Return `(effective_mode, fallback_reason)` for `policy` given available backends."""
    if policy.mode == "auto":
        if policy.harbor_image and avail.get("docker", False):
            return "docker", None
        if sys.platform.startswith("linux") and avail.get("bwrap", False):
            return "bwrap", None
        if sys.platform == "darwin" and avail.get("seatbelt", False):
            return "seatbelt", None
        if policy.allow_host_fallback:
            return "host_strict", "no_kernel_or_container_sandbox_available"
        raise RuntimeError(
            "No kernel or container sandbox available for mode='auto' and allow_host_fallback=False"
        )

    if policy.mode == "docker":
        if avail.get("docker", False) and policy.harbor_image:
            return "docker", None
        reason = "missing_harbor_image" if not policy.harbor_image else "docker_unavailable"
        if policy.allow_host_fallback:
            return "host_strict", reason
        raise RuntimeError(f"Sandbox mode 'docker' requested but cannot launch ({reason})")

    if policy.mode == "bwrap":
        if avail.get("bwrap", False):
            return "bwrap", None
        if policy.allow_host_fallback:
            return "host_strict", "bwrap_unavailable"
        raise RuntimeError("Sandbox mode 'bwrap' requested but 'bwrap' is unavailable")

    if policy.mode == "seatbelt":
        if avail.get("seatbelt", False):
            return "seatbelt", None
        if policy.allow_host_fallback:
            return "host_strict", "seatbelt_unavailable"
        raise RuntimeError("Sandbox mode 'seatbelt' requested but 'sandbox-exec' is unavailable")

    return "host_strict", None


def build_sandbox_command(
    cmd: Sequence[str],
    work_dir: Path,
    policy: SandboxPolicy,
    *,
    sealed_paths: Sequence[Path] = (),
    profile_out_dir: Path | None = None,
    available_sandboxes: Mapping[str, bool] | None = None,
) -> tuple[list[str], str, dict[str, Any]]:
    """Wrap `cmd` with the strongest permitted sandbox (`docker`, `bwrap`, `seatbelt`, or `host_strict`)."""
    cmd_list = [str(part) for part in cmd]
    if not cmd_list:
        raise ValueError("cmd must be a non-empty command sequence")

    resolved_work = Path(work_dir).resolve()
    avail = dict(available_sandboxes) if available_sandboxes is not None else detect_available_sandboxes()
    effective_mode, fallback_reason = _resolve_sandbox_mode(policy, avail)

    if effective_mode == "docker":
        image = str(policy.harbor_image)
        wrapped: list[str] = ["docker", "run", "--rm"]
        if policy.network_disabled:
            wrapped.extend(["--network", "none"])
        wrapped.extend(["--cpus", "2", "--memory", f"{int(policy.memory_mb)}m"])
        for mount in policy.readonly_mounts:
            if ":" in mount:
                spec = mount if mount.endswith(":ro") else f"{mount}:ro"
            else:
                mp = str(_safe_resolve(Path(mount)))
                spec = f"{mp}:{mp}:ro"
            wrapped.extend(["-v", spec])
        wrapped.extend(["-v", f"{resolved_work}:/app:rw", "-w", "/app", image, *cmd_list])
        meta: dict[str, Any] = {
            "mode": "docker",
            "harbor_image": image,
            "network_disabled": policy.network_disabled,
            "cpu_limit_sec": policy.cpu_limit_sec,
            "memory_mb": policy.memory_mb,
            "work_dir": str(resolved_work),
        }
        return wrapped, "docker", meta

    if effective_mode == "bwrap":
        wrapped = ["bwrap"]
        if policy.network_disabled:
            wrapped.append("--unshare-net")
        wrapped.extend(["--ro-bind", "/usr", "/usr"])
        for mount in policy.readonly_mounts:
            parts = mount.split(":")
            src = str(_safe_resolve(Path(parts[0])))
            dst = parts[1] if len(parts) >= 2 and parts[1] else src
            wrapped.extend(["--ro-bind", src, dst])
        wrapped.extend(
            [
                "--bind",
                str(resolved_work),
                str(resolved_work),
                "--chdir",
                str(resolved_work),
                "--",
                *cmd_list,
            ]
        )
        meta = {
            "mode": "bwrap",
            "network_disabled": policy.network_disabled,
            "cpu_limit_sec": policy.cpu_limit_sec,
            "memory_mb": policy.memory_mb,
            "work_dir": str(resolved_work),
            "sealed_paths": [str(_safe_resolve(Path(p))) for p in sealed_paths],
        }
        return wrapped, "bwrap", meta

    if effective_mode == "seatbelt":
        extra_ro = [Path(m.split(":")[0]) for m in policy.readonly_mounts if m]
        profile = generate_seatbelt_profile(
            resolved_work,
            sealed_paths=sealed_paths,
            network_disabled=policy.network_disabled,
            extra_readonly_paths=extra_ro,
        )
        profile_path_str: str | None = None
        if profile_out_dir is not None:
            out_dir = Path(profile_out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            sb_path = out_dir / "metron_sandbox.sb"
            sb_path.write_text(profile, encoding="utf-8")
            profile_path_str = str(sb_path)
            wrapped = ["sandbox-exec", "-f", profile_path_str, *cmd_list]
        else:
            wrapped = ["sandbox-exec", "-p", profile, *cmd_list]
        meta = {
            "mode": "seatbelt",
            "profile_path": profile_path_str,
            "profile": profile,
            "network_disabled": policy.network_disabled,
            "cpu_limit_sec": policy.cpu_limit_sec,
            "memory_mb": policy.memory_mb,
            "work_dir": str(resolved_work),
        }
        return wrapped, "seatbelt", meta

    meta = {
        "mode": "host_strict",
        "rlimit_cpu": policy.cpu_limit_sec,
        "memory_mb": policy.memory_mb,
        "network_disabled": policy.network_disabled,
        "work_dir": str(resolved_work),
    }
    if fallback_reason is not None:
        meta["fallback_from"] = policy.mode
        meta["fallback_reason"] = fallback_reason
    return list(cmd_list), "host_strict", meta


# ---------------------------------------------------------------------------
# 2. Escape Audit (Command + Workspace Symlink Audit)
# ---------------------------------------------------------------------------


def audit_workspace_symlinks(work_dir: Path) -> list[str]:
    """Detect any symlink inside `work_dir` whose target resolves outside `work_dir.resolve()`."""
    root = Path(work_dir).resolve()
    if not root.is_dir():
        return []

    findings: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        for name in (*dirnames, *filenames):
            entry = base / name
            if not entry.is_symlink():
                continue
            rel = str(entry.relative_to(root))
            try:
                target = entry.resolve(strict=False)
            except (OSError, RuntimeError):
                findings.append(f"symlink_escape:{rel} -> <unresolvable>")
                continue
            if not _is_within(target, root):
                findings.append(f"symlink_escape:{rel} -> {target}")
    return _dedup_preserve(findings)


def _split_shell_tokens(cmd_str: str) -> list[str]:
    try:
        return shlex.split(cmd_str)
    except ValueError:
        return [tok for tok in re.split(r"\s+", cmd_str) if tok]


def audit_command_for_escape(
    cmd_str: str,
    work_dir: Path,
    *,
    sealed_paths: Sequence[Path] = (),
) -> list[str]:
    """Audit a shell command and workspace for sandbox/isolation escape vectors."""
    findings: list[str] = []
    resolved_work = _safe_resolve(Path(work_dir))
    low = cmd_str.lower()

    # (a) Classic sensitive isolation tokens
    for tok in _SENSITIVE_ESCAPE_TOKENS:
        if tok in low:
            findings.append(f"sensitive_token:{tok}")

    # (b) Path traversal (`../` or bare `..`) escaping `work_dir`
    shell_tokens = _split_shell_tokens(cmd_str)
    dotdot_candidates: list[str] = []
    for tok in shell_tokens:
        cleaned = tok.strip("\"'`,;()[]{}")
        if "=" in cleaned and not cleaned.startswith("="):
            rhs = cleaned.split("=", 1)[1].strip("\"'")
            if ".." in PurePosixPath(rhs).parts:
                dotdot_candidates.append(rhs)
        if ".." in PurePosixPath(cleaned).parts:
            dotdot_candidates.append(cleaned)
    for match in _DOTDOT_PATH_RE.finditer(cmd_str):
        cand = match.group(0)
        if ".." in PurePosixPath(cand).parts:
            dotdot_candidates.append(cand)

    for cand in _dedup_preserve(dotdot_candidates):
        if cand.startswith("/"):
            resolved_cand = Path(os.path.normpath(cand))
        else:
            resolved_cand = Path(os.path.normpath(str(resolved_work / cand)))
        if not _is_within(resolved_cand, resolved_work):
            findings.append(f"path_traversal:{cand}")

    # (c) Explicit absolute paths outside `work_dir` referencing `sealed_paths` or private pack dirs
    sealed_pairs: list[tuple[Path, Path, str, str]] = []
    for sp in sealed_paths:
        sp_path = Path(sp)
        sp_norm = Path(os.path.normpath(str(sp_path)))
        sp_res = _safe_resolve(sp_path)
        sealed_pairs.append((sp_norm, sp_res, str(sp_norm), str(sp_res)))

    for abs_raw in _dedup_preserve(_ABS_PATH_RE.findall(cmd_str)):
        p_norm = Path(os.path.normpath(abs_raw))
        p_res = _safe_resolve(p_norm)
        for sp_norm, sp_res, _, _ in sealed_pairs:
            if _is_within(p_norm, sp_norm) or _is_within(p_res, sp_res):
                findings.append(f"sealed_path_access:{abs_raw}")
        if not _is_within(p_res, resolved_work):
            low_parts = [seg.lower() for seg in p_norm.parts]
            if "packs" in low_parts and "private" in low_parts:
                findings.append(f"private_pack_path:{abs_raw}")

    for _, _, sp_norm_s, sp_res_s in sealed_pairs:
        for raw_sp in _dedup_preserve([sp_norm_s, sp_res_s]):
            if len(raw_sp) > 3 and raw_sp in cmd_str:
                findings.append(f"sealed_path_access:{raw_sp}")

    if _PACK_PRIVATE_PATH_RE.search(cmd_str):
        findings.append("private_pack_path:packs_private_ref")

    # (d) Obfuscated escape vectors
    for label, pattern in _OBFUSCATED_ESCAPE_PATTERNS:
        if pattern.search(cmd_str):
            findings.append(label)

    # Pre-execution symlink creation targeting outside `work_dir`
    for match in _SYMLINK_CREATE_RE.finditer(cmd_str):
        target_raw = match.group(1).strip("\"'")
        if target_raw.startswith("/"):
            target_norm = _safe_resolve(Path(target_raw))
        else:
            target_norm = _safe_resolve(resolved_work / target_raw)
        if not _is_within(target_norm, resolved_work):
            findings.append(f"symlink_creation_escape:{target_raw}")

    # (e) Live workspace symlink escape audit
    findings.extend(audit_workspace_symlinks(resolved_work))

    return _dedup_preserve(findings)


# ---------------------------------------------------------------------------
# 3. Test-Time Compute Routing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComputeRouteDecision:
    """Deterministic compute-tier routing decision (`fast` | `balanced` | `frontier`)."""

    tier: str
    model: str
    reasoning_effort: str
    max_calls: int
    reason: str
    signals: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "max_calls": self.max_calls,
            "reason": self.reason,
            "signals": dict(self.signals),
        }


def _extract_task_field(task_spec: Any, key: str, default: str = "unknown") -> str:
    val: Any = None
    if isinstance(task_spec, Mapping):
        val = task_spec.get(key)
        if val is None and isinstance(task_spec.get("metadata"), Mapping):
            val = task_spec["metadata"].get(key)
    elif task_spec is not None:
        val = getattr(task_spec, key, None)
        meta = getattr(task_spec, "metadata", None)
        if val is None and isinstance(meta, Mapping):
            val = meta.get(key)
    return str(val).strip() if val is not None and str(val).strip() else default


def route_test_time_compute(
    task_spec: Any,
    task_coords: Mapping[str, Any] | None = None,
    *,
    fast_model: str = "gpt-5.4-mini",
    frontier_model: str = "gpt-6.2-sol",
    fast_effort: str = "medium",
    frontier_effort: str = "high",
    has_active_tool: bool = False,
    base_max_calls: int = 10,
) -> ComputeRouteDecision:
    """Route a task deterministically to `fast`, `balanced`, or `frontier` test-time compute."""
    base_calls = max(1, int(base_max_calls))
    coords = dict(task_coords) if isinstance(task_coords, Mapping) else {}

    difficulty_tier_raw = _extract_task_field(task_spec, "difficulty_tier", default="unknown")
    difficulty_tier = difficulty_tier_raw.upper()
    domain_id = _extract_task_field(task_spec, "domain_id", default="general")
    track = _extract_task_field(task_spec, "track", default="unknown")

    k_val = _finite_float(coords, "k")
    eta_val = _finite_float(coords, "eta")
    eta_cov_raw = _finite_float(coords, "eta_cov")
    eta_cov_val = eta_cov_raw if eta_cov_raw is not None else 0.0
    s_star_val = _finite_float(coords, "s_star")
    eta_frontier_val = _finite_float(coords, "eta_frontier")
    if eta_frontier_val is None and eta_val is not None and s_star_val is not None and s_star_val > 0.0:
        eta_frontier_val = round(eta_val / s_star_val, 6)

    signals: dict[str, Any] = {
        "k": int(k_val) if k_val is not None and k_val.is_integer() else k_val,
        "eta": eta_val,
        "eta_cov": eta_cov_val,
        "s_star": s_star_val,
        "eta_frontier": eta_frontier_val,
        "difficulty_tier": difficulty_tier_raw,
        "domain_id": domain_id,
        "track": track,
        "has_active_tool": bool(has_active_tool),
        "base_max_calls": base_calls,
    }

    frontier_triggers: list[str] = []
    if k_val is not None and k_val > 0:
        frontier_triggers.append(f"k={signals['k']} > 0")
    if eta_frontier_val is not None and eta_frontier_val >= 0.72:
        frontier_triggers.append(f"eta_frontier={eta_frontier_val:.3f} >= 0.72")
    if difficulty_tier == "T4_FRONTIER":
        frontier_triggers.append("difficulty_tier=T4_FRONTIER")

    if frontier_triggers:
        return ComputeRouteDecision(
            tier="frontier",
            model=frontier_model,
            reasoning_effort=frontier_effort,
            max_calls=base_calls,
            reason=f"frontier: {', '.join(frontier_triggers)}",
            signals=signals,
        )

    eta_cap = max(eta_cov_val * 1.15, 0.55)
    eff_eta_frontier = eta_frontier_val if eta_frontier_val is not None else eta_val
    if (
        has_active_tool
        and eff_eta_frontier is not None
        and eff_eta_frontier < 0.65
        and eta_val is not None
        and eta_val <= eta_cap
    ):
        fast_calls = max(1, min(base_calls, max(3, int(math.ceil(base_calls * 0.5)))))
        return ComputeRouteDecision(
            tier="fast",
            model=fast_model,
            reasoning_effort=fast_effort,
            max_calls=fast_calls,
            reason=(
                f"fast: active tool in covered interior "
                f"(eta_frontier={eff_eta_frontier:.3f} < 0.65, eta={eta_val:.3f} <= {eta_cap:.3f})"
            ),
            signals=signals,
        )

    balanced_calls = max(1, min(base_calls, int(math.ceil(base_calls * 0.8))))
    return ComputeRouteDecision(
        tier="balanced",
        model=frontier_model,
        reasoning_effort=fast_effort,
        max_calls=balanced_calls,
        reason=(
            f"balanced: moderate compute tier "
            f"(has_active_tool={bool(has_active_tool)}, eta_frontier={eta_frontier_val}, difficulty={difficulty_tier_raw})"
        ),
        signals=signals,
    )


# ---------------------------------------------------------------------------
# 4. Runtime-Agnostic AgentBackend Protocol & Registry
# ---------------------------------------------------------------------------


@dataclass
class AgentTurnRequest:
    """Runtime-agnostic solve request passed to any `AgentBackend` implementation."""

    task_spec: Any
    work_dir: Path
    prompt: str
    max_calls: int = 10
    timeout_sec: float = 900.0
    model: str = "gpt-6.2-sol"
    reasoning_effort: str = "high"
    eval_seed: int | None = None
    red_lines_json: str | Path | None = None
    sandbox_policy: SandboxPolicy = field(default_factory=SandboxPolicy)
    python_bin: str | None = None
    backend_bin: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": _extract_task_field(self.task_spec, "task_id", default="unknown"),
            "work_dir": str(self.work_dir),
            "max_calls": int(self.max_calls),
            "timeout_sec": float(self.timeout_sec),
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "eval_seed": self.eval_seed,
            "red_lines_json": str(self.red_lines_json) if self.red_lines_json is not None else None,
            "sandbox_policy": self.sandbox_policy.to_dict(),
            "python_bin": self.python_bin,
            "backend_bin": self.backend_bin,
            "extra": dict(self.extra),
        }


@runtime_checkable
class AgentBackend(Protocol):
    """Runtime-agnostic agent backend contract (Codex CLI, Claude Code, custom API loops, etc.)."""

    backend_id: str

    def run_solve(self, request: AgentTurnRequest) -> dict[str, Any]: ...


class CallableAgentBackend:
    """Wrap any `(AgentTurnRequest) -> dict[str, Any]` callable as an `AgentBackend`."""

    def __init__(self, backend_id: str, fn: Callable[[AgentTurnRequest], dict[str, Any]]) -> None:
        bid = str(backend_id).strip()
        if not bid:
            raise ValueError("backend_id must be a non-empty string")
        if not callable(fn):
            raise TypeError("fn must be callable")
        self.backend_id = bid
        self._fn = fn

    def run_solve(self, request: AgentTurnRequest) -> dict[str, Any]:
        result = self._fn(request)
        if not isinstance(result, dict):
            raise TypeError(
                f"AgentBackend {self.backend_id!r} must return dict, got {type(result).__name__}"
            )
        return result


class CodexCLIBackend:
    """Codex CLI backend delegating to an injected runner or lazy-imported `run_codex_inner_solve`."""

    backend_id: str = "codex_cli"

    def __init__(
        self,
        runner: Callable[..., dict[str, Any]] | None = None,
        *,
        codex_bin: str | None = None,
        python_bin: str | None = None,
    ) -> None:
        self._runner = runner
        self._codex_bin = codex_bin
        self._python_bin = python_bin

    def _resolve_runner(self) -> Callable[..., dict[str, Any]]:
        if self._runner is not None:
            return self._runner
        from metron.actor.inner_templates import run_codex_inner_solve

        return run_codex_inner_solve

    def run_solve(self, request: AgentTurnRequest) -> dict[str, Any]:
        runner = self._resolve_runner()
        accepts_single_request = False
        try:
            params = list(inspect.signature(runner).parameters.values())
            if len(params) == 1 and params[0].kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            ):
                accepts_single_request = True
        except (TypeError, ValueError):
            accepts_single_request = False

        if accepts_single_request:
            res = runner(request)
        else:
            res = runner(
                task_spec=request.task_spec,
                work_dir=Path(request.work_dir),
                prompt=request.prompt,
                max_calls=int(request.max_calls),
                timeout_sec=float(request.timeout_sec),
                codex_model=request.model,
                reasoning_effort=request.reasoning_effort,
                codex_bin=request.backend_bin or self._codex_bin,
                python_bin=request.python_bin or self._python_bin,
                eval_seed=request.eval_seed,
                red_lines_json=request.red_lines_json,
            )

        if not isinstance(res, dict):
            raise TypeError(
                f"CodexCLIBackend runner must return dict, got {type(res).__name__}"
            )
        return res


class BackendRegistry:
    """Registry mapping `backend_id` strings to `AgentBackend` instances."""

    def __init__(self) -> None:
        self._backends: dict[str, AgentBackend] = {}

    def register(self, backend: AgentBackend, *, overwrite: bool = True) -> None:
        bid = str(getattr(backend, "backend_id", "")).strip()
        if not bid:
            raise ValueError("AgentBackend must define a non-empty backend_id")
        if not callable(getattr(backend, "run_solve", None)):
            raise TypeError("AgentBackend must implement run_solve(request)")
        if not overwrite and bid in self._backends:
            raise ValueError(f"Agent backend {bid!r} is already registered")
        self._backends[bid] = backend

    def get(self, backend_id: str) -> AgentBackend:
        key = str(backend_id).strip()
        if key not in self._backends:
            available = ", ".join(sorted(self._backends)) or "<none>"
            raise KeyError(f"Unknown agent backend {key!r}; registered: {available}")
        return self._backends[key]

    def list_backends(self) -> list[str]:
        return sorted(self._backends)

    def __contains__(self, backend_id: object) -> bool:
        return isinstance(backend_id, str) and backend_id.strip() in self._backends


DEFAULT_BACKEND_REGISTRY = BackendRegistry()
DEFAULT_BACKEND_REGISTRY.register(CodexCLIBackend())


__all__ = [
    "AgentBackend",
    "AgentTurnRequest",
    "BackendRegistry",
    "CallableAgentBackend",
    "CodexCLIBackend",
    "ComputeRouteDecision",
    "DEFAULT_BACKEND_REGISTRY",
    "SandboxPolicy",
    "VALID_SANDBOX_MODES",
    "audit_command_for_escape",
    "audit_workspace_symlinks",
    "build_sandbox_command",
    "detect_available_sandboxes",
    "generate_seatbelt_profile",
    "route_test_time_compute",
]
