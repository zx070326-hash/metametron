"""Layer 5 Semantic AST/Contract Patch Signatures & Contextual Bandit Surgery Router (`<= 210` lines).

Upgrades `SIM Casebook` from byte-level hashes & flat text reminders to an active control module:
  1. `compute_semantic_patch_signature`: hashes noise-invariant AST skeletons (`tool_synthesis`) and canonical
     DNF hyper-box `SKILL.md` contracts (`box_algebra`) so variable-renamed / reformatted dead-end patches are
     mechanically intercepted at `0` Oracle cost.
  2. `CasebookBanditRouter`: maintains Beta-Bernoulli posteriors + UCB1 exploration scores per `(recurring_problem,
     surgery_action)` across `archive/casebook.jsonl`, shifting `Outer-Harness` away from repeatedly falsified
     operator families toward higher-posterior orthogonal surgeries.
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
import hashlib
import math
import random
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from metron.actor.skill_contract import parse_and_validate_skill_md
from metron.actor.tool_synthesis import structural_skeleton_fingerprint
from metron.dualpack.casebook import Casebook
from metron.verifier.box_algebra import parse_dnf_boxes

SURGERY_ACTIONS: tuple[str, ...] = (
    "compile_scratch_to_tool_and_reverse_slim_skill",
    "refine_skill_when_predicate",
    "tighten_skill_contract_and_falsify_if",
    "propose_orthogonal_skill_or_tool",
    "calibrate_t1_surrogate_tool",
    "project_t2_feasible_policy",
    "optimize_t3_multiobjective_policy",
)

_CMP_TOK_RE = re.compile(r"(<=|>=|==|!=|<|>)")


@dataclass(frozen=True)
class SemanticPatchSignature:
    """Variable-name, comment, whitespace, and predicate-order invariant signature of an Outer edit."""

    semantic_digest: str
    substrates: tuple[str, ...]
    py_skeletons: tuple[str, ...]
    skill_signatures: tuple[str, ...]
    coordinate_band: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "substrates": list(self.substrates),
            "py_skeletons": list(self.py_skeletons),
            "skill_signatures": list(self.skill_signatures),
        }


def _py_semantic_tokens(src: str, rel_path: str = "") -> list[str]:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return [f"raw_err:{rel_path}:{hashlib.sha256(src.strip().encode('utf-8')).hexdigest()[:12]}"]
    fps: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name != "self_test":
            info = structural_skeleton_fingerprint(node)
            if info is not None:
                fps.append(f"fn:{info[0]}:{info[1]}")
    if fps:
        return sorted(fps)
    # Stub or constant-only module without computational helpers: preserve module identity so distinct stubs never collide
    return [f"stub:{rel_path}:{hashlib.sha256(src.strip().encode('utf-8')).hexdigest()[:12]}"]


def _skill_semantic_token(md_text: str) -> str:
    sk, _ = parse_and_validate_skill_md(md_text)
    if sk is None:
        norm = " ".join(ln.strip().lower() for ln in md_text.splitlines() if ln.strip() and not ln.strip().startswith("#"))
        return f"invalid_sk:{hashlib.sha256(norm.encode('utf-8')).hexdigest()[:12]}"
    try:
        boxes = parse_dnf_boxes(sk.when_expr)
        when_canon = " | ".join(sorted(b.to_expr() for b in boxes)) if boxes else "False"
    except Exception:
        when_canon = " ".join(sk.when_expr.strip().split())
    fals_ops = ",".join(_CMP_TOK_RE.findall(sk.falsify_if))
    tools = ",".join(sorted(Path(t).name for t in sk.tools_used))
    payload = f"when={when_canon};fops={fals_ops};tools={tools}"
    return f"sk:{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


def compute_semantic_patch_signature(
    baseline: Mapping[str, bytes],
    current: Mapping[str, bytes],
    *,
    coordinate_band: str = "",
) -> SemanticPatchSignature:
    """Compute AST-skeleton & DNF-box invariant semantic patch signature across modified branch assets."""
    substrates: set[str] = set()
    py_skels: list[str] = []
    sk_sigs: list[str] = []
    misc_tokens: list[str] = []

    for rel in sorted(set(baseline) | set(current)):
        if rel == "meta.json" or rel.endswith("__init__.py"):
            continue
        b_old, b_new = baseline.get(rel), current.get(rel)
        if b_old == b_new:
            continue
        top = rel.split("/", 1)[0]
        substrates.add(top if top in ("tools", "policies", "skills") else Path(rel).stem)
        if b_new is None:
            misc_tokens.append(f"del:{top}")
            continue
        txt = b_new.decode("utf-8", errors="ignore")
        if rel.endswith(".py"):
            py_skels.extend(f"{top}:{tok}" for tok in _py_semantic_tokens(txt, rel))
        elif top == "skills" and rel.endswith(".md"):
            sk_sigs.append(_skill_semantic_token(txt))
        else:
            words = sorted(set(re.findall(r"[a-z0-9_]{3,}", txt.lower())))
            misc_tokens.append(f"{top}:{hashlib.sha256(' '.join(words).encode('utf-8')).hexdigest()[:12]}")

    if not substrates and not py_skels and not sk_sigs and not misc_tokens:
        return SemanticPatchSignature("noop", (), (), (), coordinate_band)

    subs_t = tuple(sorted(substrates))
    pys_t = tuple(sorted(set(py_skels)))
    sks_t = tuple(sorted(set(sk_sigs)))
    raw = "|".join([",".join(subs_t), ",".join(pys_t), ",".join(sks_t), ",".join(sorted(misc_tokens)), str(coordinate_band)])
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]
    return SemanticPatchSignature(digest, subs_t, pys_t, sks_t, coordinate_band)


class CasebookBanditRouter:
    """Empirical Beta-Bernoulli + UCB1 contextual surgery router backed by `archive/casebook.jsonl`."""

    def __init__(self, casebook_path: str | Path, *, ucb_c: float = 0.45) -> None:
        self.casebook_path = Path(casebook_path)
        self.ucb_c = float(ucb_c)

    def action_posteriors(self, recurring_problem: str, *, domain_id: str = "*") -> dict[str, dict[str, float]]:
        stats: dict[str, dict[str, float]] = {
            act: {"alpha": 1.0, "beta": 1.0, "trials": 0.0, "passes": 0.0, "falsified": 0.0}
            for act in SURGERY_ACTIONS
        }
        if not self.casebook_path.is_file():
            return stats
        cb = Casebook(self.casebook_path)
        for entry in cb.by_problem(recurring_problem):
            ctx = dict(entry.get("context") or {})
            e_dom = str(ctx.get("domain_id") or "*")
            weight = 1.0 if (domain_id in ("", "*") or e_dom in ("", "*") or e_dom == domain_id) else 0.4
            act = str(ctx.get("surgery_action") or "")
            if act not in stats:
                continue
            for out in (entry.get("outcomes") or ()):
                verd = str(out.get("verdict") or "")
                st = stats[act]
                if verd == "pass":
                    st["alpha"] += 1.0 * weight
                    st["trials"] += weight
                    st["passes"] += 1.0
                elif verd == "indeterminate":
                    st["alpha"] += 0.5 * weight
                    st["beta"] += 0.5 * weight
                    st["trials"] += weight
                elif verd in ("falsified", "not_met", "infra_failed"):
                    st["beta"] += 1.0 * weight
                    st["trials"] += weight
                    st["falsified"] += 1.0
        return stats

    def recommend_surgery(
        self,
        recurring_problem: str,
        default_prescription: Mapping[str, Any],
        *,
        domain_id: str = "*",
        certificate: Mapping[str, Any] | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Rank surgery actions via UCB1 (or seeded Thompson sampling) + structural prior boost."""
        default_act = str(default_prescription.get("action") or "")
        verdict = str((certificate or {}).get("verdict") or "")
        if not default_act or default_act not in SURGERY_ACTIONS:
            if verdict == "REJECTED_T2_TASTE":
                default_act = "project_t2_feasible_policy"
            elif verdict == "REJECTED_T3_PREF":
                default_act = "optimize_t3_multiobjective_policy"
            else:
                default_act = "calibrate_t1_surrogate_tool"

        post = self.action_posteriors(recurring_problem, domain_id=domain_id)
        total_n = sum(v["trials"] for v in post.values())
        rng = random.Random(seed) if seed is not None else None
        ranked: list[tuple[float, str, dict[str, float]]] = []
        for idx, act in enumerate(SURGERY_ACTIONS):
            st = post[act]
            a, b, n = st["alpha"], st["beta"], st["trials"]
            mean = a / (a + b)
            explore = self.ucb_c * math.sqrt(math.log(total_n + 2.0) / (n + 1.0))
            sample = rng.betavariate(a, b) if rng is not None else (mean + explore)
            prior_boost = 0.22 if act == default_act else 0.0
            # Penalize actions repeatedly falsified with zero passes
            fail_penalty = 0.18 * min(st["falsified"], 3.0) if (st["passes"] == 0.0 and st["falsified"] >= 2.0) else 0.0
            score = round(sample + prior_boost - fail_penalty - idx * 1e-6, 6)
            ranked.append((score, act, st))
        ranked.sort(key=lambda x: x[0], reverse=True)
        top_score, top_act, top_st = ranked[0]
        sub_map = {
            "compile_scratch_to_tool_and_reverse_slim_skill": "tools",
            "calibrate_t1_surrogate_tool": "tools",
            "project_t2_feasible_policy": "policies",
            "optimize_t3_multiobjective_policy": "policies",
        }
        return {
            **dict(default_prescription),
            "action": top_act,
            "target_substrate": sub_map.get(top_act, str(default_prescription.get("target_substrate") or "skills")),
            "bandit_score": top_score,
            "bandit_shifted_from_default": top_act != default_act,
            "posterior_mean": round(top_st["alpha"] / (top_st["alpha"] + top_st["beta"]), 4),
            "ranking": [{"action": a, "score": s, "trials": int(d["trials"]), "falsified": int(d["falsified"])} for s, a, d in ranked[:3]],
        }
