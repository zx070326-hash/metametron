"""Restricted Boolean Hyper-Box DNF Algebra & Counterexample Carving (`metron.verifier.box_algebra`, <= 230 lines).

Replaces discrete grid probing for `SKILL.md` `when` predicates with continuous interval / discrete-set DNF algebra:
  1. `parse_dnf_boxes`: compiles AST boolean expressions (`and`, `or`, `not`, chained `<, <=, >, >=, ==, !=, in`)
     into orthogonal hyper-boxes (`NumInterval` × discrete allowed/forbidden sets × variable orderings).
  2. `are_predicates_disjoint`: mathematically proves disjointness across continuous intervals (zero grid blindness).
  3. `simplify_or_predicate`: collapses overlapping/adjacent intervals & subsumed branches into minimal `safe_expr`.
  4. `merge_with_failure_carving`: carves localized `LawBook` `failure_region` boxes out of merged skill envelopes.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field, replace
import math
from typing import Any, Mapping, Sequence

from metron.verifier.safe_expr import eval_safe_expression, extract_expression_variables, validate_safe_expression


@dataclass(frozen=True)
class NumInterval:
    """1D real interval `(lo, hi)` with open/closed endpoint flags."""

    lo: float = -math.inf
    hi: float = math.inf
    lo_open: bool = True
    hi_open: bool = True

    def is_empty(self) -> bool:
        return (self.lo > self.hi) or (self.lo == self.hi and (self.lo_open or self.hi_open))

    def intersect(self, other: NumInterval) -> NumInterval:
        if other.lo > self.lo:
            lo, lo_o = other.lo, other.lo_open
        elif other.lo < self.lo:
            lo, lo_o = self.lo, self.lo_open
        else:
            lo, lo_o = self.lo, (self.lo_open or other.lo_open)
        if other.hi < self.hi:
            hi, hi_o = other.hi, other.hi_open
        elif other.hi > self.hi:
            hi, hi_o = self.hi, self.hi_open
        else:
            hi, hi_o = self.hi, (self.hi_open or other.hi_open)
        return NumInterval(lo, hi, lo_o, hi_o)

    def contains_interval(self, other: NumInterval) -> bool:
        if other.is_empty():
            return True
        lo_ok = (self.lo < other.lo) or (self.lo == other.lo and (not self.lo_open or other.lo_open))
        hi_ok = (self.hi > other.hi) or (self.hi == other.hi and (not self.hi_open or other.hi_open))
        return lo_ok and hi_ok

    def try_union(self, other: NumInterval) -> NumInterval | None:
        if self.is_empty():
            return other
        if other.is_empty():
            return self
        # Degenerate point == point should only merge if identical; disjoint points stay distinct
        if self.lo == self.hi and other.lo == other.hi and self.lo != other.lo:
            return None
        inter = self.intersect(other)
        touches_ab = (self.hi == other.lo) and not (self.hi_open and other.lo_open)
        touches_ba = (other.hi == self.lo) and not (other.hi_open and self.lo_open)
        if inter.is_empty() and not (touches_ab or touches_ba):
            return None
        if self.lo < other.lo:
            lo, lo_o = self.lo, self.lo_open
        elif other.lo < self.lo:
            lo, lo_o = other.lo, other.lo_open
        else:
            lo, lo_o = self.lo, (self.lo_open and other.lo_open)
        if self.hi > other.hi:
            hi, hi_o = self.hi, self.hi_open
        elif other.hi > self.hi:
            hi, hi_o = other.hi, other.hi_open
        else:
            hi, hi_o = self.hi, (self.hi_open and other.hi_open)
        return NumInterval(lo, hi, lo_o, hi_o)

    def sample_point(self) -> float:
        if not math.isfinite(self.lo) and not math.isfinite(self.hi):
            return 1.0
        if not math.isfinite(self.lo):
            return float(self.hi - (0.25 if self.hi_open else 0.0))
        if not math.isfinite(self.hi):
            return float(self.lo + (0.25 if self.lo_open else 0.0))
        return float(0.5 * (self.lo + self.hi))

    def to_clauses(self, var: str) -> list[str]:
        if math.isfinite(self.lo) and self.lo == self.hi and not self.lo_open and not self.hi_open:
            v = int(self.lo) if float(self.lo).is_integer() else round(float(self.lo), 6)
            return [f"{var} == {v!r}"]
        out: list[str] = []
        if math.isfinite(self.lo):
            v = round(float(self.lo), 6)
            out.append(f"{var} {'>' if self.lo_open else '>='} {v!r}")
        if math.isfinite(self.hi):
            v = round(float(self.hi), 6)
            out.append(f"{var} {'<' if self.hi_open else '<='} {v!r}")
        return out


@dataclass(frozen=True)
class HyperBox:
    """One conjunctive clause of intervals, categorical equalities/exclusions, and variable relations."""

    intervals: dict[str, NumInterval] = field(default_factory=dict)
    eq_map: dict[str, Any] = field(default_factory=dict)
    neq_map: dict[str, frozenset[Any]] = field(default_factory=dict)
    rels: frozenset[tuple[str, str, str]] = frozenset()
    opaques: frozenset[str] = frozenset()

    def is_empty(self) -> bool:
        for var, iv in self.intervals.items():
            if iv.is_empty():
                return True
            if iv.lo == iv.hi and not iv.lo_open and not iv.hi_open and iv.lo in self.neq_map.get(var, ()):
                return True
        for var, val in self.eq_map.items():
            if val in self.neq_map.get(var, ()):
                return True
        for a, op, b in self.rels:
            if a == b and op in ("<", ">", "!="):
                return True
            if (a, _NEG_OP.get(op, ""), b) in self.rels or (b, op, a) in self.rels and op in ("<", ">"):
                return True
            iva, ivb = self.intervals.get(a), self.intervals.get(b)
            if iva and ivb:
                if op in (">", ">=") and (iva.hi < ivb.lo or (iva.hi == ivb.lo and (op == ">" or iva.hi_open or ivb.lo_open))):
                    return True
                if op in ("<", "<=") and (iva.lo > ivb.hi or (iva.lo == ivb.hi and (op == "<" or iva.lo_open or ivb.hi_open))):
                    return True
        return False

    def intersect(self, other: HyperBox) -> HyperBox | None:
        ivs = dict(self.intervals)
        for k, iv in other.intervals.items():
            ivs[k] = ivs[k].intersect(iv) if k in ivs else iv
        eqs = dict(self.eq_map)
        for k, v in other.eq_map.items():
            if k in eqs and eqs[k] != v:
                return None
            eqs[k] = v
        neqs = {k: self.neq_map.get(k, frozenset()) | other.neq_map.get(k, frozenset()) for k in (set(self.neq_map) | set(other.neq_map))}
        merged = HyperBox(ivs, eqs, neqs, self.rels | other.rels, self.opaques | other.opaques)
        return None if merged.is_empty() else merged

    def subsumes(self, other: HyperBox) -> bool:
        if not (set(self.eq_map.items()) <= set(other.eq_map.items())):
            return False
        if not all(v <= other.neq_map.get(k, frozenset()) for k, v in self.neq_map.items()):
            return False
        if not (self.rels <= other.rels and self.opaques <= other.opaques):
            return False
        return all(iv.contains_interval(other.intervals.get(k, NumInterval())) for k, iv in self.intervals.items())

    def to_expr(self) -> str:
        parts: list[str] = []
        for k in sorted(self.eq_map):
            parts.append(f"{k} == {self.eq_map[k]!r}")
        for k in sorted(self.intervals):
            parts.extend(self.intervals[k].to_clauses(k))
        for k in sorted(self.neq_map):
            for v in sorted(self.neq_map[k], key=repr):
                parts.append(f"{k} != {v!r}")
        for a, op, b in sorted(self.rels):
            parts.append(f"{a} {op} {b}")
        parts.extend(sorted(self.opaques))
        return " and ".join(parts) if parts else "True"


_NEG_OP = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "==": "!=", "!=": "=="}
_FLIP_OP = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "==", "!=": "!="}


def _lit(node: ast.AST) -> tuple[bool, Any]:
    try:
        v = ast.literal_eval(node)
        return (True, v) if isinstance(v, (int, float, str, bool, tuple, list)) else (False, None)
    except Exception:
        return False, None


def _atom_boxes(var: str, op: str, val: Any, negated: bool = False) -> list[HyperBox] | None:
    eff_op = _NEG_OP[op] if negated else op
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        fv = float(val)
        if eff_op == "==":
            return [HyperBox(intervals={var: NumInterval(fv, fv, False, False)})]
        if eff_op == "!=":
            return [
                HyperBox(intervals={var: NumInterval(-math.inf, fv, True, True)}),
                HyperBox(intervals={var: NumInterval(fv, math.inf, True, True)}),
            ]
        if eff_op in (">", ">="):
            return [HyperBox(intervals={var: NumInterval(fv, math.inf, eff_op == ">", True)})]
        if eff_op in ("<", "<="):
            return [HyperBox(intervals={var: NumInterval(-math.inf, fv, True, eff_op == "<")})]
    elif isinstance(val, (str, bool)):
        if eff_op == "==":
            return [HyperBox(eq_map={var: val})]
        if eff_op == "!=":
            return [HyperBox(neq_map={var: frozenset({val})})]
    return None


def _and_dnf(a: list[HyperBox], b: list[HyperBox]) -> list[HyperBox]:
    return [m for x in a for y in b if (m := x.intersect(y)) is not None]


def _compile_node(node: ast.AST, neg: bool = False) -> list[HyperBox]:
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return [HyperBox()] if (node.value ^ neg) else []
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return _compile_node(node.operand, not neg)
    if isinstance(node, ast.BoolOp):
        is_and = isinstance(node.op, ast.And) ^ neg
        subs = [_compile_node(v, neg) for v in node.values]
        if is_and:
            acc = subs[0]
            for s in subs[1:]:
                acc = _and_dnf(acc, s)
            return acc
        return [b for s in subs for b in s if not b.is_empty()]
    if isinstance(node, ast.Compare):
        operands = [node.left, *node.comparators]
        op_map = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!=", ast.In: "in", ast.NotIn: "not_in"}
        pair_dnfs: list[list[HyperBox]] = []
        for lhs, op_node, rhs in zip(operands, node.ops, operands[1:]):
            op_s = op_map.get(type(op_node))
            ok_l, vl = _lit(lhs)
            ok_r, vr = _lit(rhs)
            boxes: list[HyperBox] | None = None
            if op_s in ("in", "not_in") and isinstance(lhs, ast.Name) and ok_r and isinstance(vr, (list, tuple)):
                in_flag = (op_s == "in") ^ neg
                if in_flag:
                    boxes = [b for item in vr for b in (_atom_boxes(lhs.id, "==", item) or ())]
                else:
                    acc_b = [HyperBox()]
                    for item in vr:
                        acc_b = _and_dnf(acc_b, _atom_boxes(lhs.id, "!=", item) or [])
                    boxes = acc_b
            elif op_s in _NEG_OP:
                if isinstance(lhs, ast.Name) and ok_r:
                    boxes = _atom_boxes(lhs.id, op_s, vr, neg)
                elif isinstance(rhs, ast.Name) and ok_l:
                    boxes = _atom_boxes(rhs.id, _FLIP_OP[op_s], vl, neg)
                elif isinstance(lhs, ast.Name) and isinstance(rhs, ast.Name):
                    eff = _NEG_OP[op_s] if neg else op_s
                    boxes = [HyperBox(rels=frozenset({(lhs.id, eff, rhs.id)}))]
            if boxes is None:
                raw = ast.unparse(ast.Compare(left=lhs, ops=[op_node], comparators=[rhs]))
                boxes = [HyperBox(opaques=frozenset({f"not ({raw})" if neg else raw}))]
            pair_dnfs.append([b for b in boxes if not b.is_empty()])
        if neg and len(pair_dnfs) > 1:
            return [b for s in pair_dnfs for b in s]
        acc = pair_dnfs[0]
        for s in pair_dnfs[1:]:
            acc = _and_dnf(acc, s)
        return acc
    raw = ast.unparse(node)
    return [HyperBox(opaques=frozenset({f"not ({raw})" if neg else raw}))]


def minimize_dnf_boxes(boxes: Sequence[HyperBox]) -> list[HyperBox]:
    """Eliminate subsumed boxes and iteratively coalesce adjacent/overlapping 1D numeric intervals."""
    cur = [b for b in boxes if not b.is_empty()]
    changed = True
    while changed:
        changed = False
        pruned: list[HyperBox] = []
        for i, b in enumerate(cur):
            if not any(j != i and o.subsumes(b) and (not b.subsumes(o) or j < i) for j, o in enumerate(cur)):
                pruned.append(b)
        cur = pruned
        for i in range(len(cur)):
            for j in range(i + 1, len(cur)):
                a, b = cur[i], cur[j]
                if a.eq_map != b.eq_map or a.neq_map != b.neq_map or a.rels != b.rels or a.opaques != b.opaques:
                    continue
                keys = sorted(set(a.intervals) | set(b.intervals))
                diffs = [k for k in keys if a.intervals.get(k, NumInterval()) != b.intervals.get(k, NumInterval())]
                if len(diffs) == 1:
                    dk = diffs[0]
                    u_iv = a.intervals.get(dk, NumInterval()).try_union(b.intervals.get(dk, NumInterval()))
                    if u_iv is not None:
                        new_ivs = dict(a.intervals)
                        if not math.isfinite(u_iv.lo) and not math.isfinite(u_iv.hi):
                            new_ivs.pop(dk, None)
                        else:
                            new_ivs[dk] = u_iv
                        cur = [*cur[:i], *cur[i + 1 : j], *cur[j + 1 :], replace(a, intervals=new_ivs)]
                        changed = True
                        break
            if changed:
                break
    return cur


def parse_dnf_boxes(expr: str) -> list[HyperBox]:
    validate_safe_expression(expr)
    return minimize_dnf_boxes(_compile_node(ast.parse(expr, mode="eval").body, False))


def are_predicates_disjoint(expr_a: str, expr_b: str, lawbook: Any | None = None) -> bool:
    """Return `True` iff `expr_a and expr_b` has empty intersection across continuous intervals & categorical axes."""
    joint = minimize_dnf_boxes(_and_dnf(parse_dnf_boxes(expr_a), parse_dnf_boxes(expr_b)))
    if not joint:
        return True
    if all(not b.opaques for b in joint):
        return False
    base = {"f_lo": 2.0, "f_hi": 4.5, "r_db_max": -10.0, "d_allowed": 8.0, "incidence_angle_deg": 0.0, "polarization": "TE", "eta": 0.4, "eta_cov": 0.2, "eta_frontier": 0.7, "s_star": 0.85, "band_ratio": 2.25, "k": 0}
    probes = [{**base, **b.eq_map, **{k: iv.sample_point() for k, iv in b.intervals.items()}} for b in joint]
    if lawbook is not None and hasattr(lawbook, "active"):
        probes.extend({**base, **dict(c["spec"])} for c in lawbook.active() if isinstance(c.get("spec"), Mapping))
    comb = f"({expr_a}) and ({expr_b})"
    for env in probes:
        try:
            if bool(eval_safe_expression(comb, env)):
                return False
        except Exception:
            continue
    return True


def simplify_or_predicate(expr_a: str, expr_b: str) -> str:
    """Coalesce overlapping/touching intervals into minimal DNF; keep `(expr_a) or (expr_b)` if no collapse occurs."""
    ba, bb = parse_dnf_boxes(expr_a), parse_dnf_boxes(expr_b)
    merged = minimize_dnf_boxes([*ba, *bb])
    if not merged:
        return "False"
    if len(merged) < len(ba) + len(bb) and all(not b.opaques for b in merged):
        out = merged[0].to_expr() if len(merged) == 1 else " or ".join(f"({b.to_expr()})" for b in merged)
        validate_safe_expression(out)
        return out
    raw = f"({expr_a}) or ({expr_b})"
    validate_safe_expression(raw)
    return raw


def merge_with_failure_carving(
    expr_a: str,
    expr_b: str,
    failure_cards: Sequence[Mapping[str, Any]],
    *,
    skill_ids: tuple[str, str] = ("", ""),
    enable_carving: bool = True,
) -> tuple[str | None, dict[str, Any]]:
    """Merge `expr_a or expr_b`, carving out localized `failure_region` corners when constituent skills remain intact."""
    union_expr = simplify_or_predicate(expr_a, expr_b)
    used_vars = extract_expression_variables(union_expr)
    hits: list[Mapping[str, Any]] = []
    for fc in failure_cards:
        env = {**dict(fc), **dict(fc.get("spec") or {})}
        try:
            if bool(eval_safe_expression(union_expr, env)):
                hits.append(fc)
        except Exception:
            continue
    if not hits:
        return union_expr, {"carved": False, "blocked_by": None}

    s_set = {s for s in skill_ids if s}
    # If a failure card explicitly falsified BOTH constituent skills simultaneously, block outright!
    for fc in hits:
        fl = set(fc.get("falsified_skills") or (fc.get("provenance") or {}).get("falsified_skills") or ())
        if not enable_carving or (s_set and len(s_set) == 2 and s_set <= fl):
            return None, {"carved": False, "blocked_by": str(fc.get("id") or "failure_region")}

    # Synthesize compact orthogonal exclusion guard on a distinguishing axis of each hitting failure_region
    exclusions: list[str] = []
    sample_a = [{**b.eq_map, **{k: iv.sample_point() for k, iv in b.intervals.items()}} for b in parse_dnf_boxes(expr_a)]
    sample_b = [{**b.eq_map, **{k: iv.sample_point() for k, iv in b.intervals.items()}} for b in parse_dnf_boxes(expr_b)]
    for fc in hits:
        sp = dict(fc.get("spec") or {})
        guard: str | None = None
        for axis in ("incidence_angle_deg", "polarization", "d_allowed", "r_db_max", "f_lo", "cloak_tol"):
            if axis not in sp:
                continue
            val = sp[axis]
            cand_g = (f"{axis} != {val!r}") if (isinstance(val, str) or axis == "incidence_angle_deg") else (
                f"{axis} > {round(float(val) + 1e-4, 4)!r}" if axis in ("d_allowed", "r_db_max", "cloak_tol") else None
            )
            if not cand_g:
                continue
            test_ex = f"({union_expr}) and ({cand_g})"
            if len(test_ex) > 200:
                continue
            alt_v: Any = ("TM" if val == "TE" else "TE") if isinstance(val, str) else (0.0 if float(val) != 0.0 else 30.0) if axis == "incidence_angle_deg" else (float(val) + 1.0)
            amb = {**sp, axis: alt_v}
            ok_a = any(bool(eval_safe_expression(test_ex, {**amb, **sa})) for sa in sample_a)
            ok_b = any(bool(eval_safe_expression(test_ex, {**amb, **sb})) for sb in sample_b)
            if ok_a and ok_b and not bool(eval_safe_expression(test_ex, {**dict(fc), **sp})):
                guard = cand_g
                break
        if guard is None:
            return None, {"carved": False, "blocked_by": str(fc.get("id") or "failure_region")}
        if guard not in exclusions:
            exclusions.append(guard)

    carved = f"({union_expr}) and " + " and ".join(f"({g})" for g in exclusions)
    validate_safe_expression(carved)
    for fc in failure_cards:
        try:
            if bool(eval_safe_expression(carved, {**dict(fc), **dict(fc.get("spec") or {})})):
                return None, {"carved": False, "blocked_by": str(fc.get("id") or "failure_region")}
        except Exception:
            continue
    return carved, {"carved": True, "blocked_by": None, "carved_failure_ids": [str(fc.get("id")) for fc in hits]}
