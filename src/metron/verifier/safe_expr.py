"""AST-whitelisted deterministic pure expression evaluator for compiled predicates.

Guarantees zero side effects, zero imports, zero attribute/dunder escapes, and
bounded complexity for Tier-2 executable human-taste predicates (`op == "expr"`)
and Actor feasible-space projections.
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Any, Callable, Mapping

_SAFE_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "min": min,
    "max": max,
    "len": len,
    "sum": sum,
    "round": round,
    "int": int,
    "float": float,
    "bool": bool,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "fabs": math.fabs,
    "set": set,
    "sorted": sorted,
    "any": any,
    "all": all,
}

_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}

_CMP_OPS: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}

_ALLOWED_NODES: tuple[type[ast.AST], ...] = (
    ast.Expression,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.IfExp,
    ast.Call,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.List,
    ast.Tuple,
    ast.Set,
    ast.Subscript,
    ast.Slice,
    *tuple(_BIN_OPS.keys()),
    *tuple(_UNARY_OPS.keys()),
    *tuple(_CMP_OPS.keys()),
)

MAX_EXPRESSION_CHARS = 512
MAX_EXPRESSION_NODES = 128
MAX_POWER_EXPONENT = 12.0
MAX_INT_BIT_LENGTH = 256


def validate_safe_expression(expr: str) -> ast.Expression:
    """Parse and AST-validate a pure deterministic expression string.

    Raises `ValueError` on syntax errors, unsafe AST nodes (imports, attribute
    access, lambdas, comprehensions, assignments), unknown function calls, or
    excessive complexity.
    """
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("Expression must be a non-empty string.")
    if len(expr) > MAX_EXPRESSION_CHARS:
        raise ValueError(
            f"Expression exceeds max length ({len(expr)} > {MAX_EXPRESSION_CHARS})."
        )
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid expression syntax {expr!r}: {exc}") from exc

    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_EXPRESSION_NODES:
        raise ValueError(
            f"Expression AST exceeds node budget ({len(nodes)} > {MAX_EXPRESSION_NODES})."
        )

    for node in nodes:
        if not isinstance(node, _ALLOWED_NODES):
            raise ValueError(
                f"Disallowed AST construct {type(node).__name__} in pure expression {expr!r}."
            )
        if isinstance(node, ast.Name):
            if node.id.startswith("_"):
                raise ValueError(f"Dunder/private identifier {node.id!r} is forbidden.")
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
                fname = node.func.id if isinstance(node.func, ast.Name) else type(node.func).__name__
                raise ValueError(
                    f"Disallowed function call {fname!r} in expression; "
                    f"allowed={sorted(_SAFE_FUNCS)}."
                )
            if node.keywords:
                raise ValueError("Keyword arguments are disallowed in pure predicate expressions.")
    return tree


def extract_expression_variables(expr: str) -> tuple[str, ...]:
    """Return sorted external variable names referenced by a validated expression."""
    tree = validate_safe_expression(expr)
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in _SAFE_FUNCS:
            names.add(node.id)
    return tuple(sorted(names))


def _eval_node(node: ast.AST, env: Mapping[str, Any]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, env)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, complex):
            raise ValueError("Complex literals are disallowed in safe expressions.")
        return node.value
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id in _SAFE_FUNCS:
            return _SAFE_FUNCS[node.id]
        raise KeyError(f"Missing required variable {node.id!r}")
    if isinstance(node, ast.List):
        return [_eval_node(elt, env) for elt in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_node(elt, env) for elt in node.elts)
    if isinstance(node, ast.Set):
        return {_eval_node(elt, env) for elt in node.elts}
    if isinstance(node, ast.Subscript):
        target = _eval_node(node.value, env)
        if isinstance(node.slice, ast.Slice):
            lo = _eval_node(node.slice.lower, env) if node.slice.lower is not None else None
            hi = _eval_node(node.slice.upper, env) if node.slice.upper is not None else None
            st = _eval_node(node.slice.step, env) if node.slice.step is not None else None
            return target[slice(lo, hi, st)]
        idx = _eval_node(node.slice, env)
        return target[idx]
    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS[type(node.op)]
        return op_fn(_eval_node(node.operand, env))
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, env)
        right = _eval_node(node.right, env)
        if isinstance(left, complex) or isinstance(right, complex):
            raise ValueError("Complex arithmetic is disallowed in safe expressions.")
        if isinstance(node.op, ast.Pow):
            if isinstance(right, (int, float)) and abs(float(right)) > MAX_POWER_EXPONENT:
                raise ValueError(f"Exponent {right} exceeds safe cap {MAX_POWER_EXPONENT}.")
            if isinstance(left, int) and not isinstance(left, bool) and isinstance(right, (int, float)):
                est_bits = max(1, abs(left).bit_length()) * max(1.0, abs(float(right)))
                if est_bits > MAX_INT_BIT_LENGTH:
                    raise ValueError(
                        f"Integer power magnitude exceeds safe bit cap ({MAX_INT_BIT_LENGTH} bits)."
                    )
        if isinstance(node.op, ast.Mult):
            if isinstance(left, (str, bytes, list, tuple)) or isinstance(right, (str, bytes, list, tuple)):
                raise ValueError("Sequence repetition via '*' is disallowed in safe expressions.")
        op_fn = _BIN_OPS[type(node.op)]
        res = op_fn(left, right)
        if isinstance(res, int) and not isinstance(res, bool) and res.bit_length() > MAX_INT_BIT_LENGTH:
            raise ValueError(f"Integer result exceeds safe bit cap ({MAX_INT_BIT_LENGTH} bits).")
        return res
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            val: Any = True
            for v in node.values:
                val = _eval_node(v, env)
                if not val:
                    return val
            return val
        if isinstance(node.op, ast.Or):
            val = False
            for v in node.values:
                val = _eval_node(v, env)
                if val:
                    return val
            return val
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, env)
        for op_node, comp in zip(node.ops, node.comparators):
            right = _eval_node(comp, env)
            if not _CMP_OPS[type(op_node)](left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        cond = _eval_node(node.test, env)
        return _eval_node(node.body if cond else node.orelse, env)
    if isinstance(node, ast.Call):
        assert isinstance(node.func, ast.Name)
        fn = _SAFE_FUNCS[node.func.id]
        args = [_eval_node(arg, env) for arg in node.args]
        return fn(*args)
    raise ValueError(f"Unsupported AST node at eval time: {type(node).__name__}")


def eval_safe_expression(expr: str, env: Mapping[str, Any]) -> Any:
    """Validate and deterministically evaluate a pure expression against `env`."""
    tree = validate_safe_expression(expr)
    return _eval_node(tree, env)
