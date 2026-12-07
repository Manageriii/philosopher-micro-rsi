"""AST-Safe Deterministic Tool Sandbox & Multi-Turn Execution Loop for Philosopher v4.0.

Security invariants (verified statically by AST audit and unit tests):
  - ZERO dynamic code execution (no ``eval``, ``exec``, ``compile``, ``__import__``).
  - ZERO shell / subprocess execution (no ``subprocess``, ``os.system``, ``os.popen``).
  - Strictly bounded pure-Python ``ast.parse`` tree interpreter for ``calc:``
    with hard caps on AST size, recursion depth, exponent magnitude, and integer
    bit-length.
  - Strict directory path jail inside ``<repo_root>/results/`` for ``inspect_metric:``
    (blocks path traversal, symlinks escaping jail, and non-JSON files).
  - Strict finite-JSON parsing for ``json_check:`` and ``inspect_metric:``.

Supported built-in tools:
  - ``calc:``           Safe arithmetic, fractions, math primitives, comparisons,
                        booleans, ternary conditionals, and ``;``-separated bindings.
  - ``json_check:``     Strict JSON validation, optional key/type schema checks,
                        and deterministic derived numeric summaries.
  - ``verify_trace:``   Calls ``philosopher_v2.process_verifier.verify_trace`` plus
                        prompt-only ``O3`` contradiction flags.
  - ``inspect_metric:`` Path-jailed reader for ``results/*.json`` metrics.

Additional tools (e.g., from ``philosopher_v2.research_tools``) can be attached
cleanly through ``ToolSandbox.register_tool(...)``.
"""

from __future__ import annotations

import ast
import fractions
import json
import math
import operator
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from philosopher_v2.ontology_module import (
    _RE_PROMPT_ASSERT,
    extract_symbolic_axiom_features,
)
from philosopher_v2.process_verifier import (
    split_think_and_ans,
    verify_prompt_only_self_consistency,
    verify_trace,
)

# ---------------------------------------------------------------------------
# Constants & Safety Bounds
# ---------------------------------------------------------------------------

TOOL_OPEN = "<tool>"
TOOL_CLOSE = "</tool>"
OBS_OPEN = "<obs>"
OBS_CLOSE = "</obs>"

_TOOL_CALL_RE = re.compile(
    r"<tool>\s*([a-zA-Z][a-zA-Z0-9_]*)\s*:\s*(.*?)\s*</tool>",
    re.DOTALL,
)

MAX_AST_NODES = 512
MAX_AST_DEPTH = 32
MAX_STATEMENTS = 32
MAX_CONTAINER_LEN = 256
MAX_VALUE_NODES = 256
MAX_STR_LEN = 256
MAX_INT_BITS = 512
MAX_EXPONENT_ABS = 1000.0
MAX_POW_LOG10_RESULT = 100.0
DEFAULT_OBS_MAX_CHARS = 900

_REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Structured Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ToolCall:
    name: str
    args: str
    raw: str
    start: int = 0
    end: int = 0


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    tool: str
    observation: str
    data: dict[str, Any] = field(default_factory=dict)
    error: str = ""


@dataclass(frozen=True)
class ToolTurn:
    turn_index: int
    model_output: str
    call: ToolCall
    result: ToolResult
    obs_block: str


@dataclass(frozen=True)
class ToolTrajectoryResult:
    prompt: str
    full_text: str
    think: str
    ans: str
    turns: tuple[ToolTurn, ...]
    obs_log: tuple[str, ...]
    terminated_reason: str

    @property
    def tool_calls_executed(self) -> int:
        return len(self.turns)


# ---------------------------------------------------------------------------
# Strict JSON Helpers
# ---------------------------------------------------------------------------

def _reject_non_finite_json(val: str) -> Any:
    raise ValueError(f"Non-standard JSON constant rejected: {val!r}")


def parse_strict_json(raw: str) -> Any:
    """Parses strict RFC-8259 JSON, rejecting NaN / Infinity / -Infinity."""
    obj = json.loads(raw, parse_constant=_reject_non_finite_json)
    _check_json_finite(obj)
    return obj


def _check_json_finite(obj: Any) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            _check_json_finite(v)
    elif isinstance(obj, list):
        for v in obj:
            _check_json_finite(v)
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float rejected: {obj!r}")


def _to_json_safe(val: Any, *, _budget: list[int] | None = None) -> Any:
    budget = _budget if _budget is not None else [MAX_VALUE_NODES]
    budget[0] -= 1
    if budget[0] < 0:
        raise SafeCalcError(f"Result container exceeds value-node limit ({MAX_VALUE_NODES})")
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float value: {val!r}")
        return round(val, 10)
    if isinstance(val, fractions.Fraction):
        return {
            "numerator": int(val.numerator),
            "denominator": int(val.denominator),
            "exact": f"{val.numerator}/{val.denominator}" if val.denominator != 1 else str(val.numerator),
            "float": round(float(val), 10),
        }
    if isinstance(val, (list, tuple)):
        return [_to_json_safe(x, _budget=budget) for x in val]
    if isinstance(val, dict):
        return {str(k): _to_json_safe(v, _budget=budget) for k, v in val.items()}
    return str(val)


def _format_calc_value(val: Any, *, _budget: list[int] | None = None) -> str:
    budget = _budget if _budget is not None else [MAX_VALUE_NODES]
    budget[0] -= 1
    if budget[0] < 0:
        raise SafeCalcError(f"Formatted container exceeds value-node limit ({MAX_VALUE_NODES})")
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, fractions.Fraction):
        if val.denominator == 1:
            return str(val.numerator)
        return f"{val.numerator}/{val.denominator} ({round(float(val), 6)})"
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError("Non-finite floating-point result")
        if abs(val - round(val)) < 1e-12 and abs(val) < 1e15:
            return str(int(round(val)))
        return f"{val:.8g}"
    if isinstance(val, tuple):
        return "(" + ", ".join(_format_calc_value(x, _budget=budget) for x in val) + ")"
    if isinstance(val, list):
        return "[" + ", ".join(_format_calc_value(x, _budget=budget) for x in val) + "]"
    if isinstance(val, dict):
        return json.dumps(_to_json_safe(val, _budget=budget), sort_keys=True)
    return str(val)


def _check_value_budget(val: Any, *, max_nodes: int = MAX_VALUE_NODES) -> Any:
    """Enforces a hard cap on total recursive tree nodes (blocks exponential DAG aliasing DoS)."""
    stack: list[Any] = [val]
    count = 0
    while stack:
        cur = stack.pop()
        count += 1
        if count > max_nodes:
            raise SafeCalcError(f"Container complexity exceeds value-node cap ({max_nodes})")
        if isinstance(cur, (list, tuple)):
            if len(cur) > MAX_CONTAINER_LEN:
                raise SafeCalcError(f"Container length exceeds limit ({MAX_CONTAINER_LEN})")
            stack.extend(cur)
        elif isinstance(cur, dict):
            if len(cur) > 64:
                raise SafeCalcError("Dict length exceeds limit (64)")
            stack.extend(cur.keys())
            stack.extend(cur.values())
    return val


# ---------------------------------------------------------------------------
# AST-Safe Numeric & Register Expression Evaluator (`calc:`)
# ---------------------------------------------------------------------------

class SafeCalcError(ValueError):
    """Raised when an expression violates AST sandbox safety or math domain rules."""


def _check_numeric_bounds(val: Any) -> Any:
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        if val.bit_length() > MAX_INT_BITS:
            raise SafeCalcError(f"Integer magnitude exceeded safety limit ({MAX_INT_BITS} bits)")
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            raise SafeCalcError("Non-finite floating-point result")
        return val
    if isinstance(val, fractions.Fraction):
        if val.numerator.bit_length() > MAX_INT_BITS or val.denominator.bit_length() > MAX_INT_BITS:
            raise SafeCalcError("Fraction magnitude exceeded safety limit")
        return val
    return val


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float, fractions.Fraction)) and not isinstance(val, bool)


def _safe_pow(base: Any, exp: Any, mod: Any = None) -> Any:
    if not (_is_number(base) and _is_number(exp)):
        raise SafeCalcError("pow() requires numeric arguments")
    if mod is not None:
        if not (isinstance(base, int) and isinstance(exp, int) and isinstance(mod, int)):
            raise SafeCalcError("3-argument pow() requires integer arguments")
        if mod == 0:
            raise SafeCalcError("Modulo by zero in pow()")
        if abs(exp) > MAX_EXPONENT_ABS or exp < 0:
            raise SafeCalcError("Exponent out of safe bounds for modular pow()")
        return _check_numeric_bounds(pow(base, exp, mod))

    exp_f = float(exp)
    if not math.isfinite(exp_f) or abs(exp_f) > MAX_EXPONENT_ABS:
        raise SafeCalcError(f"Exponent {exp_f} exceeds safety cap ({MAX_EXPONENT_ABS})")

    base_f = float(base)
    if not math.isfinite(base_f):
        raise SafeCalcError("Non-finite base in pow()")
    if base_f < 0 and not float(exp_f).is_integer():
        raise SafeCalcError("Negative base with fractional exponent is not real")
    if base_f == 0 and exp_f < 0:
        raise SafeCalcError("Zero cannot be raised to a negative power")
    if base_f != 0.0:
        est_log10 = abs(exp_f * math.log10(abs(base_f)))
        if est_log10 > MAX_POW_LOG10_RESULT:
            raise SafeCalcError(
                f"Power magnitude 10^{est_log10:.1f} exceeds safety cap (10^{MAX_POW_LOG10_RESULT:.0f})"
            )

    if isinstance(base, fractions.Fraction) and isinstance(exp, int):
        max_bits = max(abs(base.numerator).bit_length(), abs(base.denominator).bit_length())
        if abs(exp) * max_bits > MAX_INT_BITS:
            raise SafeCalcError(
                f"Fraction power bit-length exceeds safety cap ({MAX_INT_BITS} bits)"
            )
        res = base ** exp
    elif isinstance(base, int) and isinstance(exp, int) and exp >= 0:
        if exp > 0 and exp * abs(base).bit_length() > MAX_INT_BITS:
            raise SafeCalcError(
                f"Integer power bit-length exceeds safety cap ({MAX_INT_BITS} bits)"
            )
        res = base ** exp
    else:
        res = base_f ** exp_f
    return _check_numeric_bounds(res)


def _safe_frac(num: Any, den: Any = 1) -> fractions.Fraction:
    if isinstance(num, str) and den == 1:
        if len(num) > 64:
            raise SafeCalcError("Fraction string too long")
        f = fractions.Fraction(num.strip())
    elif isinstance(num, (int, fractions.Fraction)) and isinstance(den, (int, fractions.Fraction)):
        if den == 0:
            raise SafeCalcError("Zero denominator in frac()")
        f = fractions.Fraction(num, den)
    elif isinstance(num, float) and den == 1:
        if not math.isfinite(num):
            raise SafeCalcError("Non-finite float in frac()")
        f = fractions.Fraction(num).limit_denominator(10**6)
    else:
        raise SafeCalcError("Unsupported arguments for frac()")
    return _check_numeric_bounds(f)


def _safe_sum(iterable: Any, start: Any = 0) -> Any:
    if not isinstance(iterable, (list, tuple)):
        raise SafeCalcError("sum() expects a list or tuple of numbers")
    if len(iterable) > MAX_CONTAINER_LEN:
        raise SafeCalcError("sum() input exceeds container limit")
    acc = start
    for item in iterable:
        if not _is_number(item):
            raise SafeCalcError("sum() elements must be numeric")
        acc = _check_numeric_bounds(acc + item)
    return acc


def _safe_min(*args: Any) -> Any:
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        seq = args[0]
    else:
        seq = args
    if not seq or len(seq) > MAX_CONTAINER_LEN:
        raise SafeCalcError("min() requires 1..256 items")
    return min(seq)


def _safe_max(*args: Any) -> Any:
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        seq = args[0]
    else:
        seq = args
    if not seq or len(seq) > MAX_CONTAINER_LEN:
        raise SafeCalcError("max() requires 1..256 items")
    return max(seq)


def _safe_len(obj: Any) -> int:
    if not isinstance(obj, (list, tuple, dict, str)):
        raise SafeCalcError("len() expects list, tuple, dict, or str")
    return len(obj)


def _safe_round(x: Any, ndigits: Any = None) -> Any:
    if not _is_number(x):
        raise SafeCalcError("round() requires a numeric value")
    if ndigits is None:
        return _check_numeric_bounds(round(x))
    if not isinstance(ndigits, int) or isinstance(ndigits, bool) or abs(ndigits) > 15:
        raise SafeCalcError("round() ndigits must be an integer in [-15, 15]")
    return _check_numeric_bounds(round(float(x), ndigits))


def _safe_sqrt(x: Any) -> float:
    if not _is_number(x) or float(x) < 0.0:
        raise SafeCalcError("sqrt() requires a non-negative number")
    return _check_numeric_bounds(math.sqrt(float(x)))


def _safe_log(x: Any, base: Any = None) -> float:
    if not _is_number(x) or float(x) <= 0.0:
        raise SafeCalcError("log() requires a positive number")
    if base is None:
        return _check_numeric_bounds(math.log(float(x)))
    if not _is_number(base) or float(base) <= 0.0 or float(base) == 1.0:
        raise SafeCalcError("log() base must be positive and != 1")
    return _check_numeric_bounds(math.log(float(x), float(base)))


def _safe_log2(x: Any) -> float:
    if not _is_number(x) or float(x) <= 0.0:
        raise SafeCalcError("log2() requires a positive number")
    return _check_numeric_bounds(math.log2(float(x)))


def _safe_log10(x: Any) -> float:
    if not _is_number(x) or float(x) <= 0.0:
        raise SafeCalcError("log10() requires a positive number")
    return _check_numeric_bounds(math.log10(float(x)))


def _safe_exp(x: Any) -> float:
    if not _is_number(x):
        raise SafeCalcError("exp() requires a number")
    xf = float(x)
    if xf > 230.0 or xf < -700.0:
        raise SafeCalcError(f"exp({xf}) out of safe range [-700, 230]")
    return _check_numeric_bounds(math.exp(xf))


def _safe_ceil(x: Any) -> int:
    if not _is_number(x):
        raise SafeCalcError("ceil() requires a number")
    return _check_numeric_bounds(math.ceil(float(x)))


def _safe_floor(x: Any) -> int:
    if not _is_number(x):
        raise SafeCalcError("floor() requires a number")
    return _check_numeric_bounds(math.floor(float(x)))


def _safe_gcd(*args: Any) -> int:
    if not args or len(args) > 16 or any(not isinstance(a, int) or isinstance(a, bool) for a in args):
        raise SafeCalcError("gcd() requires 1..16 integers")
    return _check_numeric_bounds(math.gcd(*args))


def _safe_lcm(*args: Any) -> int:
    if not args or len(args) > 8 or any(not isinstance(a, int) or isinstance(a, bool) for a in args):
        raise SafeCalcError("lcm() requires 1..8 integers")
    return _check_numeric_bounds(math.lcm(*args))


def _safe_abs(x: Any) -> Any:
    if not _is_number(x):
        raise SafeCalcError("abs() requires a number")
    return _check_numeric_bounds(abs(x))


def _safe_int(x: Any) -> int:
    if isinstance(x, bool):
        return int(x)
    if isinstance(x, (int, float, fractions.Fraction)):
        if isinstance(x, float) and not math.isfinite(x):
            raise SafeCalcError("Cannot convert non-finite float to int")
        return _check_numeric_bounds(int(x))
    if isinstance(x, str) and len(x.strip()) <= 64:
        return _check_numeric_bounds(int(x.strip()))
    raise SafeCalcError("Unsupported argument for int()")


def _safe_float(x: Any) -> float:
    if isinstance(x, bool):
        return float(x)
    if isinstance(x, (int, float, fractions.Fraction)):
        return _check_numeric_bounds(float(x))
    if isinstance(x, str) and len(x.strip()) <= 64:
        return _check_numeric_bounds(float(x.strip()))
    raise SafeCalcError("Unsupported argument for float()")


def _safe_bool(x: Any) -> bool:
    return bool(x)


def _safe_mod(x: Any, m: Any) -> Any:
    if not (_is_number(x) and _is_number(m)) or m == 0:
        raise SafeCalcError("mod() requires numeric args with non-zero modulus")
    return _check_numeric_bounds(x % m)


_SAFE_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": _safe_abs,
    "min": _safe_min,
    "max": _safe_max,
    "sum": _safe_sum,
    "len": _safe_len,
    "pow": _safe_pow,
    "round": _safe_round,
    "int": _safe_int,
    "float": _safe_float,
    "bool": _safe_bool,
    "frac": _safe_frac,
    "Fraction": _safe_frac,
    "sqrt": _safe_sqrt,
    "log": _safe_log,
    "log2": _safe_log2,
    "log10": _safe_log10,
    "exp": _safe_exp,
    "ceil": _safe_ceil,
    "floor": _safe_floor,
    "gcd": _safe_gcd,
    "lcm": _safe_lcm,
    "mod": _safe_mod,
}

_SAFE_MATH_ATTRS: dict[str, Callable[..., Any]] = {
    "sqrt": _safe_sqrt,
    "log": _safe_log,
    "log2": _safe_log2,
    "log10": _safe_log10,
    "exp": _safe_exp,
    "ceil": _safe_ceil,
    "floor": _safe_floor,
    "fabs": _safe_abs,
    "gcd": _safe_gcd,
    "lcm": _safe_lcm,
    "pow": _safe_pow,
}

_SAFE_MATH_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}

_SAFE_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: lambda x: _check_numeric_bounds(+x) if _is_number(x) else _raise_type("unary +"),
    ast.USub: lambda x: _check_numeric_bounds(-x) if _is_number(x) else _raise_type("unary -"),
    ast.Not: operator.not_,
}


def _raise_type(op_name: str) -> Any:
    raise SafeCalcError(f"Unsupported operand type for {op_name}")


def _safe_binop(op: ast.operator, left: Any, right: Any) -> Any:
    if isinstance(op, ast.Pow):
        return _safe_pow(left, right)
    if not (_is_number(left) and _is_number(right)):
        raise SafeCalcError(f"Binary operator {type(op).__name__} strictly requires numeric operands")
    if isinstance(op, ast.Add):
        return _check_numeric_bounds(left + right)
    if isinstance(op, ast.Sub):
        return _check_numeric_bounds(left - right)
    if isinstance(op, ast.Mult):
        return _check_numeric_bounds(left * right)
    if isinstance(op, ast.Div):
        if right == 0:
            raise SafeCalcError("Division by zero")
        return _check_numeric_bounds(left / right)
    if isinstance(op, ast.FloorDiv):
        if right == 0:
            raise SafeCalcError("Floor division by zero")
        return _check_numeric_bounds(left // right)
    if isinstance(op, ast.Mod):
        if right == 0:
            raise SafeCalcError("Modulo by zero")
        return _check_numeric_bounds(left % right)
    raise SafeCalcError(f"Disallowed binary operator: {type(op).__name__}")


def _safe_compare_one(op: ast.cmpop, left: Any, right: Any) -> bool:
    if isinstance(op, ast.Eq):
        return bool(left == right)
    if isinstance(op, ast.NotEq):
        return bool(left != right)
    if isinstance(op, ast.Lt):
        return bool(left < right)
    if isinstance(op, ast.LtE):
        return bool(left <= right)
    if isinstance(op, ast.Gt):
        return bool(left > right)
    if isinstance(op, ast.GtE):
        return bool(left >= right)
    if isinstance(op, ast.In):
        if not isinstance(right, (list, tuple, dict, str)):
            raise SafeCalcError("'in' right operand must be a container")
        return bool(left in right)
    if isinstance(op, ast.NotIn):
        if not isinstance(right, (list, tuple, dict, str)):
            raise SafeCalcError("'not in' right operand must be a container")
        return bool(left not in right)
    raise SafeCalcError(f"Disallowed comparison operator: {type(op).__name__}")


def _validate_ast_budget(tree: ast.AST) -> None:
    count = 0
    stack: list[tuple[ast.AST, int]] = [(tree, 0)]
    while stack:
        node, depth = stack.pop()
        count += 1
        if count > MAX_AST_NODES:
            raise SafeCalcError(f"Expression exceeds AST node limit ({MAX_AST_NODES})")
        if depth > MAX_AST_DEPTH:
            raise SafeCalcError(f"Expression exceeds AST nesting limit ({MAX_AST_DEPTH})")
        for child in ast.iter_child_nodes(node):
            stack.append((child, depth + 1))


def _is_valid_var_name(name: str) -> bool:
    if not name or name.startswith("_"):
        return False
    if name in _SAFE_FUNCS or name in {"math", "True", "False", "None"}:
        return False
    return bool(re.match(r"^[A-Za-z][A-Za-z0-9_]{0,31}$", name))


def _eval_ast_expr(node: ast.AST, env: dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        v = node.value
        if v is None or isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return _check_numeric_bounds(v)
        if isinstance(v, str):
            if len(v) > MAX_STR_LEN:
                raise SafeCalcError(f"String literal exceeds limit ({MAX_STR_LEN} chars)")
            return v
        raise SafeCalcError(f"Disallowed constant type: {type(v).__name__}")

    if isinstance(node, ast.Name):
        ident = node.id
        if ident.startswith("_"):
            raise SafeCalcError(f"Access to private/dunder identifier {ident!r} is forbidden")
        if ident in env:
            return env[ident]
        if ident in _SAFE_MATH_CONSTS:
            return _SAFE_MATH_CONSTS[ident]
        raise SafeCalcError(f"Unknown identifier: {ident!r}")

    if isinstance(node, ast.Tuple):
        if len(node.elts) > MAX_CONTAINER_LEN:
            raise SafeCalcError("Tuple literal exceeds length cap")
        return _check_value_budget(tuple(_eval_ast_expr(e, env) for e in node.elts))

    if isinstance(node, ast.List):
        if len(node.elts) > MAX_CONTAINER_LEN:
            raise SafeCalcError("List literal exceeds length cap")
        return _check_value_budget([_eval_ast_expr(e, env) for e in node.elts])

    if isinstance(node, ast.Dict):
        if len(node.keys) > 64:
            raise SafeCalcError("Dict literal exceeds length cap")
        out_d: dict[Any, Any] = {}
        for k_node, v_node in zip(node.keys, node.values):
            if k_node is None:
                raise SafeCalcError("Dict unpacking is not permitted")
            kv = _eval_ast_expr(k_node, env)
            if not isinstance(kv, (str, int, float, bool)):
                raise SafeCalcError("Dict keys must be primitive constants")
            out_d[kv] = _eval_ast_expr(v_node, env)
        return _check_value_budget(out_d)

    if isinstance(node, ast.Subscript):
        container = _eval_ast_expr(node.value, env)
        if isinstance(node.slice, ast.Slice):
            raise SafeCalcError("Slicing is not permitted in calc sandbox")
        key = _eval_ast_expr(node.slice, env)
        if isinstance(container, (list, tuple, str)):
            if not isinstance(key, int) or isinstance(key, bool):
                raise SafeCalcError("Sequence index must be an integer")
            try:
                return container[key]
            except IndexError as exc:
                raise SafeCalcError("Index out of range") from exc
        if isinstance(container, dict):
            if key not in container:
                raise SafeCalcError(f"Key not found: {key!r}")
            return container[key]
        raise SafeCalcError("Subscript target must be list, tuple, str, or dict")

    if isinstance(node, ast.UnaryOp):
        op_fn = _SAFE_UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise SafeCalcError(f"Disallowed unary operator: {type(node.op).__name__}")
        return op_fn(_eval_ast_expr(node.operand, env))

    if isinstance(node, ast.BinOp):
        left = _eval_ast_expr(node.left, env)
        right = _eval_ast_expr(node.right, env)
        return _safe_binop(node.op, left, right)

    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            val: Any = True
            for v_node in node.values:
                val = _eval_ast_expr(v_node, env)
                if not val:
                    return val
            return val
        if isinstance(node.op, ast.Or):
            val = False
            for v_node in node.values:
                val = _eval_ast_expr(v_node, env)
                if val:
                    return val
            return val
        raise SafeCalcError(f"Disallowed boolean operator: {type(node.op).__name__}")

    if isinstance(node, ast.Compare):
        left = _eval_ast_expr(node.left, env)
        for op, comp in zip(node.ops, node.comparators):
            right = _eval_ast_expr(comp, env)
            if not _safe_compare_one(op, left, right):
                return False
            left = right
        return True

    if isinstance(node, ast.IfExp):
        cond = _eval_ast_expr(node.test, env)
        return _eval_ast_expr(node.body, env) if cond else _eval_ast_expr(node.orelse, env)

    if isinstance(node, ast.Attribute):
        # Strictly allow only `math.pi`, `math.e`, `math.tau` as value attributes!
        if isinstance(node.value, ast.Name) and node.value.id == "math":
            if node.attr in _SAFE_MATH_CONSTS:
                return _SAFE_MATH_CONSTS[node.attr]
        raise SafeCalcError("Attribute access is forbidden outside allowlisted math constants/functions")

    if isinstance(node, ast.Call):
        if node.keywords:
            raise SafeCalcError("Keyword arguments are not permitted in calc calls")
        fn: Callable[..., Any] | None = None
        if isinstance(node.func, ast.Name):
            fname = node.func.id
            if fname.startswith("_"):
                raise SafeCalcError(f"Calling {fname!r} is forbidden")
            fn = _SAFE_FUNCS.get(fname)
            if fn is None:
                raise SafeCalcError(f"Function {fname!r} is not allowlisted")
        elif isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "math":
                fn = _SAFE_MATH_ATTRS.get(node.func.attr)
                if fn is None:
                    raise SafeCalcError(f"math.{node.func.attr} is not allowlisted")
            else:
                raise SafeCalcError("Method calls on arbitrary objects are forbidden")
        else:
            raise SafeCalcError("Dynamic callable expressions are forbidden")

        args = [_eval_ast_expr(a, env) for a in node.args]
        try:
            return fn(*args)
        except SafeCalcError:
            raise
        except Exception as exc:
            raise SafeCalcError(f"Function call error: {exc}") from exc

    raise SafeCalcError(f"Disallowed syntax node: {type(node).__name__}")


def safe_calc(
    expression: str,
    initial_env: Mapping[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Safely interprets ``;``-separated bindings and expressions via pure-Python AST walking.

    Returns ``(final_value, bindings_dict)``. Never uses dynamic execution.
    """
    src = expression.strip()
    if not src:
        raise SafeCalcError("Empty calc expression")
    if len(src) > 2048:
        raise SafeCalcError("Expression exceeds maximum length (2048 chars)")

    try:
        tree = ast.parse(src, mode="exec")
    except SyntaxError as exc:
        raise SafeCalcError(f"Syntax error in expression: {exc.msg}") from exc

    _validate_ast_budget(tree)
    if not isinstance(tree, ast.Module) or not tree.body:
        raise SafeCalcError("No executable statements in calc expression")
    if len(tree.body) > MAX_STATEMENTS:
        raise SafeCalcError(f"Statement count exceeds limit ({MAX_STATEMENTS})")

    env: dict[str, Any] = {}
    if initial_env:
        for k, v in initial_env.items():
            if _is_valid_var_name(str(k)):
                env[str(k)] = _check_numeric_bounds(v)

    last_val: Any = None
    for stmt in tree.body:
        if isinstance(stmt, ast.Expr):
            last_val = _eval_ast_expr(stmt.value, env)
        elif isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1:
                raise SafeCalcError("Chained assignment is not permitted")
            target = stmt.targets[0]
            rhs = _eval_ast_expr(stmt.value, env)
            if isinstance(target, ast.Name):
                if not _is_valid_var_name(target.id):
                    raise SafeCalcError(f"Invalid variable name: {target.id!r}")
                env[target.id] = rhs
                last_val = rhs
            elif isinstance(target, (ast.Tuple, ast.List)):
                if not isinstance(rhs, (tuple, list)) or len(target.elts) != len(rhs):
                    raise SafeCalcError("Tuple unpacking length mismatch")
                names: list[str] = []
                for elt in target.elts:
                    if not isinstance(elt, ast.Name) or not _is_valid_var_name(elt.id):
                        raise SafeCalcError("Tuple assignment targets must be simple variable names")
                    names.append(elt.id)
                for nm, val in zip(names, rhs):
                    env[nm] = val
                last_val = tuple(rhs)
            else:
                raise SafeCalcError("Only simple variable or tuple assignments are allowed")
        else:
            raise SafeCalcError(f"Disallowed statement type: {type(stmt).__name__}")

    return last_val, env


# ---------------------------------------------------------------------------
# Built-In Deterministic Tool Implementations
# ---------------------------------------------------------------------------

def run_calc_tool(args: str) -> ToolResult:
    """Executes ``calc: <expr>`` safely via pure-Python AST interpretation."""
    try:
        val, env = safe_calc(args)
        formatted = _format_calc_value(val)
        data: dict[str, Any] = {
            "result": _to_json_safe(val),
            "formatted": formatted,
        }
        if env:
            data["bindings"] = {k: _to_json_safe(v) for k, v in sorted(env.items())}
        obs = f"calc={formatted}"
        if env and not isinstance(val, dict):
            # Include concise final variable state if bindings exist and expression was multi-step
            if ";" in args:
                bind_str = ", ".join(f"{k}={_format_calc_value(v)}" for k, v in sorted(env.items()))
                obs = f"calc={formatted} | state: {bind_str}"
        return ToolResult(ok=True, tool="calc", observation=obs, data=data)
    except SafeCalcError as exc:
        return ToolResult(ok=False, tool="calc", observation=f"error: {exc}", error=str(exc))


_JSON_TYPE_VALIDATORS: dict[str, Callable[[Any], bool]] = {
    "int": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "float": lambda v: isinstance(v, float) and math.isfinite(v),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)),
    "str": lambda v: isinstance(v, str),
    "bool": lambda v: isinstance(v, bool),
    "list": lambda v: isinstance(v, list),
    "dict": lambda v: isinstance(v, dict),
    "null": lambda v: v is None,
}


def run_json_check_tool(args: str) -> ToolResult:
    """Validates/normalizes strict JSON objects, checks optional schema, and computes summaries."""
    raw = args.strip()
    if not raw:
        return ToolResult(ok=False, tool="json_check", observation="error: empty JSON input", error="empty JSON input")

    try:
        parsed = parse_strict_json(raw)
    except Exception as exc:
        return ToolResult(
            ok=False,
            tool="json_check",
            observation=f"error: invalid strict JSON ({exc})",
            error=str(exc),
        )

    if not isinstance(parsed, dict):
        return ToolResult(
            ok=False,
            tool="json_check",
            observation="error: top-level JSON value must be an object",
            error="top-level JSON value must be an object",
        )

    # Support either envelope `{"data": {...}, "required_keys": [...], "types": {...}, "derive": {...}}`
    # or a plain JSON object directly.
    is_envelope = (
        "data" in parsed
        and isinstance(parsed["data"], dict)
        and set(parsed.keys()).issubset({"data", "required_keys", "types", "derive"})
    )
    if is_envelope:
        payload: dict[str, Any] = parsed["data"]
        required_keys = list(parsed.get("required_keys", []))
        type_spec = dict(parsed.get("types", {}))
        derive_spec = dict(parsed.get("derive", {}))
    else:
        payload = parsed
        required_keys = []
        type_spec = {}
        derive_spec = {}

    missing_keys = [str(k) for k in required_keys if str(k) not in payload]
    type_errors: list[str] = []
    for k, expected_t in type_spec.items():
        if k not in payload:
            continue
        t_name = str(expected_t).lower()
        pred = _JSON_TYPE_VALIDATORS.get(t_name)
        if pred is None:
            type_errors.append(f"unknown_type({k}:{t_name})")
        elif not pred(payload[k]):
            type_errors.append(f"{k}:expected_{t_name}_got_{type(payload[k]).__name__}")

    numeric_items: dict[str, float] = {}
    for k, v in sorted(payload.items()):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            numeric_items[str(k)] = float(v)
        elif isinstance(v, list) and v and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in v
        ):
            numeric_items[f"{k}_sum"] = float(sum(v))
            numeric_items[f"{k}_mean"] = float(sum(v) / len(v))

    num_vals = [
        float(v)
        for v in payload.values()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    summary: dict[str, Any] = {
        "n_keys": len(payload),
        "n_numeric_fields": len(num_vals),
    }
    if num_vals:
        summary["sum"] = round(sum(num_vals), 8)
        summary["mean"] = round(sum(num_vals) / len(num_vals), 8)
        summary["min"] = round(min(num_vals), 8)
        summary["max"] = round(max(num_vals), 8)

    derived: dict[str, Any] = {}
    derive_errors: list[str] = []
    if derive_spec:
        calc_env = {
            k: v
            for k, v in payload.items()
            if isinstance(v, (int, float, bool, list, dict))
        }
        for d_name, expr in sorted(derive_spec.items()):
            try:
                val, _ = safe_calc(str(expr), initial_env=calc_env)
                derived[str(d_name)] = _to_json_safe(val)
            except SafeCalcError as exc:
                derive_errors.append(f"{d_name}:{exc}")

    normalized_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    schema_ok = (not missing_keys) and (not type_errors) and (not derive_errors)
    data = {
        "valid_json": True,
        "schema_ok": schema_ok,
        "missing_keys": missing_keys,
        "type_errors": type_errors,
        "derive_errors": derive_errors,
        "normalized": payload,
        "normalized_json": normalized_json,
        "summary": summary,
        "derived": derived,
    }
    if not schema_ok:
        reasons = []
        if missing_keys:
            reasons.append(f"missing={missing_keys}")
        if type_errors:
            reasons.append(f"type_errors={type_errors}")
        if derive_errors:
            reasons.append(f"derive_errors={derive_errors}")
        err_msg = "; ".join(reasons)
        return ToolResult(
            ok=False,
            tool="json_check",
            observation=f"json_check=FAIL ({err_msg})",
            data=data,
            error=err_msg,
        )

    parts = [f"json_check=OK", f"keys={len(payload)}"]
    if num_vals:
        parts.append(f"sum={summary['sum']} mean={summary['mean']} min={summary['min']} max={summary['max']}")
    if derived:
        d_str = ", ".join(f"{k}={v}" for k, v in sorted(derived.items()))
        parts.append(f"derived=({d_str})")
    return ToolResult(ok=True, tool="json_check", observation=" | ".join(parts), data=data)


def _check_dual_prompt_assert_conflict(prompt: str) -> bool:
    """Detects prompt-intrinsic dual conflicting assertions on the same register (no simulator)."""
    asserts = _RE_PROMPT_ASSERT.findall(prompt)
    if len(asserts) < 2:
        return False
    # Check whether the prompt has NO state-modifying ops between two conflicting assertions on the same var,
    # OR if any prompt asserts two distinct values for the same variable right at the end.
    seen: dict[str, set[int]] = {}
    for var, val in asserts:
        seen.setdefault(var.lower(), set()).add(int(val))
    # Only flag as a hard prompt-intrinsic contradiction if the same variable is asserted to two
    # different values without any intervening mutation on that variable!
    p = prompt.strip()
    if p.startswith("py:"):
        body = p[len("py:") :].split("->", 1)[0]
        clauses = [c.strip() for c in body.split(";") if c.strip()]
    elif p.startswith("story:"):
        body = p[len("story:") :].split("query", 1)[0]
        clauses = [c.strip() for c in body.split(".") if c.strip()]
    else:
        return any(len(vals) > 1 for vals in seen.values())

    active_asserts: dict[str, int] = {}
    for clause in clauses:
        m = _RE_PROMPT_ASSERT.search(clause)
        if m:
            vk = m.group(1).lower()
            vv = int(m.group(2))
            if vk in active_asserts and active_asserts[vk] != vv:
                return True
            active_asserts[vk] = vv
        else:
            # Conservatively clear tracked assertions on ANY non-assert clause so Stage 1
            # fires strictly on uninterrupted conflicting assertions (0.0% FP guarantee).
            active_asserts.clear()
    return False


def run_verify_trace_tool(args: str) -> ToolResult:
    """Safely verifies a ``(prompt, think, ans)`` triple via ``process_verifier`` + ``O3`` flags."""
    raw = args.strip()
    if not raw:
        return ToolResult(ok=False, tool="verify_trace", observation="error: empty verify_trace args", error="empty args")

    prompt = ""
    think = ""
    ans = ""
    known_gold: str | None = None
    mode = "process_strict"
    prompt_only = False

    if raw.startswith("{"):
        try:
            obj = parse_strict_json(raw)
        except Exception as exc:
            return ToolResult(ok=False, tool="verify_trace", observation=f"error: bad JSON ({exc})", error=str(exc))
        if not isinstance(obj, dict):
            return ToolResult(ok=False, tool="verify_trace", observation="error: JSON must be object", error="JSON must be object")
        prompt = str(obj.get("prompt", "")).strip()
        think = str(obj.get("think", "")).strip()
        ans = str(obj.get("ans", "")).strip()
        known_gold = None if obj.get("known_gold") is None else str(obj.get("known_gold"))
        mode = str(obj.get("mode", "process_strict"))
        prompt_only = bool(obj.get("prompt_only", False))
    else:
        # Compact pipe format: `prompt=... || think=... || ans=...`
        for part in raw.split("||"):
            seg = part.strip()
            if seg.startswith("prompt="):
                prompt = seg[len("prompt=") :].strip()
            elif seg.startswith("think="):
                think = seg[len("think=") :].strip()
            elif seg.startswith("ans="):
                ans = seg[len("ans=") :].strip()
            elif seg.startswith("gold="):
                known_gold = seg[len("gold=") :].strip()

    if not prompt:
        return ToolResult(ok=False, tool="verify_trace", observation="error: missing prompt", error="missing prompt")

    sym = extract_symbolic_axiom_features(prompt, think, ans)
    dual_assert_conflict = _check_dual_prompt_assert_conflict(prompt)
    o3_flags = {
        "induce_func_conflict": bool(sym[0] >= 0.5),
        "has_assertion_clause": bool(sym[1] >= 0.5),
        "pred_assert_conflict": float(sym[2]),
        "self_consistency_violation": round(float(sym[3]), 4),
        "out_of_sort_domain_frac": round(float(sym[4]), 4),
        "unseen_syntax_ratio": round(float(sym[5]), 4),
        "dual_assert_conflict": dual_assert_conflict,
        "hard_prompt_contradiction": bool(sym[0] >= 0.5 or dual_assert_conflict),
    }

    if prompt_only:
        sc_ok, sc_score = verify_prompt_only_self_consistency(prompt, think, ans)
        data = {
            "prompt_only": True,
            "self_consistent": bool(sc_ok),
            "self_consistency_score": float(sc_score),
            "o3_flags": o3_flags,
        }
        obs = (
            f"verify_trace=PROMPT_ONLY self_consistent={sc_ok} score={sc_score:.3f} "
            f"hard_contradiction={o3_flags['hard_prompt_contradiction']} "
            f"pred_assert_conflict={o3_flags['pred_assert_conflict']}"
        )
        return ToolResult(ok=True, tool="verify_trace", observation=obs, data=data)

    try:
        vr = verify_trace(prompt, think, ans, known_gold=known_gold, mode=mode)
    except Exception as exc:
        return ToolResult(ok=False, tool="verify_trace", observation=f"error: {exc}", error=str(exc))

    data = {
        "domain": vr.domain,
        "mode": vr.mode,
        "ans_ok": bool(vr.ans_ok),
        "proc_ok": bool(vr.proc_ok),
        "accepted": bool(vr.accepted),
        "abstained": bool(vr.abstained),
        "process_score": float(vr.process_score),
        "reward": float(vr.reward),
        "error_type": vr.error_type,
        "skill_axis": vr.skill_axis,
        "o3_flags": o3_flags,
    }
    status = "PASS" if vr.accepted else "FAIL"
    obs = (
        f"verify_trace={status} ans_ok={vr.ans_ok} proc_ok={vr.proc_ok} "
        f"error={vr.error_type} hard_contradiction={o3_flags['hard_prompt_contradiction']} "
        f"pred_assert_conflict={o3_flags['pred_assert_conflict']}"
    )
    return ToolResult(ok=True, tool="verify_trace", observation=obs, data=data)


def _lookup_key_path(obj: Any, key_path: str) -> Any:
    cur = obj
    for part in [p for p in key_path.split(".") if p]:
        if isinstance(cur, dict):
            if part not in cur:
                raise KeyError(f"Key {part!r} not found in object")
            cur = cur[part]
        elif isinstance(cur, list):
            if not part.isdigit():
                raise KeyError(f"Expected integer index for list, got {part!r}")
            idx = int(part)
            if idx < 0 or idx >= len(cur):
                raise KeyError(f"List index {idx} out of range")
            cur = cur[idx]
        else:
            raise KeyError(f"Cannot traverse into scalar at {part!r}")
    return cur


def run_inspect_metric_tool(args: str, *, repo_root: Path | str = _REPO_ROOT) -> ToolResult:
    """Reads allowed ``results/*.json`` metrics inside a strict directory path jail."""
    root = Path(repo_root).resolve()
    results_dir = (root / "results").resolve()
    raw = args.strip()
    if not raw or raw.lower() == "list":
        if not results_dir.is_dir():
            return ToolResult(ok=False, tool="inspect_metric", observation="error: results/ directory not found", error="missing results dir")
        files = sorted(p.name for p in results_dir.iterdir() if p.is_file() and p.suffix == ".json" and not p.is_symlink())
        return ToolResult(
            ok=True,
            tool="inspect_metric",
            observation=f"results_files={files}",
            data={"files": files},
        )

    filename = ""
    key_path = ""
    if raw.startswith("{"):
        try:
            obj = parse_strict_json(raw)
        except Exception as exc:
            return ToolResult(ok=False, tool="inspect_metric", observation=f"error: bad JSON ({exc})", error=str(exc))
        if not isinstance(obj, dict):
            return ToolResult(ok=False, tool="inspect_metric", observation="error: expected JSON object", error="expected JSON object")
        filename = str(obj.get("file", "")).strip()
        key_path = str(obj.get("key_path", obj.get("key", ""))).strip()
    elif "::" in raw:
        left, right = raw.split("::", 1)
        filename = left.strip()
        key_path = right.strip()
    elif " " in raw:
        parts = raw.split(None, 1)
        filename = parts[0].strip()
        key_path = parts[1].strip()
    else:
        filename = raw

    # Allow optional leading `results/` prefix, then strictly forbid any path separators or traversal!
    if filename.startswith("results/"):
        filename = filename[len("results/") :]

    if (
        not filename
        or ".." in filename
        or "/" in filename
        or "\\" in filename
        or "\x00" in filename
        or ":" in filename
        or not filename.endswith(".json")
    ):
        return ToolResult(
            ok=False,
            tool="inspect_metric",
            observation="error: path traversal or invalid results filename blocked",
            error="path_jail_violation",
        )

    candidate = results_dir / filename
    if candidate.is_symlink():
        return ToolResult(
            ok=False,
            tool="inspect_metric",
            observation="error: symlink blocked inside results path jail",
            error="symlink_blocked",
        )
    resolved = candidate.resolve()
    if resolved.parent != results_dir:
        return ToolResult(
            ok=False,
            tool="inspect_metric",
            observation="error: resolved path escapes results/ jail",
            error="path_jail_violation",
        )
    if not resolved.is_file():
        return ToolResult(
            ok=False,
            tool="inspect_metric",
            observation=f"error: metric file not found: {filename}",
            error="file_not_found",
        )

    try:
        payload = parse_strict_json(resolved.read_text(encoding="utf-8"))
    except Exception as exc:
        return ToolResult(
            ok=False,
            tool="inspect_metric",
            observation=f"error: failed to parse {filename} ({exc})",
            error=str(exc),
        )

    if key_path:
        try:
            val = _lookup_key_path(payload, key_path)
        except KeyError as exc:
            return ToolResult(
                ok=False,
                tool="inspect_metric",
                observation=f"error: {exc}",
                error=str(exc),
            )
        rendered = json.dumps(_to_json_safe(val), sort_keys=True)
        if len(rendered) > 650:
            rendered = rendered[:647] + "..."
        return ToolResult(
            ok=True,
            tool="inspect_metric",
            observation=f"{filename}::{key_path}={rendered}",
            data={"file": filename, "key_path": key_path, "value": val},
        )

    top_keys = sorted(payload.keys()) if isinstance(payload, dict) else []
    return ToolResult(
        ok=True,
        tool="inspect_metric",
        observation=f"{filename} top_keys={top_keys[:24]}",
        data={"file": filename, "top_keys": top_keys},
    )


# ---------------------------------------------------------------------------
# Tool Call Parsing, Formatting & Unified Sandbox Registry
# ---------------------------------------------------------------------------

def parse_tool_calls(text: str) -> list[ToolCall]:
    """Extracts all ``<tool> name: args </tool>`` calls in order."""
    calls: list[ToolCall] = []
    for m in _TOOL_CALL_RE.finditer(text):
        calls.append(
            ToolCall(
                name=m.group(1).strip(),
                args=m.group(2).strip(),
                raw=m.group(0),
                start=m.start(),
                end=m.end(),
            )
        )
    return calls


def parse_first_tool_call(text: str) -> ToolCall | None:
    """Extracts the first ``<tool> name: args </tool>`` call, or ``None``."""
    m = _TOOL_CALL_RE.search(text)
    if not m:
        return None
    return ToolCall(
        name=m.group(1).strip(),
        args=m.group(2).strip(),
        raw=m.group(0),
        start=m.start(),
        end=m.end(),
    )


def format_observation(result: ToolResult, *, max_chars: int = DEFAULT_OBS_MAX_CHARS) -> str:
    """Formats a deterministic, bounded ``<obs> ... </obs>`` block."""
    body = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]+", " ", result.observation).strip()
    body = body.replace(OBS_OPEN, "[obs]").replace(OBS_CLOSE, "[/obs]")
    if len(body) > max_chars:
        body = body[: max(16, max_chars - 3)].rstrip() + "..."
    prefix = "OK" if result.ok else "ERR"
    return f"{OBS_OPEN} [{result.tool}:{prefix}] {body} {OBS_CLOSE}"


ToolHandler = Callable[[str], ToolResult]


class ToolSandbox:
    """Deterministic registry and dispatcher for AST-safe & research tools."""

    def __init__(self, *, repo_root: Path | str = _REPO_ROOT) -> None:
        self.repo_root = Path(repo_root).resolve()
        self._handlers: dict[str, ToolHandler] = {}
        self.register_tool("calc", run_calc_tool)
        self.register_tool("json_check", run_json_check_tool)
        self.register_tool("verify_trace", run_verify_trace_tool)
        self.register_tool(
            "inspect_metric",
            lambda a: run_inspect_metric_tool(a, repo_root=self.repo_root),
        )

    @property
    def registered_tools(self) -> tuple[str, ...]:
        return tuple(sorted(self._handlers.keys()))

    def register_tool(self, name: str, handler: ToolHandler) -> None:
        clean = name.strip()
        if not re.match(r"^[a-zA-Z][a-zA-Z0-9_]*$", clean):
            raise ValueError(f"Invalid tool name: {name!r}")
        self._handlers[clean] = handler

    def execute_call(self, call: ToolCall) -> ToolResult:
        handler = self._handlers.get(call.name)
        if handler is None:
            return ToolResult(
                ok=False,
                tool=call.name,
                observation=f"error: unknown tool {call.name!r}; available={list(self.registered_tools)}",
                error="unknown_tool",
            )
        try:
            return handler(call.args)
        except Exception as exc:
            return ToolResult(
                ok=False,
                tool=call.name,
                observation=f"error: tool execution failed ({exc})",
                error=str(exc),
            )

    def execute(self, tool_name: str, args: str) -> ToolResult:
        return self.execute_call(
            ToolCall(name=tool_name, args=args, raw=f"{TOOL_OPEN} {tool_name}: {args} {TOOL_CLOSE}")
        )


def run_tool_augmented_generation(
    prompt: str,
    generate_fn: Callable[[str], str],
    *,
    sandbox: ToolSandbox | None = None,
    max_turns: int = 4,
    obs_max_chars: int = DEFAULT_OBS_MAX_CHARS,
) -> ToolTrajectoryResult:
    """Executes a deterministic multi-turn ``<think> -> <tool> -> <obs> -> <ans>`` loop.

    ``generate_fn(context)`` receives the current prompt + accumulated turns and
    returns the model's next generated continuation string.
    """
    sb = sandbox if sandbox is not None else ToolSandbox()
    context = prompt
    generated_parts: list[str] = []
    turns: list[ToolTurn] = []
    obs_log: list[str] = []
    terminated = "max_turns_reached"

    for turn_idx in range(max(1, int(max_turns)) + 1):
        chunk = str(generate_fn(context))
        call = parse_first_tool_call(chunk)
        has_ans = "<ans>" in chunk and "</ans>" in chunk
        ans_pos = chunk.find("<ans>") if has_ans else len(chunk)

        if call is not None and call.start < ans_pos and turn_idx < int(max_turns):
            prefix_up_to_tool = chunk[: call.end]
            res = sb.execute_call(call)
            obs_block = format_observation(res, max_chars=obs_max_chars)
            turns.append(
                ToolTurn(
                    turn_index=turn_idx,
                    model_output=prefix_up_to_tool,
                    call=call,
                    result=res,
                    obs_block=obs_block,
                )
            )
            obs_log.append(obs_block)
            step_text = f"{prefix_up_to_tool} {obs_block} "
            generated_parts.append(step_text)
            context = context + step_text
            continue

        generated_parts.append(chunk)
        terminated = "ans_complete" if has_ans else ("no_tool_call" if call is None else "max_turns_reached")
        break

    full_response = "".join(generated_parts)
    think_blocks = [
        m.group(1).strip()
        for m in re.finditer(r"<think>(.*?)</think>", full_response, flags=re.DOTALL)
        if m.group(1).strip()
    ]
    ans_blocks = [
        m.group(1).strip()
        for m in re.finditer(r"<ans>(.*?)</ans>", full_response, flags=re.DOTALL)
    ]
    if think_blocks or ans_blocks:
        think = " | ".join(think_blocks)
        ans = ans_blocks[-1] if ans_blocks else split_think_and_ans(full_response)[1]
    else:
        think, ans = split_think_and_ans(full_response)
    return ToolTrajectoryResult(
        prompt=prompt,
        full_text=prompt + full_response,
        think=think,
        ans=ans,
        turns=tuple(turns),
        obs_log=tuple(obs_log),
        terminated_reason=terminated,
    )
