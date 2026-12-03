"""A safe evaluator for ``*PARAMETER_EXPRESSION`` expressions.

LS-DYNA parameter expressions are small arithmetic formulas referring to other
parameters (e.g. ``rho*2.0`` or ``sqrt(a**2+b**2)``). They are evaluated here
with a restricted AST walker -- only numbers, the basic arithmetic operators, a
whitelist of math functions, and name lookups are allowed. Arbitrary Python
(attribute access, arbitrary calls, comprehensions, ...) is rejected.

An expression comes from the same untrusted place as any other deck field, so
"restricted" also covers *resource use*, not just which syntax is legal: an
int ``**`` with a huge exponent is refused (:data:`_MAX_INT_POW_EXPONENT`), and so
is an int ``**`` or ``*`` whose result would pass :data:`_MAX_INT_BITS` bits
(nested powers get past an exponent limit alone), rather than left to build a
bignum with millions of digits; names and operands must be numbers (a character
parameter would otherwise make ``s*10**12`` build a huge string); and a float
overflow or a pathologically deep expression tree both come back as a plain
:class:`ExpressionError` instead of an uncaught ``OverflowError`` /
``RecursionError``.
"""

from __future__ import annotations

import ast
import math
import numbers
import operator
import re
from collections.abc import Mapping

__all__ = ["ExpressionError", "safe_eval"]

#: The parameter-reference sigil (``&name``) as it may appear inside an
#: expression. LS-DYNA accepts a leading ``&`` on a parameter name within a
#: ``*PARAMETER_EXPRESSION`` formula; stripped before parsing so the name is a
#: plain identifier (``&`` is not a valid arithmetic operator here).
_SIGIL = re.compile(r"&(?=[A-Za-z_])")


class ExpressionError(ValueError):
    """Raised when an expression is invalid or uses a disallowed construct."""


#: Above this exponent magnitude, an int-base ``**`` is refused rather than
#: computed. Python ints are unbounded, so ``base ** exponent`` for two plain
#: integer literals (no decimal point or exponent letter -- a float operand
#: routes through the C ``pow()`` instead and is O(1)) builds an exact result
#: with as many digits as the exponent times the base's digit count: a deck
#: carrying a malformed or hostile ``*PARAMETER_EXPRESSION`` (untrusted input,
#: same as any other deck field) could otherwise burn CPU and memory on
#: something like ``"2**99999999999"`` before anything downstream ever reads
#: the result. No legitimate LS-DYNA expression needs an exponent anywhere
#: near this.
_MAX_INT_POW_EXPONENT = 1024


#: Largest int, in bits, an int ``**`` or ``*`` may produce. The exponent limit
#: alone does not bound the result: ``(2**1024)**1024`` has two small exponents
#: and a million-bit answer, one more level a gigabit. The size is estimated
#: from the operands before the product is computed.
_MAX_INT_BITS = 4096


def _pow(base: object, exponent: object) -> object:
    if isinstance(base, int) and isinstance(exponent, int):
        if abs(exponent) > _MAX_INT_POW_EXPONENT:
            raise ExpressionError(
                f"exponent {exponent} exceeds the limit of {_MAX_INT_POW_EXPONENT}")
        if exponent > 0 and base.bit_length() * exponent > _MAX_INT_BITS:
            raise ExpressionError(
                f"integer power exceeds the limit of {_MAX_INT_BITS} bits")
    return operator.pow(base, exponent)


def _mul(left: object, right: object) -> object:
    if isinstance(left, int) and isinstance(right, int) \
            and left.bit_length() + right.bit_length() > _MAX_INT_BITS:
        raise ExpressionError(
            f"integer product exceeds the limit of {_MAX_INT_BITS} bits")
    return operator.mul(left, right)


def _number(value: object) -> object:
    """``value`` if it is an int or float (not a bool, not a character parameter)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ExpressionError(f"{value!r} is not a number")
    return value


_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: _mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: _pow,
    ast.FloorDiv: operator.floordiv,
}
_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}

# Whitelisted functions (looked up case-insensitively to match Fortran style).
_FUNCTIONS = {
    name: getattr(math, name)
    for name in ("sin", "cos", "tan", "asin", "acos", "atan", "atan2",
                 "sqrt", "exp", "log", "log10", "floor", "ceil")
    if hasattr(math, name)
}
_FUNCTIONS["abs"] = abs
_FUNCTIONS["max"] = max
_FUNCTIONS["min"] = min
_FUNCTIONS["mod"] = math.fmod

_CONSTANTS = {"pi": math.pi, "e": math.e}


def safe_eval(expression: str, names: Mapping[str, float] | None = None) -> float:
    """Evaluate an arithmetic expression with restricted semantics.

    Parameters
    ----------
    expression : str
        The expression text (e.g. ``"rho*2.0"``).
    names : mapping, optional
        Parameter name -> value lookup. May resolve lazily on ``__getitem__``.

    Returns
    -------
    float

    Examples
    --------
    >>> safe_eval("2 + 3 * 4")
    14
    >>> safe_eval("sqrt(a**2 + b**2)", {"a": 3.0, "b": 4.0})
    5.0
    >>> safe_eval("&base + 200", {"base": 0})   # the &name sigil is accepted
    200
    >>> safe_eval("1 / 0")
    Traceback (most recent call last):
    ...
    HBMToolbox.DynaParser.params.expression.ExpressionError: division by zero
    >>> safe_eval("2**5000")
    Traceback (most recent call last):
    ...
    HBMToolbox.DynaParser.params.expression.ExpressionError: exponent 5000 exceeds the limit of 1024
    """
    names = {} if names is None else names
    try:
        tree = ast.parse(_SIGIL.sub("", expression.strip()), mode="eval")
    except SyntaxError as exc:  # pragma: no cover - message passthrough
        raise ExpressionError(f"invalid expression {expression!r}: {exc}") from exc
    try:
        return _eval(tree.body, names)
    except ZeroDivisionError as exc:
        raise ExpressionError("division by zero") from exc
    except OverflowError as exc:
        # A float computation (e.g. exp(1000), or a **/pow whose float operand
        # sidesteps the int-exponent guard above) that overflowed IEEE double
        # range -- reported the same way as any other invalid expression
        # rather than propagating a bare OverflowError to the reader.
        raise ExpressionError(f"numeric overflow in {expression!r}") from exc
    except RecursionError as exc:
        # A pathologically deep expression (many nested parens/unary signs)
        # hits the interpreter's recursion limit inside _eval's tree walk.
        raise ExpressionError(f"expression nested too deeply: {expression!r}") from exc


def _eval(node: ast.AST, names: Mapping[str, float]) -> float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ExpressionError(f"unsupported constant {node.value!r}")
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        return _BINOPS[type(node.op)](_number(_eval(node.left, names)),
                                      _number(_eval(node.right, names)))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARYOPS:
        return _UNARYOPS[type(node.op)](_number(_eval(node.operand, names)))
    if isinstance(node, ast.Name):
        if node.id in names:
            return _number(names[node.id])
        if node.id.lower() in _CONSTANTS:
            return _CONSTANTS[node.id.lower()]
        raise ExpressionError(f"unknown name {node.id!r}")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func = _FUNCTIONS.get(node.func.id.lower())
        if func is None or node.keywords:
            raise ExpressionError(f"disallowed call {node.func.id!r}")
        return func(*(_number(_eval(arg, names)) for arg in node.args))
    raise ExpressionError(f"disallowed expression element: {type(node).__name__}")
